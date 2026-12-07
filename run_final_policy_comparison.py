"""Paired ResNet-18 comparison of augmentation strategies.

For each seed, one ResNet-18 per arm is trained from the same initial weights
on the same train split, with the same epochs, optimizer and data order:
  * baseline:       no policy augmentation
  * policy:         the RL-discovered augmentation policy
  * autoaugment:    torchvision AutoAugment (ImageNet policy)
  * randaugment:    torchvision RandAugment (2 ops, magnitude 9)
  * trivialaugment: torchvision TrivialAugmentWide
All arms run by default; choose a subset with --arms.
The checkpoint for each model is chosen by validation macro-F1, then the
held-out test split is evaluated once. Test data is never used for selection.

Example (Colab GPU):
  python run_final_policy_comparison.py --device cuda \
      --data-root "/content/drive/MyDrive/Indian Paintings_Final" \
      --policy-file results/rl_search_realistic/best_policy.json \
      --epochs 30 --seeds 42 123 456 --workers 2

Policy semantics:
  --policy-semantics search  (default) replays the policy with the operations of
      the Colab RL search (src/search_policy_ops.py): fractional magnitudes in
      [0, 1], 17 ops including VerticalFlip. Use this for best_policy.json.
  --policy-semantics project  uses src/augmentations.py: integer magnitude
      levels 0-9, no VerticalFlip.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.augmentations import OPERATIONS, Policy
from src.search_policy_ops import SearchPolicy


ROOT = Path(__file__).resolve().parent
DEFAULT_SPLITS = ROOT / "data" / "splits"
DEFAULT_OUT = ROOT / "results" / "final_policy_comparison"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
)


class PaintingDataset(Dataset):
    def __init__(self, rows, image_transform, policy=None):
        self.rows = rows
        self.image_transform = image_transform
        self.policy = policy

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = Path(row["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Image listed in split is missing: {path}")
        with Image.open(path) as source:
            image = source.convert("RGB")
        if self.policy is not None:
            image = self.policy(image)
        return self.image_transform(image), int(row["class_idx"])


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def _list_images(data_root: Path):
    class_dirs = sorted(p for p in data_root.iterdir() if p.is_dir())
    if not class_dirs:
        raise FileNotFoundError(f"No class folders found under {data_root}")
    rows = []
    for idx, class_dir in enumerate(class_dirs):
        for img in sorted(class_dir.rglob("*")):
            if img.suffix.lower() in IMAGE_EXTS:
                rows.append({"path": str(img), "class": class_dir.name, "class_idx": idx})
    return rows


def build_splits(data_root: Path, seed: int = 42):
    """Stratified 70/15/15 split of <data_root>/<class>/<image> folders."""
    rows = _list_images(data_root)
    labels = [r["class_idx"] for r in rows]
    train, rest = train_test_split(rows, test_size=0.30, stratify=labels, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50,
                                 stratify=[r["class_idx"] for r in rest], random_state=seed)
    return {"train": train, "val": val, "test": test}


def remap_rows(rows, data_root: Path):
    """Point split rows recorded on another machine at <data_root>/<class>/<file>."""
    out, missing = [], []
    for row in rows:
        original = Path(row["path"].replace("\\", "/"))
        candidate = data_root / original.parent.name / original.name
        if not candidate.is_file():
            missing.append(str(candidate))
        out.append({**row, "path": str(candidate)})
    if missing:
        raise FileNotFoundError(f"{len(missing)} split images not found under {data_root}, "
                                f"e.g. {missing[0]}")
    return out


def prepare_splits(args):
    """Return (splits, how). Reuses saved split files when present."""
    split_files = {s: args.splits_dir / f"{s}.json" for s in ("train", "val", "test")}
    if all(p.is_file() for p in split_files.values()):
        splits = {s: json.loads(p.read_text(encoding="utf-8")) for s, p in split_files.items()}
        if args.data_root:
            splits = {s: remap_rows(rows, args.data_root) for s, rows in splits.items()}
            return splits, f"saved split files from {args.splits_dir}, paths remapped to {args.data_root}"
        return splits, f"saved split files from {args.splits_dir}"
    if not args.data_root:
        raise FileNotFoundError(
            f"No split files in {args.splits_dir}. Pass --data-root pointing at the folder "
            "that contains one sub-folder per painting style.")
    splits = build_splits(args.data_root, seed=42)
    args.splits_dir.mkdir(parents=True, exist_ok=True)
    for s, rows in splits.items():
        split_files[s].write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return splits, (f"new stratified 70/15/15 split (seed 42) built from {args.data_root} "
                    f"and saved to {args.splits_dir}")


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

def _policy_rows(raw):
    rows = raw.get("policy")
    if rows is None:
        rows = raw.get("sub_policies")
    if not isinstance(rows, list) or len(rows) != 5:
        raise ValueError("Policy must contain exactly five two-operation sub-policies.")
    parsed = []
    for sub_index, subpolicy in enumerate(rows, start=1):
        if not isinstance(subpolicy, list) or len(subpolicy) != 2:
            raise ValueError(f"Sub-policy {sub_index} must contain exactly two operations.")
        ops = []
        for op_index, operation in enumerate(subpolicy, start=1):
            if isinstance(operation, dict):
                ops.append((operation.get("op"), operation.get("prob"), operation.get("mag")))
            elif isinstance(operation, (list, tuple)) and len(operation) == 3:
                ops.append(tuple(operation))
            else:
                raise ValueError(f"Malformed operation at sub-policy {sub_index}, item {op_index}.")
        parsed.append(ops)
    return parsed


def load_policy(policy_path: Path, semantics: str):
    raw = json.loads(policy_path.read_text(encoding="utf-8"))
    rows = _policy_rows(raw)
    if semantics == "search":
        policy = SearchPolicy(rows)
    else:
        normalized = []
        for sub in rows:
            ops = []
            for name, probability, magnitude in sub:
                if name not in OPERATIONS:
                    raise ValueError(f"Unsupported operation for project semantics: {name}")
                if isinstance(magnitude, bool) or not float(magnitude).is_integer():
                    raise ValueError(f"Magnitude for {name} must be an integer level 0-9 "
                                     "(use --policy-semantics search for fractional magnitudes).")
                ops.append((name, float(probability), int(magnitude)))
            normalized.append(ops)
        policy = Policy(normalized)
    # Metadata caveats are recorded in the report rather than silently dropped.
    caveats = {k: raw[k] for k in ("beat_baseline", "score_note") if k in raw}
    return policy, rows, raw, caveats


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

ALL_ARMS = ["baseline", "policy", "autoaugment", "randaugment", "trivialaugment"]


def standard_augmentation(arm: str):
    """Off-the-shelf torchvision augmentations, applied to the PIL image before resize/crop."""
    if arm == "autoaugment":
        return transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET)
    if arm == "randaugment":
        return transforms.RandAugment(num_ops=2, magnitude=9)
    if arm == "trivialaugment":
        return transforms.TrivialAugmentWide()
    raise ValueError(f"Unknown arm: {arm}")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _worker_init(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(rows, is_train, seed, policy=None, batch_size=32, workers=0):
    augment = [transforms.Resize((224, 224))]
    if is_train:
        augment.append(transforms.RandomCrop(224, padding=28))
    else:
        augment.append(transforms.CenterCrop(224))
    augment += [transforms.ToTensor(), NORMALIZE]
    dataset = PaintingDataset(rows, transforms.Compose(augment), policy)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=is_train,
                      num_workers=workers, generator=generator,
                      worker_init_fn=_worker_init,
                      persistent_workers=workers > 0,
                      pin_memory=torch.cuda.is_available())


def evaluate(model, loader, device, num_classes):
    model.eval()
    y_true, y_pred = [], []
    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images.to(device, non_blocking=True))
            y_pred.extend(outputs.argmax(1).cpu().tolist())
            y_true.extend(labels.tolist())
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "per_class": [
            {"class_idx": i, "precision": float(precision[i]),
             "recall": float(recall[i]), "f1": float(f1[i]),
             "support": int(support[i])}
            for i in range(num_classes)
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(num_classes))).tolist(),
        "n": len(y_true),
    }


def run_arm(arm, seed, init_state, policy, splits, args, device, class_count):
    seed_everything(seed)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, class_count)
    model.load_state_dict(copy.deepcopy(init_state))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader(splits["train"], True, seed, policy, args.batch_size, args.workers)
    val_loader = make_loader(splits["val"], False, seed, None, args.batch_size, args.workers)
    history, best_f1, best_epoch, best_state = [], -1.0, 0, None
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        total_loss, count, correct = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            count += labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
        val_metrics = evaluate(model, val_loader, device, class_count)
        row = {"epoch": epoch, "train_loss": total_loss / count,
               "train_accuracy": correct / count, "val_macro_f1": val_metrics["macro_f1"],
               "epoch_seconds": time.time() - start}
        history.append(row)
        print(f"seed={seed} arm={arm} epoch={epoch}/{args.epochs} "
              f"loss={row['train_loss']:.4f} val_macro_f1={row['val_macro_f1']:.5f} "
              f"({row['epoch_seconds']:.0f}s)", flush=True)
        if row["val_macro_f1"] > best_f1:
            best_f1, best_epoch = row["val_macro_f1"], epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    test_loader = make_loader(splits["test"], False, seed, None, args.batch_size, args.workers)
    test_metrics = evaluate(model, test_loader, device, class_count)
    arm_dir = args.out_dir / f"seed_{seed}" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_save_models:
        torch.save(best_state, arm_dir / "best_model.pth")
    (arm_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (arm_dir / "test_metrics.json").write_text(json.dumps({
        "seed": seed, "arm": arm, "selected_epoch_by_validation_macro_f1": best_epoch,
        "best_validation_macro_f1": best_f1, "test": test_metrics,
    }, indent=2), encoding="utf-8")
    print(f"seed={seed} arm={arm} TEST macro_f1={test_metrics['macro_f1']:.5f} "
          f"(epoch {best_epoch} chosen by validation)", flush=True)
    return {"seed": seed, "arm": arm, "selected_epoch": best_epoch,
            "best_validation_macro_f1": best_f1, **{f"test_{k}": v for k, v in test_metrics.items()
                                                  if k not in ("per_class", "confusion_matrix")}}


def _paired(by_arm, arm, reference):
    seeds = sorted(set(by_arm.get(arm, {})) & set(by_arm.get(reference, {})))
    diffs = [by_arm[arm][s] - by_arm[reference][s] for s in seeds]
    out = {
        "per_seed": dict(zip(map(str, seeds), diffs)),
        "mean": float(np.mean(diffs)) if diffs else None,
        "better_on_seeds": int(sum(d > 0 for d in diffs)),
        "n_seeds": len(diffs),
    }
    if len(diffs) > 1:
        try:
            from scipy import stats
            t = stats.ttest_rel([by_arm[arm][s] for s in seeds],
                                [by_arm[reference][s] for s in seeds])
            out["paired_t_test_p_value"] = float(t.pvalue)
        except Exception as exc:  # scipy missing or degenerate input
            out["paired_t_test_p_value"] = f"unavailable: {exc}"
    return out


def summarize(results):
    """Mean/std per arm, and paired per-seed test macro-F1 differences
    of every arm vs. baseline, plus the RL policy vs. each standard method."""
    by_arm = {}
    for r in results:
        by_arm.setdefault(r["arm"], {})[r["seed"]] = r["test_macro_f1"]
    summary = {"arms": {}, "vs_baseline": {}, "policy_vs_standard": {}}
    for arm, scores in by_arm.items():
        vals = np.array(list(scores.values()))
        summary["arms"][arm] = {"test_macro_f1_mean": float(vals.mean()),
                                "test_macro_f1_std": float(vals.std(ddof=1)) if len(vals) > 1 else None,
                                "n_seeds": len(vals)}
    for arm in by_arm:
        if arm != "baseline" and "baseline" in by_arm:
            summary["vs_baseline"][arm] = _paired(by_arm, arm, "baseline")
    if "policy" in by_arm:
        for arm in ("autoaugment", "randaugment", "trivialaugment"):
            if arm in by_arm:
                summary["policy_vs_standard"][arm] = _paired(by_arm, "policy", arm)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy-file", type=Path, default=None,
                        help="Required when the 'policy' arm is run.")
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=ALL_ARMS,
                        help="Arms to train per seed (default: all five). 'baseline' is always included.")
    parser.add_argument("--policy-semantics", choices=["search", "project"], default="search")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Folder with one sub-folder of images per painting style.")
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--imagenet-pretrained", action="store_true",
                        help="Use torchvision DEFAULT weights; downloads them if not cached.")
    parser.add_argument("--no-save-models", action="store_true", help="Skip writing .pth checkpoints.")
    parser.add_argument("--max-per-split", type=int, default=None,
                        help="SMOKE TEST ONLY: truncate each split. Results are marked as a smoke test.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    arms = ["baseline"] + [a for a in ALL_ARMS if a in args.arms and a != "baseline"]

    preflight = {"status": "preflight", "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                 "arms": arms,
                 "policy_file": str(args.policy_file), "policy_semantics": args.policy_semantics,
                 "epochs": args.epochs, "seeds": args.seeds}

    def fail(code, message, **extra):
        preflight.update(status="blocked", error=message, **extra)
        (args.out_dir / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
        print(f"Preflight failed: {message}", file=sys.stderr)
        return code

    policy, policy_rows, raw_policy, caveats = None, None, {}, {}
    if "policy" in arms:
        if args.policy_file is None:
            return fail(2, "--policy-file is required when the 'policy' arm is run.")
        try:
            policy, policy_rows, raw_policy, caveats = load_policy(args.policy_file, args.policy_semantics)
        except Exception as exc:
            return fail(2, str(exc), policy_valid=False)
    try:
        splits, split_source = prepare_splits(args)
    except Exception as exc:
        return fail(4, str(exc))
    if args.max_per_split:
        splits = {s: rows[:args.max_per_split] for s, rows in splits.items()}
    if args.device == "cuda" and not torch.cuda.is_available():
        return fail(3, "CUDA requested but this PyTorch environment has no CUDA device.")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")

    class_count = max(int(row["class_idx"]) for rows in splits.values() for row in rows) + 1
    idx_to_name = {int(r["class_idx"]): r["class"] for rows in splits.values() for r in rows}
    class_names = [idx_to_name.get(i, str(i)) for i in range(class_count)]
    preflight.update(status="ready", policy_valid=True if policy is not None else "policy arm not run", split_source=split_source,
                     split_counts={k: len(v) for k, v in splits.items()},
                     device=str(device), policy_metadata_caveats=caveats)
    (args.out_dir / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    print(f"Splits: {split_source} -> {preflight['split_counts']}; device={device}", flush=True)

    results = []
    for seed in args.seeds:
        seed_everything(seed)
        weights = models.ResNet18_Weights.DEFAULT if args.imagenet_pretrained else None
        init_model = models.resnet18(weights=weights)
        init_model.fc = nn.Linear(init_model.fc.in_features, class_count)
        init_state = copy.deepcopy(init_model.state_dict())
        del init_model
        for arm in arms:
            if arm == "baseline":
                arm_policy = None
            elif arm == "policy":
                arm_policy = policy
            else:
                arm_policy = standard_augmentation(arm)
            results.append(run_arm(arm, seed, init_state, arm_policy, splits, args, device, class_count))

    with (args.out_dir / "paired_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["seed", "arm", "selected_epoch", "best_validation_macro_f1", "test_accuracy",
                  "test_macro_precision", "test_macro_recall", "test_macro_f1", "test_n"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    summary = summarize(results)
    report = {
        "status": "smoke_test_not_a_result" if args.max_per_split else "completed",
        "device": str(device), "architecture": "ResNet-18",
        "pretrained": bool(args.imagenet_pretrained), "epochs": args.epochs,
        "lr": args.lr, "batch_size": args.batch_size,
        "seeds": args.seeds, "arms": arms, "split_source": split_source,
        "standard_augmentations": {
            "autoaugment": "torchvision AutoAugment(IMAGENET policy)",
            "randaugment": "torchvision RandAugment(num_ops=2, magnitude=9)",
            "trivialaugment": "torchvision TrivialAugmentWide()",
            "applied": "to the PIL image before Resize/RandomCrop, training split only",
        },
        "split_counts": {k: len(v) for k, v in splits.items()},
        "class_names": class_names,
        "policy_file": str(args.policy_file) if policy is not None else None,
        "policy_semantics": args.policy_semantics if policy is not None else None,
        "policy": policy_rows,
        "policy_payload_sha256": (hashlib.sha256(args.policy_file.read_bytes()).hexdigest()
                                  if policy is not None else None),
        "policy_metadata_caveats": caveats,
        "search_score_metadata_not_test_result": raw_policy.get("f1_score"),
        "summary": summary,
        "results": results,
        "interpretation": ("Compare paired test_macro_f1 by seed. The RL search reward "
                           "(search_score_metadata_not_test_result) is not a test score."),
    }
    (args.out_dir / "experiment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def fmt_pair(d):
        p = d.get("paired_t_test_p_value")
        p_text = f", paired t-test p={p:.4f}" if isinstance(p, float) else ""
        return f"mean {d['mean']:+.5f}, better on {d['better_on_seeds']}/{d['n_seeds']} seeds{p_text}"

    print("\n=== Test macro-F1 (checkpoint chosen by validation) ===")
    for arm in arms:
        s = summary["arms"].get(arm, {})
        std = s.get("test_macro_f1_std")
        print(f"{arm:15s} mean={s.get('test_macro_f1_mean', float('nan')):.5f}"
              + (f" std={std:.5f}" if std is not None else "") + f" over {s.get('n_seeds')} seed(s)")
    print("\n--- Each arm minus baseline (no augmentation) ---")
    for arm, d in summary["vs_baseline"].items():
        print(f"{arm:15s} {fmt_pair(d)}")
    if summary["policy_vs_standard"]:
        print("\n--- RL policy minus each standard method ---")
        for arm, d in summary["policy_vs_standard"].items():
            print(f"policy - {arm:14s} {fmt_pair(d)}")
    if args.max_per_split:
        print("SMOKE TEST: splits were truncated; these numbers are not results.")
    print(f"Results: {args.out_dir / 'experiment_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
