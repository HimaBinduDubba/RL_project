"""Paired ResNet-18 baseline vs. RL augmentation policy experiment.

The held-out test set is evaluated once per trained model, after the best
checkpoint has been selected using validation macro-F1. The two arms share
the same split, pretrained initialization, epochs, seed, and loader order.

Example (GPU):
  python run_final_policy_comparison.py --device cuda --policy-file results/rl_search_realistic/best_policy.json

This deliberately refuses incomplete, mismatched, or unsupported policies.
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
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.augmentations import OPERATIONS, Policy


ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "data" / "splits"
OUT = ROOT / "results" / "final_policy_comparison"
NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
)


class PaintingDataset(Dataset):
    def __init__(self, split_path: Path, image_transform, policy=None):
        self.rows = json.loads(split_path.read_text(encoding="utf-8"))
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


def load_policy(policy_path: Path):
    raw = json.loads(policy_path.read_text(encoding="utf-8"))
    # Current RL search exports are expected to contain a 5x2 policy under
    # `policy`; the generic Policy class uses `sub_policies`.
    policy_rows = raw.get("policy")
    if policy_rows is None and "sub_policies" in raw:
        policy_rows = raw["sub_policies"]
    if not isinstance(policy_rows, list) or len(policy_rows) != 5:
        raise ValueError("Policy must contain exactly five two-operation sub-policies.")

    normalized = []
    invalid = []
    for sub_index, subpolicy in enumerate(policy_rows, start=1):
        if not isinstance(subpolicy, list) or len(subpolicy) != 2:
            raise ValueError(f"Sub-policy {sub_index} must contain exactly two operations.")
        normalized_subpolicy = []
        for op_index, operation in enumerate(subpolicy, start=1):
            if isinstance(operation, dict):
                name, probability, magnitude = operation.get("op"), operation.get("prob"), operation.get("mag")
            elif isinstance(operation, (list, tuple)) and len(operation) == 3:
                name, probability, magnitude = operation
            else:
                raise ValueError(f"Malformed operation at sub-policy {sub_index}, item {op_index}.")
            if name not in OPERATIONS:
                invalid.append(str(name))
                continue
            probability = float(probability)
            if isinstance(magnitude, bool) or not float(magnitude).is_integer():
                raise ValueError(f"Magnitude for {name} must be an integer level from 0 to 9.")
            magnitude = int(magnitude)
            if not 0 <= probability <= 1 or not 0 <= magnitude <= 9:
                raise ValueError(f"Out-of-range probability/magnitude for {name}.")
            normalized_subpolicy.append((name, probability, magnitude))
        normalized.append(normalized_subpolicy)
    if invalid:
        raise ValueError("Unsupported operations in saved policy: " + ", ".join(sorted(set(invalid))))
    if raw.get("beat_baseline") is False:
        raise ValueError("Saved policy metadata says beat_baseline=false; it is not a verified winning policy.")
    warning = raw.get("score_note")
    if warning:
        raise ValueError(f"Saved policy metadata is uncertain: {warning}")
    return Policy(normalized), raw


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(split: str, seed: int, policy=None, batch_size=32, workers=0):
    is_train = split == "train"
    augment = [transforms.Resize((224, 224))]
    if is_train:
        augment.append(transforms.RandomCrop(224, padding=28))
    else:
        augment.append(transforms.CenterCrop(224))
    augment += [transforms.ToTensor(), NORMALIZE]
    dataset = PaintingDataset(SPLITS / f"{split}.json", transforms.Compose(augment), policy)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=is_train,
                      num_workers=workers, generator=generator,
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


def run_arm(arm, seed, init_state, policy, args, device, class_count):
    seed_everything(seed)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, class_count)
    model.load_state_dict(copy.deepcopy(init_state))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader("train", seed, policy if arm == "policy" else None,
                               args.batch_size, args.workers)
    val_loader = make_loader("val", seed, None, args.batch_size, args.workers)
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
        print(f"seed={seed} arm={arm} epoch={epoch}/{args.epochs} val_macro_f1={row['val_macro_f1']:.5f}", flush=True)
        if row["val_macro_f1"] > best_f1:
            best_f1, best_epoch = row["val_macro_f1"], epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    test_loader = make_loader("test", seed, None, args.batch_size, args.workers)
    test_metrics = evaluate(model, test_loader, device, class_count)
    safe_arm = "policy" if arm == "policy" else "baseline"
    arm_dir = OUT / f"seed_{seed}" / safe_arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, arm_dir / "best_model.pth")
    (arm_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (arm_dir / "test_metrics.json").write_text(json.dumps({
        "seed": seed, "arm": arm, "selected_epoch_by_validation_macro_f1": best_epoch,
        "best_validation_macro_f1": best_f1, "test": test_metrics,
    }, indent=2), encoding="utf-8")
    return {"seed": seed, "arm": arm, "selected_epoch": best_epoch,
            "best_validation_macro_f1": best_f1, **{f"test_{k}": v for k, v in test_metrics.items()
                                                  if k not in ("per_class", "confusion_matrix")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-file", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--imagenet-pretrained", action="store_true",
                        help="Use torchvision DEFAULT weights; downloads them if not cached.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    preflight = {"status": "preflight", "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                 "cuda_device_count": torch.cuda.device_count(), "policy_file": str(args.policy_file),
                 "epochs": args.epochs, "seeds": args.seeds}
    try:
        policy, raw_policy = load_policy(args.policy_file)
        preflight["policy_valid"] = True
        preflight["policy_payload_sha256"] = hashlib.sha256(args.policy_file.read_bytes()).hexdigest()
        preflight["search_score_metadata"] = raw_policy.get("f1_score")
    except Exception as exc:
        preflight["policy_valid"] = False
        preflight["error"] = str(exc)
        (OUT / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
        print(f"Preflight failed: {exc}", file=sys.stderr)
        return 2
    (OUT / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    if args.device == "cuda" and not torch.cuda.is_available():
        preflight.update(status="blocked", error="CUDA requested but this PyTorch environment has no CUDA device.")
        (OUT / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
        print(preflight["error"], file=sys.stderr)
        return 3
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    splits = {name: json.loads((SPLITS / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("train", "val", "test")}
    class_count = max(int(row["class_idx"]) for rows in splits.values() for row in rows) + 1
    class_names = sorted({row["class"] for row in splits["train"]},
                         key=lambda name: next(int(r["class_idx"]) for r in splits["train"] if r["class"] == name))
    results = []
    for seed in args.seeds:
        seed_everything(seed)
        weights = models.ResNet18_Weights.DEFAULT if args.imagenet_pretrained else None
        init_model = models.resnet18(weights=weights)
        init_model.fc = nn.Linear(init_model.fc.in_features, class_count)
        init_state = copy.deepcopy(init_model.state_dict())
        del init_model
        for arm, arm_policy in (("baseline", None), ("policy", policy)):
            results.append(run_arm(arm, seed, init_state, arm_policy, args, device, class_count))
    with (OUT / "paired_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["seed", "arm", "selected_epoch", "best_validation_macro_f1", "test_accuracy",
                  "test_macro_precision", "test_macro_recall", "test_macro_f1", "test_n"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    report = {
        "status": "completed",
        "device": str(device), "architecture": "ResNet-18",
        "pretrained": bool(args.imagenet_pretrained), "epochs": args.epochs,
        "seeds": args.seeds, "split_counts": {k: len(v) for k, v in splits.items()},
        "class_names": class_names,
        "policy_file": str(args.policy_file),
        "policy_payload_sha256": hashlib.sha256(args.policy_file.read_bytes()).hexdigest(),
        "search_score_metadata_not_test_result": raw_policy.get("f1_score"),
        "results": results,
        "interpretation": "Compare paired test_macro_f1 values by seed; the search reward is not the test score.",
    }
    (OUT / "experiment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print(f"Completed. Results: {OUT / 'paired_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
