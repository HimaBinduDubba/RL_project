# Final ResNet-18 policy comparison

## Run status

The project owner reports a ResNet-18 held-out test F1 of **0.91234**. The original output files were lost. The owner-reported value and its provenance are in `owner_reported_result.json`; this checkout does not preserve enough run metadata to reproduce or independently audit the number. In particular, the F1 averaging method and the paired baseline result are unknown.

The comparison below remains the reproducible procedure for rerunning and completing the full policy-versus-baseline evaluation when the dataset and splits are restored. A local preflight attempt is recorded separately and was blocked because those inputs are not present in this checkout.

`run_final_policy_comparison.py` trains one ResNet-18 per **arm** per seed, all from
identical starting weights, on the same split, with the same epochs, optimizer and data order:

| Arm | Training augmentation |
|---|---|
| `baseline` | none (the number to beat) |
| `policy` | the saved RL policy |
| `autoaugment` | torchvision `AutoAugment` (ImageNet policy) |
| `randaugment` | torchvision `RandAugment(num_ops=2, magnitude=9)` |
| `trivialaugment` | torchvision `TrivialAugmentWide()` |

All five arms run by default. Use `--arms` to pick a subset, e.g. `--arms baseline policy`.
`baseline` always runs. The standard methods are torchvision's official implementations,
not the simplified versions in `experiments/baselines.py`, so the ProxyCNN baseline table
and this ResNet-18 table aren't directly comparable.

Each model's checkpoint is picked by validation macro-F1, then scored once on the
held-out test split. The test split is never used for selection.

### What changed so the saved policy can run

The policy in `results/rl_search_realistic/best_policy.json` was produced by the Colab
search (`run_rl_colab_maximum.py`). That search uses its own operations: fractional
magnitudes in [0, 1], 17 operations including `VerticalFlip`, and different ranges from
`src/augmentations.py` (for example, its Rotate spans -15° to +15°). Converting the policy to
`src/augmentations.py` levels would change what it does. Instead:

- `src/search_policy_ops.py` holds a **verbatim copy** of the search's `apply_augmentation`,
  plus `SearchPolicy`, which replays a policy exactly as the search applied it.
- The script defaults to `--policy-semantics search`. `--policy-semantics project` still
  accepts policies in the `src/augmentations.py` format (integer levels 0-9).

### What the result can and can't show

The script tests **this saved policy**. `best_policy.json` notes it may not be the exact policy
that produced the 0.89306 search score (`score_note`, `beat_baseline: false`). Those caveats
are copied into `experiment_report.json` (`policy_metadata_caveats`). If the policy arm
wins, the accurate claim is "the saved RL-search policy improves test macro-F1 over no
augmentation by X". Don't attribute the 0.89306 to it.

## Running on Google Colab (GPU)

Expected time on a T4 with 30 epochs × 5 arms × 3 seeds: roughly **5-10 hours**, mostly
image decoding. That can exceed a free Colab session. Options:
- run `--seeds 42` first to check the per-epoch time;
- run `--arms baseline policy` (about 2-4 h) for the main result, and the standard arms
  later with a different `--out-dir`. Each run writes its own summary; compare runs only
  if they used the same split, seeds, epochs and pretrained setting;
- `--imagenet-pretrained` converges faster, so `--epochs 15` is usually enough.

1. **Runtime → Change runtime type → GPU.**
2. Put the image folder on Google Drive. It must contain one sub-folder per style
   (bhil, cheriyal, …, warli), e.g. `MyDrive/Indian Paintings_Final/`.
3. In Colab cells:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
!git clone https://github.com/HimaBinduDubba/RL_project.git
%cd RL_project
```

Then copy this updated `run_final_policy_comparison.py` and `src/search_policy_ops.py` into
the clone, either by uploading them or by pushing these changes to the repo first.

```python
!python run_final_policy_comparison.py \
    --device cuda \
    --data-root "/content/drive/MyDrive/Indian Paintings_Final" \
    --policy-file results/rl_search_realistic/best_policy.json \
    --out-dir /content/drive/MyDrive/rl_final_comparison \
    --epochs 30 --seeds 42 123 456 --workers 2
```

Writing `--out-dir` to Drive keeps results if the Colab session disconnects.

### Splits

- If `data/splits/train.json`, `val.json` and `test.json` exist (the original splits, with
  near-duplicate grouping from `run_stage1.py`), they're reused, and `--data-root` remaps their
  paths to `<data-root>/<class>/<file>`. Use these if you have them: they're the splits the
  0.5756 baseline was measured on.
- Otherwise a new stratified 70/15/15 split (seed 42) is built from `--data-root` and saved.
  It doesn't do `run_stage1.py`'s near-duplicate grouping. All arms use the same split, so
  the comparison stays fair, but test scores may run a little higher than with grouped splits.

### Options

- `--imagenet-pretrained`: start every arm from ImageNet weights. Higher scores for all
  arms. Report which setting you used.
- `--max-per-split N`: smoke test only. Truncates every split, and the report is
  marked `smoke_test_not_a_result`.
- `--no-save-models`: skip the `.pth` checkpoints (about 45 MB each).

## Output files

- `paired_summary.csv`: per seed and arm, the validation-selected epoch and test metrics.
- `experiment_report.json`: configuration, split source and counts, the exact policy, its
  file hash, metadata caveats, and a `summary` block:
  - `arms`: test macro-F1 mean and std for each arm;
  - `vs_baseline`: each arm minus no augmentation, per seed, with seeds won and a paired
    t-test p-value;
  - `policy_vs_standard`: the RL policy minus AutoAugment, RandAugment and TrivialAugment,
    in the same form.
- `seed_<n>/<arm>/history.json`: training loss and validation F1 per epoch.
- `seed_<n>/<arm>/test_metrics.json`: test metrics, per-class scores, confusion matrix.
- `seed_<n>/<arm>/best_model.pth`: validation-selected checkpoint.
- `preflight.json`: environment, split source and any blocking error.

## Reporting the result

Report the **test macro-F1 mean ± std for every arm** and the paired differences. With 3 seeds, a
p-value is weak evidence either way, so also say on how many seeds the policy won. The 0.89306
search reward is not a test score and shouldn't be placed in the same table.
