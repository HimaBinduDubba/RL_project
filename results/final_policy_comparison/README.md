# Final ResNet-18 policy comparison

## Run status

No policy-versus-baseline test result has been measured in this workspace yet.
The paired experiment was prepared in `run_final_policy_comparison.py`, but its
preflight stopped before training because the saved search payload does not
define a valid, verified policy:

- the saved policy stores fractional magnitude values such as `0.5`, while this
  project's policy engine requires integer magnitude levels from 0 to 9;
- it includes `VerticalFlip`, which is not implemented in
  `src/augmentations.py`;
- its metadata says `beat_baseline: false` and warns that the policy may not
  correspond to the reported search score of `0.89306`.

The current Python environment also has PyTorch `2.15.0+cpu`; CUDA is not
available. The 2,800-image train/validation/test split files are present (1,960 /
420 / 420), and the listed image files are accessible. The preflight record is
in `preflight.json`. No model was trained and no test metrics were produced.

## Experiment protocol

Once the authentic iteration-100 policy artifact is supplied in the format
described below, run the paired experiment on the GPU environment used for
training. It trains a no-policy baseline and the policy arm with identical
ResNet-18 initialization, split files, seeds, optimizer, batch size, epoch
budget, and data-loader order. Each arm selects its checkpoint by validation
macro-F1, then evaluates that checkpoint on the held-out test split. Test data
is not used for checkpoint or policy selection.

```powershell
python run_final_policy_comparison.py `
  --policy-file path\to\verified_iteration_100_policy.json `
  --device cuda `
  --epochs 30 `
  --seeds 42 123 456
```

Add `--imagenet-pretrained` to use torchvision's ResNet-18 ImageNet weights
(requires those weights to be available locally or downloadable). Both arms
use the same initialization within each seed. Otherwise both train from the
same randomly initialized ResNet-18 weights.

## Required policy artifact format

Magnitudes must be integer levels from 0 through 9, probabilities must be
between 0 and 1, and operation names must exist in `src/augmentations.py`.
Example structure:

```json
{
  "iteration": 100,
  "sub_policies": [
    [
      {"op": "Rotate", "prob": 0.5, "mag": 4},
      {"op": "Contrast", "prob": 0.3, "mag": 2}
    ]
  ]
}
```

The real artifact must contain five sub-policies, each with two operations.
Do not edit the reported score into this file as a substitute for the actual
policy selected by the search run.

## Output files after a successful run

- `paired_summary.csv`: per-seed validation-selected epoch and held-out test
  metrics for both arms.
- `seed_<n>/baseline/history.json` and `seed_<n>/policy/history.json`:
  training and validation curves.
- `seed_<n>/<arm>/test_metrics.json`: test metrics, per-class precision,
  recall and F1, and confusion matrix.
- `seed_<n>/<arm>/best_model.pth`: validation-selected model checkpoint.
- `experiment_report.json`: configuration, split sizes, policy hash and results.

The reported search reward (0.89306) is not treated as test F1. A claim that the
policy beats baseline should be made only after comparing the measured paired
test macro-F1 values from this run.
