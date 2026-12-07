# RL Augmentation Policy Search: Project Overview & Roadmap

*Last updated: 2026-12-07*

This file covers:
1. What the project is
2. What's been done
3. Current results, and how to read them
4. What still needs doing
5. What results would make it a very good project

---

## 1. What the project is about

### The problem
The task is classifying **Indian paintings into 14 traditional art styles**: Bhil, Cheriyal, Chittara, Gond, Kalamkari, Kalighat, Madhubani, Pahari, Pattachitra, Pichwai, Santhal, Tanjore, Thangka and Warli.

The dataset is small: **2,800 images, 200 per style**. With so little data, classifiers usually need **data augmentation**, meaning randomly altered copies of the training images (rotated, sheared, brighter, and so on) that help the model generalize.

This dataset has a catch: **the standard augmentations hurt it.** Paintings carry their style in colour palettes, symmetry and fine patterns, and generic transformations (colour inversion, solarize, heavy cutout) damage exactly those cues. In this project's baseline experiments, *no augmentation* beat AutoAugment, RandAugment, TrivialAugment and random augmentation.

### The idea
Instead of picking augmentations by hand, **use reinforcement learning to search for an augmentation policy that suits this art.** This follows the AutoAugment approach:

```
LSTM controller ──samples──▶ augmentation policy (5 sub-policies × 2 operations)
       ▲                                  │
       │                                  ▼
 REINFORCE update ◀── reward ── train a small CNN with the policy,
 (favour policies     (val macro-F1)   score it on the validation set
  that scored well)
                    repeat for N iterations → best policy
                                  │
                                  ▼
            Final check: train ResNet-18 with vs. without the policy,
            compare on the held-out test set
```

- **Search space:** 17 image operations (Rotate, ShearX/Y, TranslateX/Y, Horizontal/VerticalFlip, Brightness, Contrast, Color, Sharpness, Cutout, Posterize, Solarize, AutoContrast, Equalize, Invert). Each has a probability and a magnitude.
- **Controller:** an LSTM that outputs operations, probabilities and magnitudes. It's trained with **REINFORCE** (a policy-gradient method), using a moving-average baseline and an entropy bonus.
- **Reward:** validation **macro-F1**, the average F1 across the 14 styles, so each style counts equally.
- **Models:** a small, fast CNN scores candidate policies during the search. **ResNet-18** is the final test model.

### In one sentence
> An RL system (LSTM controller + REINFORCE) that searches for image-augmentation policies for classifying 14 Indian painting styles, where standard augmentations hurt accuracy.

---

## 2. What has been done

### Data
| Item | Status | Where |
|---|---|---|
| Dataset audit (formats, sizes, duplicates) | ✅ Done | `run_stage0.py`, `results/stage0_dataset_audit.md` |
| Stratified 70/15/15 split (1,960 / 420 / 420), near-duplicates kept in the same split | ✅ Done | `run_stage1.py`, `results/stage1_split_statistics.md` |
| Training subsets (10 / 20 / 50 images per class, plus full) | ✅ Done | `run_stage1.py` |
| Dataset and split files in the repo | ❌ Not included (git-ignored) | You need the image folder separately |

### Building blocks
| Item | Status | Where |
|---|---|---|
| 17 augmentation operations + `Policy` class | ✅ Done | `src/augmentations.py` |
| Search-space definitions (full and "art-safe") | ✅ Done | `src/search_space.py` |
| ProxyCNN and ResNet-18 models, training and evaluation | ✅ Done | `src/child_model.py`, `src/train_eval.py` |
| LSTM controller + REINFORCE trainer | ✅ Done | `src/rl_controller.py`, `src/rl_search.py` |

### Experiments
| Experiment | Status | Result |
|---|---|---|
| Baselines: 6 strategies × 4 data sizes × 3 seeds = **72 runs** (ProxyCNN, 96×96) | ✅ Run | Best: **no augmentation, 0.5756** val macro-F1 |
| RL search, 10 iterations | ✅ Run | 0.1309 |
| RL search, 20 iterations, CPU, 20% of data | ✅ Run | 0.2744 |
| RL search, **100 iterations, GPU** | ✅ Run | **0.89306** best search score (see §3) |
| Random-search control (`run_stage7.py`) | ⚠️ Code only, no results | — |
| Final training with the best policy (`run_stage8.py`) | ⚠️ Code only. Policy loading is a TODO | — |
| Stages 9–12 (data efficiency, ablations, analysis, report) | ⚠️ Code only, no results | — |
| **ResNet-18 held-out test F1** | 🟡 **Owner-reported; original artifacts lost** | **0.91234**; run metadata and paired baseline unavailable |

### Reporting and tooling (latest round)
- **Reports corrected.** The README, demo guides, slide notes and `visual_app.py` had claimed an RL score of **0.5891 (+2.3%)**, a number with no result file behind it. They now distinguish the recorded 100-iteration search score from the project owner's subsequently reported ResNet-18 test F1 of **0.91234**. The original final-run files are lost; the owner-reported score is documented separately and is not independently reproducible from this checkout.
- **The baseline model is now described correctly.** The 0.5756 baseline is a **ProxyCNN at 96×96** (`experiments/baselines.py`), not ResNet-18.
- **`run_final_policy_comparison.py` is available for reruns on Colab:**
  - It replays the saved policy with the search's own operations (`src/search_policy_ops.py`, an exact copy of the search code). This is needed because the search's operations behave differently from `src/augmentations.py`.
  - `--data-root` reuses the original splits (remapping their paths) or builds a new 70/15/15 split.
  - It reports test macro-F1 as mean ± std per arm, per-seed differences, seeds won, and a paired t-test.
  - It passed an end-to-end smoke test (on synthetic images, so the numbers there mean nothing).
- Instructions: `results/final_policy_comparison/README.md`.

### Demo
- Streamlit apps: `professional_app.py`, `visual_app.py`, `app.py`, `demo_app.py`. Some views **simulate** RL learning for presentation; they don't replay recorded runs.

---

## 3. Current results, and how to read them

### Baselines (ProxyCNN, 96×96, full training split, validation macro-F1)
| Strategy | F1 | vs. none |
|---|---|---|
| **No augmentation** | **0.5756** | — |
| Random augmentation | 0.4564 | −20.7% |
| TrivialAugment | 0.4519 | −21.5% |
| AutoAugment | 0.4353 | −24.4% |

How the no-augmentation baseline grows with training data: 0.185 → 0.297 → 0.416 → 0.576 across the four data sizes. More data helps a lot.

> `results/baselines.csv` (the 72-row source) is git-ignored, so these figures come from the project docs. Keep the CSV with your results.

### RL search (100 iterations, GPU)
| Iteration | Best F1 so far |
|---|---|
| 1 | 0.371 |
| 5 | 0.429 |
| 100 | **0.893** |

Source: `results/rl_search_realistic/search_history.json` and checkpoints.

### Why 0.893 does not mean "beat the baseline" yet
1. **Different models.** The search scored policies with its own CNN on 64×64 images (likely `run_rl_colab_maximum.py`). The baseline is the ProxyCNN at 96×96.
2. **Selection bias.** 0.893 is the **best of about 500 policies, all scored on the same validation set**. Picking the maximum of many noisy scores overstates how well the winner will do on new data.
3. **Unclear policy.** `best_policy.json` records `beat_baseline: false` and notes the saved policy may not be the one that produced 0.893.

**What's needed:** the owner-reported ResNet-18 F1 of 0.91234 is now recorded, but without the lost run configuration and paired baseline it does not establish that the saved RL policy beat no augmentation. Reproduce the paired test in §5 (same model, same split, same seeds, scored on the untouched test set) to settle that claim.

---

## 4. What still needs to be done

In priority order. **Steps 1–2 are what's needed for a valid "beats the baseline" result.**

### Must do
1. **Restore/reproduce the ResNet-18 comparison metadata** (`run_final_policy_comparison.py`) on a Colab GPU. The owner reports a test F1 of 0.91234, but the original output artifacts are lost. Recover the original logs/configuration if possible; otherwise rerun with 3 seeds (5 is better) and all comparison arms to produce auditable mean, standard deviation, and paired differences.
2. **Report the standard-augmentation arms from that same run.** ✅ *Script support added.* The old baseline table is ProxyCNN-only. The script now trains torchvision's AutoAugment, RandAugment and TrivialAugment on the same ResNet-18 setup and reports the RL policy minus each of them, so the final table compares like with like.
3. **Run the random-search control** (`run_stage7.py`) with the same evaluation budget as the RL search. This answers whether RL beat random sampling, and examiners will ask.

### Should do
4. **Save the policy together with its score** in the search scripts, so the winning policy can never again be separated from its score. Then optionally rerun a shorter search and test *that* policy.
5. **Fix hard-coded paths.** `run_stage1.py` and `configs/data.yaml` point at `c:\Users\Himabindu\...`. Make them take a `--data-root` argument.
6. **Finish `run_stage8.py`.** It has a TODO for parsing the policy.
7. **Commit `results/baselines.csv`** (or a copy), so the baseline numbers can be traced to a file.

### Nice to have
8. **Ablation.** Drop each operation from the best policy in turn and measure the change, to show *which* operations help painting styles.
9. **Per-class analysis.** Which styles gain or lose under the policy (e.g. does it help Madhubani but hurt Tanjore?).
10. **Tidy the docs.** About 40 overlapping Markdown files: merge them into the README, this roadmap and one demo guide.
11. **Label the demo simulations** clearly in the Streamlit apps.

---

## 5. Results that would make this a very good project

All numbers below are **ResNet-18 test macro-F1 from `run_final_policy_comparison.py`**. All arms share the same split, seeds, epochs and starting weights. Search scores and validation scores don't count here.

### How big a gap is real?
The test set has **420 images (30 per style)**. One image is about 0.24% of the set, and runs with different seeds typically differ by **1–2 F1 points** (1 point = 0.01). So:
- a gap **under ~1 point** is noise;
- a gap of **~2+ points that holds on every seed** is a real effect.

Check the noise level in your run from `test_macro_f1_std` in `experiment_report.json`. A convincing win is clearly larger than that std.

### Target tiers

| Tier | Policy vs. no-augmentation (ResNet-18, test macro-F1) | What you can claim |
|---|---|---|
| ❌ Not a win | Mean gap ≤ +1 point, or policy loses on most seeds | "RL policy performs on par with no augmentation" (still a valid finding) |
| 🟡 Weak win | Mean gap +1 to +2 points, policy wins on 2 of 3 seeds | "Small, not yet reliable improvement" |
| ✅ **Good** | Mean gap **≥ +2 points**, policy wins on **every seed** | "RL-discovered policy improves test macro-F1 by X ± Y" |
| 🏆 **Very good** | Mean gap **≥ +3 points**, wins on **all 5 seeds**, paired t-test **p < 0.05** | "Consistent, statistically supported improvement" |

### What else makes it very good
A strong project also shows these on the **same ResNet-18 setup**:
- **RL policy > AutoAugment, RandAugment and TrivialAugment.** That shows the search found something better than off-the-shelf policies on painting data.
- **RL search > random search** at an equal budget. That shows the RL part matters.
- **An ablation explaining *why*.** For example, geometric operations help while colour-distorting ones hurt, consistent with art styles being defined by palette and pattern.
- **Per-class gains.** Show which styles improve, and that none collapse.

### An example of a strong final table (structure only, fill in measured values)

| Method (ResNet-18, 5 seeds) | Test macro-F1 (mean ± std) | Δ vs. none | Seeds won |
|---|---|---|---|
| No augmentation | _measured_ | — | — |
| AutoAugment | _measured_ | _measured_ | _measured_ |
| TrivialAugment | _measured_ | _measured_ | _measured_ |
| Random search best policy | _measured_ | _measured_ | _measured_ |
| **RL-discovered policy** | _measured_ | _measured_ | _measured_ |

### Legitimate ways to improve the odds
- **`--imagenet-pretrained`** for every arm. This raises all scores and usually makes augmentation more helpful. Report that you used it.
- **Search in the "art-safe" space** (`src/search_space.py`), which excludes Invert, Solarize and similar operations. That rules out operations already known to hurt.
- **Average the reward over 2 seeds** during the search, so noisy lucky policies aren't selected.
- **Search with a model closer to the final one** (e.g. a small ResNet at 96–128 px), so the winning policy carries over better.
- **Use more seeds** (5 instead of 3) in the final comparison. This doesn't change the effect, but it makes a real one easier to show.

Whatever the outcome, report the measured numbers. A well-run comparison where the policy only ties no augmentation is still a sound result. A claimed win that nobody can reproduce isn't.

---

## Key files

| Purpose | File |
|---|---|
| Main readme (results corrected) | `README.md` |
| This roadmap | `PROJECT_ROADMAP.md` |
| Detailed honest project guide | `PROJECT_SUMMARY_FOR_REVIEW.md` |
| Final comparison script + instructions | `run_final_policy_comparison.py`, `results/final_policy_comparison/README.md` |
| Search operations used by the GPU run | `src/search_policy_ops.py` (verbatim from `run_rl_colab_maximum.py`) |
| 100-iteration search record | `results/rl_search_realistic/` |
| Baseline runner | `experiments/baselines.py` |
| RL core | `src/rl_controller.py`, `src/rl_search.py` |
