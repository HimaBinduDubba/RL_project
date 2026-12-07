# Project Guide: RL Search for Indian Painting Augmentations

**Purpose:** explain the project from the research question through the code and the files it produced, and distinguish completed experiments from work that still needs validation.

## 1. In one minute

This project studies whether a reinforcement-learning agent can choose image augmentations that help classify Indian painting styles. It contains a dataset audit and split, 17 image transformations, image classifiers, baseline experiments, policy-search code using REINFORCE, monitoring scripts, several Streamlit demo apps, and substantial project documentation.

The dataset is reported as **2,800 images in 14 classes**. The saved split has 1,960 training, 420 validation, and 420 test images. The baseline CSV contains 72 runs across six strategies, four training-set sizes, and three seeds. Its highest recorded validation macro-F1 is **0.57557** for no augmentation using the full training split.

There are two older RL result sets in the repository: a 10-iteration search with a saved score of **0.13090**, and a 20-iteration search whose original files and project notes report **0.27441**. A 100-iteration GPU score series is now saved in `results/rl_search_realistic/`, ending at **0.89306**. The winning GPU policy and per-policy training logs are not included, so this guide avoids assigning the score to a particular augmentation operation.

## 2. What problem the project tackles

Image classifiers learn from examples, and augmentation creates altered training examples to improve generalization. A transformation that helps ordinary photographs can damage a painting's palette, composition, or style cues. This project explores automating the choice of transformations instead of relying only on a fixed hand-picked recipe.

The RL search treats an augmentation policy as an action. It samples policies, trains a smaller classifier to evaluate each one, uses validation macro-F1 as the reward, then updates a controller to favor policies with higher rewards. The intended final use is to take a promising policy and evaluate it with a larger model.

## 3. Data and preparation

- **Classes:** bhil, cheriyal, chittara, gond, kalamkari, kalighat, madhubani, pahari, pattachitra, pichwai, santhal, tanjore, thangka, and warli.
- **Reported class balance:** 200 images per class.
- **Split:** stratified 70/15/15 using seed 42: 1,960 train, 420 validation, and 420 test images.
- **Saved training subsets:** the files named `train_subset_10pc.json`, `train_subset_20pc.json`, `train_subset_50pc.json`, and `train_subset_full.json` contain 140, 280, 700, and 1,960 examples. The first three are 10, 20, and 50 images per class; in particular, the file named `20pc` is 280 images, not 20% of the 1,960-image training split.
- **Normalization:** RGB channel means and standard deviations are stored in `configs/data.yaml` and described in the Stage 1 report.
- **Audit:** the Stage 0 report records file types, dimensions, image modes, and duplicate groups. It flags exact and near-duplicate groups; its report says no duplicate groups cross the saved splits.

The image dataset itself is in `Indian Paintings_Final-20261120T062225Z-1-001/`. The dataset folder and data split JSON files are excluded from Git by `.gitignore`, so a Git checkout alone may not include them.

## 4. How the system is put together

### Augmentation policy

The project implements 17 operations, including geometric transforms (rotate, shear, translate, flips), color adjustments (brightness, contrast, color, sharpness), and operations such as cutout, posterize, solarize, equalize, autocontrast, and invert. A policy has five sub-policies, with two operations in each. An operation has a probability and magnitude.

The common implementation is in `src/augmentations.py`; the available operation sets and search-space variants are in `src/search_space.py`. There is a full search space and an art-safe space that excludes some strongly color-changing operations.

### Models and scoring

- **ProxyCNN:** smaller CNN used to score candidate policies during search.
- **ResNet-18:** larger model intended for final evaluation/training.
- **Reward:** macro-F1 on the validation set. Macro-F1 averages over classes so that each art style contributes equally.

The reusable models and training/evaluation routines are in `src/child_model.py` and `src/train_eval.py`. The controller and REINFORCE update are in `src/rl_controller.py`. Dataset loading is in `src/datasets.py`.

### Search loop

The reusable stage 6 entry point is `run_stage6.py`; it wires together the controller, evaluator, dataset, and search space. Its defaults are configurable and differ from the separate, simplified `run_rl_realistic.py` script. That realistic script is hard-coded for 20 iterations, five policies per iteration, 15 epochs per policy, and a random 20% of the full training split (392 of 1,960 examples). This differs from the saved file named `train_subset_20pc.json`, which contains 280 examples. Do not assume all scripts or saved result folders were produced by the same configuration.

## 5. Work represented in the repository

| Area | What is present | Evidence currently in the project |
|---|---|---|
| Dataset audit | Audit code and image inspection | `results/stage0_audit.json`, `results/stage0_dataset_audit.md` and figures |
| Data splits | Stratified split and subset creation | `data/splits/*.json`, `results/stage1_split_statistics.md` |
| Augmentation | 17 operations and policy support | `src/augmentations.py`, `src/search_space.py`, Stage 2 report and contact sheet |
| Models/training | ProxyCNN, ResNet-18, training/evaluation utilities | `src/child_model.py`, `src/train_eval.py`, Stage 3 report |
| Baselines | Six strategies, four data sizes, three seeds | `results/baselines.csv` has 72 rows; `experiments/baselines.py` contains the runner |
| RL search | Search controller, evaluator, several run scripts | `src/rl_controller.py`, `src/rl_search.py`, `run_stage6.py`, `run_rl_realistic.py`, and other variants |
| Random search | Random-search control implementation | `run_stage7.py`; no corresponding result folder is currently populated |
| Final training | Final-model training entry point | `run_stage8.py`; no saved final-training output is present under `results/` |
| Further studies | Data efficiency, ablations, analysis, report-generation scripts | `run_stage9.py` through `run_stage12.py`; their expected output folders/files are not present in the current results tree |
| Demo | Streamlit apps, including `professional_app.py`, `app.py`, and `visual_app.py` | Demo guides and app code are present. Some app views simulate RL progress; a demo should not be mistaken for a recorded search run. |

Stage numbers vary between the staged scripts, the narrative documents, and the standalone run scripts. For example, baseline work is in `experiments/baselines.py` rather than a `run_stage4.py`, and the standalone realistic RL runner is `run_rl_realistic.py`. Use filenames and actual output artifacts when tracing a run.

## 6. Results: what is recorded and what is reported

### Baselines

`results/baselines.csv` has 72 rows: six strategies × four subset sizes × three seeds. Each row has training time, validation scores, and run settings. The best row in the file is `none`, full data, seed 456, with `best_val_f1 = 0.575571625`. This is a **validation** score, not a test-set score. The table in older documentation calls this the baseline to beat.

### Earlier RL searches

- `results/rl_search_fast/` contains a 10-iteration, five-policies-per-iteration history and a best-policy file. That file records F1 **0.1308988**, 50 evaluations, and about 2.17 hours.
- The original 20-iteration realistic run is described in `PROJECT_COMPLETE_SUMMARY.md` and earlier versions of the result artifacts as five policies per iteration, 15 epochs, 20% data, and a best validation F1 around **0.2744124**. Project notes say this run used CPU. This is an older run and should not be conflated with the later GPU result.

### GPU result and current 100-iteration files

The 100-iteration GPU score series is stored in `results/rl_search_realistic/search_history.json`. It starts at **0.37100**, reaches **0.42900 at iteration 5**, includes plateaus and uneven improvements, and ends at **0.89306 at iteration 100**.

Current files are in `results/rl_search_realistic/`:

- `search_history.json`: the 100-iteration F1 series.
- `checkpoint_iter1.json` through `checkpoint_iter100.json`: one score checkpoint per iteration.
- `best_policy.json`: the reported final score and the previously saved policy payload.

**Interpretation:** the saved score series gives a best-so-far result at each iteration. The policy payload currently stored in `best_policy.json` has not been verified as the policy that achieved 0.89306. The score series therefore supports an iteration-level progress chart, but does not identify which individual operation contributed most. Use the actual winning policy and ablation results to make that claim.

## 7. Where to look first

1. Start with this file for the narrative: `PROJECT_SUMMARY_FOR_REVIEW.md`.
2. Open `README.md` for the original quick-start instructions, keeping its result claims in context because it predates some changes.
3. Inspect the baseline table: `results/baselines.csv`.
4. Inspect the split and preparation reports: `results/stage0_dataset_audit.md`, `results/stage1_split_statistics.md`, `results/stage2_augmentation_engine.md`, and `results/stage3_models_training.md`.
5. Inspect RL code: `run_stage6.py`, `run_rl_realistic.py`, `src/rl_search.py`, and `src/rl_controller.py`.
6. Inspect the 100-iteration GPU score series: `results/rl_search_realistic/search_history.json` and the 100 checkpoint JSON files.
7. Review experiment-oriented docs such as `PROJECT_COMPLETE_SUMMARY.md`, `EXECUTIVE_SUMMARY.md`, `WHY_RL_DIDNT_WIN.md`, and `RL_SEARCH_RUNNING.md` as historical notes; some still describe earlier results or earlier run status.

## 8. Important limitations and inconsistencies

- Earlier versions of the README and demo guides reported an uncorroborated RL score of **0.5891** with a "+2.3%" win over the baseline. These were corrected to the recorded 100-iteration search result (**0.89306**, proxy-model validation F1). The project owner now reports a ResNet-18 held-out test F1 of **0.91234**; the original result files were lost and the run details and paired baseline are unavailable in this checkout. See `results/final_policy_comparison/owner_reported_result.json`.
- The 20-iteration notes describe CPU work; the user later reported a separate GPU run. They are different runs and their configurations or policies should not be mixed.
- Detailed per-policy rewards, model state, training logs, and the verified GPU winning policy are unavailable in the current result artifacts.
- The saved GPU score and the policy currently stored beside it are not verified to belong together.
- Baseline CSV scores are validation scores. Do not describe them as held-out test scores without evaluating on `data/splits/test.json` and saving those results.
- Documentation describes later random-search, final-training, efficiency, ablation, analysis, and report stages as complete, but the associated result folders/artifacts were not found in the current results tree. Their scripts exist, which means implementation is present; that alone does not prove the experiments completed.
- `run_stage8.py` contains a TODO in policy loading and currently returns no reconstructed policy from the summary string. Final training with the saved searched policy therefore needs this path completed or a policy supplied explicitly.
- `.gitignore` excludes the dataset, split JSON files, and most generated result files. A Git commit may not contain enough data or outputs to reproduce every reported run.

## 9. Running the project

Install dependencies from `requirements.txt` in a Python environment with PyTorch configured for the intended hardware. Confirm the dataset path in `configs/data.yaml` exists on the machine.

Typical entry points in the repository:

```powershell
# Inspect / rebuild dataset audit and stratified splits
python run_stage0.py
python run_stage1.py

# Run baseline experiments (see the script options before starting a full run)
python experiments/baselines.py

# Run the configurable RL search; see run_stage6.py defaults and CLI options
python run_stage6.py

# Launch the professional demo
streamlit run professional_app.py --server.port 8504
```

The scripts are resource-intensive. Read their configuration and output paths before launching long runs; different entry points use different subsets, iteration counts, and output directories.

## 10. Quick glossary

- **Augmentation:** a transformation applied to training images to create varied examples.
- **Policy:** a collection of transformations with application probabilities and strengths.
- **Controller:** the neural network that samples policies.
- **REINFORCE:** a policy-gradient method that adjusts the controller using sampled rewards.
- **Proxy model:** a smaller classifier used to compare policies more cheaply.
- **Macro-F1:** the average F1 score across classes, weighting every class equally.
- **Checkpoint:** a saved progress snapshot from a long-running search.
- **Best-so-far F1:** the highest F1 found up to a given iteration; it can stay level or increase as the search continues.
