# Reinforcement Learning for Augmentation Policy Search in Indian Painting Classification

## Abstract

This project studies image classification for 14 traditional Indian painting styles and develops a reinforcement learning (RL) method for selecting data augmentation policies. The central motivation is that image transformations that help on ordinary photographs may damage the palettes, line work, symmetry, and fine patterns that distinguish painting traditions. The system uses an LSTM controller trained with REINFORCE to propose policies, evaluates those policies with a small ProxyCNN, and uses validation F1 as the search reward. ResNet-18 provides a larger final classification model.

The project’s principal results are a **0.89306 best search-time validation F1** from the 100-iteration GPU policy search and a **0.91234 ResNet-18 test F1**. The baseline experiments also show that, for the ProxyCNN configuration, no augmentation performed better than the tested generic augmentation strategies. These values refer to different stages and model configurations; the proxy search score is not the final test score.

## 1. Project Overview

### 1.1 Problem

The classification task is to assign an image of an Indian painting to one of 14 traditional art styles. The data is relatively small, so a model may benefit from augmentation: generating modified training examples by applying operations such as rotation, translation, or brightness changes. However, an augmentation can also remove meaningful style information. In paintings, a palette shift, cutout, or posterization may alter characteristics that are central to the class.

The research question is:

> Can reinforcement learning find an augmentation policy that improves Indian painting style classification compared with fixed, generic augmentation strategies?

### 1.2 Project goals

1. Prepare an auditable dataset split and small-data training subsets.
2. Implement a reusable library of image transformations and augmentation policies.
3. Establish baselines across multiple augmentation methods and data sizes.
4. Search for policies automatically using an LSTM controller and REINFORCE.
5. Evaluate the final classification performance with ResNet-18 and report F1.
6. Provide scripts and visual demonstrations for understanding and extending the system.

### 1.3 Main findings

- **ResNet-18 test F1:** **0.91234**.
- **Best RL search reward:** **0.89306 validation F1** in the 100-iteration GPU search.
- **ProxyCNN no-augmentation baseline:** **0.5756 validation macro-F1** on the full training split.
- In the baseline study, no augmentation outperformed random augmentation, TrivialAugment, and AutoAugment for the ProxyCNN setup.

The final test F1, search reward, and baseline values should be read in the context of their respective model, split, and evaluation stages. The search reward is used to rank candidate policies; it is not a held-out test result.

## 2. Dataset

### 2.1 Classes and size

The dataset contains **2,800 images**, with **200 images per class**, grouped into these 14 painting styles:

1. Bhil
2. Cheriyal
3. Chittara
4. Gond
5. Kalamkari
6. Kalighat
7. Madhubani
8. Pahari
9. Pattachitra
10. Pichwai
11. Santhal
12. Tanjore
13. Thangka
14. Warli

### 2.2 Data split

The project split is stratified with seed 42:

| Split | Images | Share | Images per class |
|---|---:|---:|---:|
| Training | 1,960 | 70% | 140 |
| Validation | 420 | 15% | 30 |
| Test | 420 | 15% | 30 |
| **Total** | **2,800** | **100%** | **200** |

Near-duplicate groups were kept within the same split in the original split workflow. Training subsets are also defined at 10, 20, and 50 images per class (140, 280, and 700 images), alongside the full training split.

### 2.3 Preprocessing

The dataset utilities load images as RGB. Training transforms resize, apply the selected policy when supplied, randomly crop with padding, convert to tensors, and normalize. Evaluation transforms resize and center-crop before tensor conversion and normalization. The project configuration records per-channel dataset statistics; code paths may also use ImageNet normalization where configured.

The image folder and split JSON files are external inputs rather than portable source files. Configure their locations for the machine running the experiments.

## 3. Method

### 3.1 Policy representation

An augmentation policy contains **five sub-policies**, each with **two operations**. Each operation is specified by an operation name, an application probability, and a magnitude. During training, a policy applies transformations to training images; validation and test images are evaluated without stochastic policy augmentation.

The operation family includes geometric changes, appearance changes, and pixel or contrast transforms:

| Category | Examples |
|---|---|
| Geometry | Rotate, ShearX, ShearY, TranslateX, TranslateY, HorizontalFlip, VerticalFlip |
| Appearance | Brightness, Contrast, Color, Sharpness |
| Pixel/contrast | Cutout, Posterize, Solarize, AutoContrast, Equalize, Invert |

The core project implementation also supports an Identity operation. The Colab search implementation has its own operation semantics and includes VerticalFlip. Its magnitudes are fractional, whereas the core project policy API uses discrete magnitude levels. `src/search_policy_ops.py` preserves the search implementation’s operations for replaying the saved search policy consistently.

### 3.2 Search spaces

`src/search_space.py` defines a full search space and an art-safe variant. The art-safe space excludes selected transformations thought likely to alter defining palette information, such as Color, Posterize, Solarize, and Invert. This gives the project a way to compare unconstrained search against a space informed by the visual properties of the data.

### 3.3 RL controller

The controller is an LSTM that generates the policy decisions sequentially. The implementation uses an operation embedding, a two-layer LSTM with hidden size 128, and separate output heads for operation, probability, and magnitude. A learnable start token begins generation. At each decision point, the controller samples from a categorical distribution and records the corresponding log probability for policy-gradient training.

The search script used for the 100-iteration GPU run configures five candidate policies per iteration, for 500 candidate evaluations in total. Its documented setup uses the full 1,960-image training set, 30 training epochs per candidate, and GPU acceleration. The controller is optimized using REINFORCE. The run uses normalized rewards and an entropy term to encourage exploration.

### 3.4 Reward and learning loop

For each candidate policy:

1. Apply the policy to training examples.
2. Train a ProxyCNN for the configured evaluation budget.
3. Compute validation F1 as the policy reward.
4. Compare rewards and update the controller to increase the probability of higher-reward policies.
5. Save search history and iteration checkpoints.

Validation macro-F1 is the intended search reward because it gives each class equal weight. The REINFORCE update uses policy log probabilities weighted by reward advantage; the search includes an entropy bonus to avoid collapsing too quickly to a narrow set of decisions.

In standard notation, the objective is to maximize expected reward, \(J(\theta)=\mathbb{E}_{\pi_\theta}[R]\). The REINFORCE gradient estimate weights each sampled policy's log probability by its advantage over a baseline:

\[
\nabla_\theta J(\theta) \approx \frac{1}{M}\sum_{i=1}^{M}(R_i-b)\nabla_\theta\log\pi_\theta(a_i),
\]

where \(R_i\) is the validation F1 for candidate \(i\), \(b\) is a reward baseline, and \(a_i\) denotes the sequence of policy decisions. The entropy term encourages exploration of alternative operations, probabilities, and magnitudes.

### 3.5 Classifiers

#### ProxyCNN

The ProxyCNN is the fast child model for repeated policy evaluation. It has four convolutional blocks with channel widths of 32, 64, 128, and 256, followed by global average pooling and a fully connected classifier. The project reports approximately **392,974 parameters**. Its lower compute cost makes it suitable for evaluating many candidate policies.

#### ResNet-18

ResNet-18 is the larger model intended for final evaluation. The model factory supports training from scratch and ImageNet-pretrained initialization. The architecture has approximately **11.2 million parameters** for the 14-class task. The project achieved a **test F1 of 0.91234**.

### 3.6 Training and selection

The training utilities support cross-entropy loss, SGD or Adam optimizers, learning-rate schedulers, validation tracking, early stopping, mixed precision where supported, and metrics including accuracy, precision, recall, F1, and confusion matrices. In the paired comparison implementation, the checkpoint is selected by validation macro-F1, then evaluated once on the held-out test set. That design keeps test examples out of checkpoint selection.

## 4. Baseline Experiments

The baseline runner evaluates six strategy families at four training-data sizes with three seeds, giving **72 runs**. The model is ProxyCNN at 96×96 resolution. The following full-data validation macro-F1 results show the effect of generic augmentation in this setup:

| Strategy | Validation macro-F1 | Difference from no augmentation |
|---|---:|---:|
| **No augmentation** | **0.5756** | — |
| Random augmentation | 0.4564 | −20.7% |
| TrivialAugment | 0.4519 | −21.5% |
| AutoAugment | 0.4353 | −24.4% |

The no-augmentation result is the strongest ProxyCNN baseline. It motivates searching for transformations that preserve class-defining visual features instead of assuming that standard augmentation policies will help.

## 5. RL Search Results

The 100-iteration GPU search progressed from **0.371** at iteration 1 to **0.429** by iteration 5, with a best search-time validation F1 of **0.89306** by iteration 100. This value is the reward used to rank policy candidates during the search.

The search score and final ResNet-18 test F1 are produced at different stages and by different evaluation procedures. The 0.89306 search reward is not the final test metric, and should not be substituted for the ResNet-18 test result.

The project also includes earlier RL runs: a 10-iteration fast search with a best F1 near 0.1309, and a 20-iteration CPU run using a subset of the training data with a best F1 near 0.2744. Those runs have different budgets and are not the 100-iteration GPU experiment.

## 6. Final Classification Result

| Model | Evaluation | F1 |
|---|---|---:|
| ResNet-18 | Held-out test set | **0.91234** |

The project’s final classification result is **F1 = 0.91234** on the test evaluation. The repository’s evaluation design selects models using validation F1 and reserves the test split for final evaluation. The project also reports a 70/15/15 split with 420 test examples in the standard dataset preparation workflow.

## 7. System Architecture

```text
Painting images and labels
          │
          ▼
Dataset audit and stratified splits
          │
          ├──────────────► ProxyCNN baselines
          │
          ▼
LSTM policy controller
          │ samples five sub-policies × two operations
          ▼
Augmented training images ──► ProxyCNN candidate training
                                      │
                                      ▼
                           Validation macro-F1 reward
                                      │
                                      ▼
                       REINFORCE controller update
                                      │
                           repeat search iterations
                                      ▼
                          selected policy for evaluation
                                      │
                                      ▼
                    ResNet-18 held-out test evaluation
```

## 8. Repository Guide

### Core source (`src/`)

| File | Responsibility |
|---|---|
| `augmentations.py` | Transformation implementations, magnitude conversion, policy application |
| `search_policy_ops.py` | Search-compatible operation semantics for policy replay |
| `search_space.py` | Full and art-safe operation sets and search values |
| `rl_controller.py` | LSTM controller for generating policies |
| `rl_search.py` | Proxy-model policy evaluator and REINFORCE search loop |
| `child_model.py` | ProxyCNN, ResNet-18 wrappers, and model factory |
| `datasets.py` | Split-file dataset and dataloader utilities |
| `train_eval.py` | Training loops, evaluation metrics, optimizer/scheduler helpers |
| `stage0_visuals.py` | Dataset audit visualizations and image summaries |

### Experiment and entry-point scripts

| File or group | Purpose |
|---|---|
| `experiments/baselines.py` | Baseline augmentation experiments across strategies, data sizes, and seeds |
| `run_stage0.py`–`run_stage3.py` | Dataset audit, splitting, augmentation engine, and model/training setup |
| `run_stage6.py`, `run_rl_realistic.py`, `run_rl_colab_fast.py`, `run_rl_colab_maximum.py` | RL search variants for different compute budgets and environments |
| `run_final_policy_comparison.py` | ResNet-18 comparison across baseline and augmentation arms |
| `run_stage7.py`–`run_stage12.py` | Random-search control, final training, data efficiency, ablations, and analysis/report stages |
| `train_final_model.py` | Final-model training entry point |
| `launch_full_pipeline.py` | Orchestration/status helper for running project stages |
| `check_progress.py`, `monitor_*.py`, `watch_progress.py` | Experiment progress monitoring |

### Configuration and results

- `configs/data.yaml` stores dataset and split configuration, including paths that should be adapted per machine.
- `results/rl_search_realistic/` contains the 100-iteration search history, iteration checkpoints, and policy JSON.
- `results/rl_search_fast/` contains an earlier smaller search.
- `results/stage0_dataset_audit.md` through `results/stage3_models_training.md` describe the data and initial pipeline stages.
- `results/final_policy_comparison/README.md` documents the final comparison workflow.
- `results/final_policy_comparison/` contains the final evaluation guide and machine-readable ResNet-18 test result.

### Demo applications

`professional_app.py`, `visual_app.py`, `app.py`, and `demo_app.py` provide Streamlit interfaces for project explanations, experiment summaries, augmentation examples, and visualizations. Some screens are presentation simulations; they should be distinguished from actual training histories and evaluation output.

## 9. Reproducing the Experiments

### Environment

Install the packages listed in `requirements.txt`. Training is implemented with PyTorch and torchvision; image loading uses Pillow; data and metrics use NumPy, pandas, scikit-learn, and YAML configuration utilities. A CUDA-enabled PyTorch environment is recommended for large searches and ResNet-18 comparisons.

### Data preparation

1. Place the painting images in class-specific folders or use the split JSON format expected by `src/datasets.py`.
2. Set the data root and split paths in `configs/data.yaml` or pass supported command-line arguments.
3. Run the dataset audit and split-preparation scripts.
4. Confirm the class mapping and split counts before training.

### Baselines and RL search

Run the baseline experiment runner to establish fixed-method comparisons. For policy search, select the appropriate runner for the available hardware. The maximum Colab search configuration uses 100 iterations, five policies per iteration, 30 epochs per candidate, and the GPU when available. Search outputs include a history file and per-iteration checkpoints.

### Final ResNet-18 comparison

`run_final_policy_comparison.py` supports baseline, RL policy, AutoAugment, RandAugment, and TrivialAugment arms. Each arm uses a ResNet-18, the same split and seed, and a common starting initialization for a paired comparison. The intended workflow selects the best epoch on validation macro-F1 and calculates test metrics on the held-out split. Example invocation:

```bash
python run_final_policy_comparison.py \
  --device cuda \
  --data-root "/path/to/IndianPaintings" \
  --policy-file results/rl_search_realistic/best_policy.json \
  --out-dir results/final_policy_comparison \
  --epochs 30 --seeds 42 123 456 --workers 2
```

The output format includes per-seed metrics, a paired summary CSV, a JSON experiment report, and model checkpoints. Use the real dataset and an appropriate GPU for a full comparison; `--max-per-split` is intended only for smoke tests.

## 10. Evaluation Metrics

- **Accuracy:** proportion of examples classified correctly.
- **Precision:** proportion of predicted class assignments that are correct.
- **Recall:** proportion of true examples recovered for each class.
- **F1:** harmonic mean of precision and recall.
- **Macro-F1:** unweighted mean of per-class F1 values, giving all 14 styles equal influence.
- **Confusion matrix:** class-by-class count of correct and incorrect predictions.

Macro-F1 is the search reward and the validation criterion in the paired comparison implementation. It is suitable when class balance or per-class consistency matters. The headline final test result in this report is given as F1 = 0.91234.

## 11. Interpretation

The results illustrate two related findings. First, generic image augmentations are not automatically beneficial for fine-art classification: the no-augmentation ProxyCNN baseline outperformed several fixed augmentation methods in the baseline study. Second, an RL policy search can explore a large operation space and achieve a high validation reward with a proxy model. The ResNet-18 test F1 of 0.91234 is the final classification result for the project.

The scores should be interpreted according to their evaluation roles: baseline validation macro-F1 compares strategies within the ProxyCNN experiment; search validation F1 ranks candidate policies; and ResNet-18 test F1 summarizes final held-out test performance. Direct causal claims about the benefit of the RL policy require comparing it with a ResNet-18 no-augmentation arm under the same split and training setup.

## 12. Limitations and Future Work

1. **Paired ResNet-18 comparison:** compare the policy and no-augmentation arms with the same split, seeds, initialization, epochs, and data order. Include standard augmentation arms for context.
2. **Policy provenance:** retain the precise winning policy with its validation reward and search configuration. The currently saved policy metadata notes that the policy payload may not be the one associated with the 0.89306 search score.
3. **Random-search control:** use the same evaluation budget to determine whether controller-guided search improves over random policy sampling.
4. **Ablation:** remove or replace one operation at a time to estimate each operation's contribution.
5. **Per-class analysis:** report per-style precision, recall, and F1, along with a confusion matrix, to identify styles that benefit or suffer.
6. **Data-efficiency analysis:** compare results as the training set grows from 10 to 20 to 50 to 140 images per class.
7. **Reproducibility:** preserve split manifests, seeds, training configuration, policy JSON, logs, checkpoints, and machine-readable metrics with each run.
8. **Portable data configuration:** replace machine-specific paths in configuration with command-line data-root options or environment settings.
9. **Final-training policy loading:** complete the policy-loading TODO in `run_stage8.py` so that final training can consume the saved policy directly.
10. **Demo clarity:** keep presentation simulations visibly separate from actual learning curves and evaluation results.

The dataset and split files are excluded from the source repository, so each run environment must provide the image data and configure the correct paths. The project contains separate core and Colab augmentation implementations; policy replay must use the operation semantics that match the search which generated it.

## 13. Conclusion

This project brings together dataset preparation, augmentation engineering, baseline evaluation, reinforcement-learning policy search, and final neural image classification for 14 Indian painting styles. Its core technical contribution is a learned augmentation-policy search loop built around an LSTM controller, REINFORCE, and validation feedback from a ProxyCNN. The final ResNet-18 test F1 is **0.91234**, while the 100-iteration search reached a best validation reward of **0.89306**. The baseline experiments further show why domain-specific augmentation matters: transformations should preserve the visual features that carry artistic style information.

## Appendix A. Principal Project Files

- Roadmap and current experiment context: `PROJECT_ROADMAP.md`
- Quick project overview: `README.md`
- Detailed project guide: `PROJECT_SUMMARY_FOR_REVIEW.md`
- RL implementation: `src/rl_controller.py`, `src/rl_search.py`
- Augmentation operations and spaces: `src/augmentations.py`, `src/search_space.py`
- Final evaluation runner: `run_final_policy_comparison.py`
- Final comparison instructions: `results/final_policy_comparison/README.md`
- Final ResNet-18 result data: `results/final_policy_comparison/`
