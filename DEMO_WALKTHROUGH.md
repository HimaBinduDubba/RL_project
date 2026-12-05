# 3-Minute Demo Walkthrough

## Launch

From the project root, start the guided app:

```powershell
streamlit run demo_app.py
```

Keep this app open before presenting. It reads the baseline CSV and current RL history from `results/`, and loads example paintings from the local dataset folder. It does not start model training.

## Presenter sequence

### 0:00–0:30 — Project at a glance

Open **Project at a glance**.

> “This project asks whether reinforcement learning can find useful image augmentations for classifying Indian painting styles. We have 2,800 images across 14 styles. The agent proposes policies, a classifier evaluates them, and the validation F1 score becomes its reward.”

Point to the flow diagram: **controller → policy → ProxyCNN → validation reward → controller update**.

### 0:30–1:05 — Show real augmentations

Open **Try augmentations**. Select a class, then demonstrate two operations, such as **Rotate** and **Contrast**. Move the magnitude slider once.

> “These are actual transformations applied to a painting from the dataset. The viewer forces the chosen operation so we can see its effect. In a learned policy, an operation may only be applied with a certain probability.”

Explain that a policy contains five sub-policies, each with two operations, probabilities, and magnitudes.

### 1:05–1:35 — Explain policy evaluation

Open **How policy evaluation works**.

> “The system trains ProxyCNN on augmented training images, evaluates it on validation images, and uses macro-F1 as the reward. Macro-F1 gives each art style equal weight. REINFORCE then updates the controller to favor policies with higher rewards.”

Point out the note that a whole-policy score cannot identify one best operation. That requires comparing the actual winning policy and running ablations.

### 1:35–2:30 — Show saved evidence

Open **Results and evidence**. Show the best baseline row and the chart of best validation F1 by strategy.

> “The baseline CSV contains 72 runs. Its best recorded validation F1 is about 0.5756 for no augmentation on the full training split. I also report a GPU search result of 0.89306.”

Show the iteration chart and score table:

> “The best F1 improves over 100 iterations, with plateaus where the search does not find a better policy and gains when it does. The final score is 0.89306.”

### 2:30–3:00 — Close with the next validation step

> “The next step is to confirm the GPU winning policy and evaluate it on the held-out test set. Then we can test which operations contributed most with ablations.”

## Before presenting

- The currently saved policy payload has not been verified as the policy that achieved 0.89306. Do not call its operations the GPU winner.
- Describe 0.5756 as the best recorded **validation** baseline. Confirm the GPU score uses the same split and metric before comparing them directly.
- Ensure the dataset folder exists locally so the augmentation page can display sample paintings.
