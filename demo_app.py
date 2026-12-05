"""Guided, evidence-aware Streamlit demo for the RL augmentation project.

Run from the project root with:
    streamlit run demo_app.py
"""

from pathlib import Path
import json
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.augmentations import OPERATIONS, apply_operation  # noqa: E402

RESULTS = ROOT / "results"
BASELINES_FILE = RESULTS / "baselines.csv"
RL_DIR = RESULTS / "rl_search_realistic"
HISTORY_FILE = RL_DIR / "search_history.json"
POLICY_FILE = RL_DIR / "best_policy.json"
DATA_DIR = ROOT / "Indian Paintings_Final-20261120T062225Z-1-001" / "Indian Paintings_Final"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

st.set_page_config(page_title="Indian Painting RL Search Demo", page_icon="🎨", layout="wide")


@st.cache_data
def load_baselines():
    if not BASELINES_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(BASELINES_FILE)


def load_history():
    if not HISTORY_FILE.exists():
        return []
    with HISTORY_FILE.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


@st.cache_data
def load_policy():
    if not POLICY_FILE.exists():
        return {}
    with POLICY_FILE.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


@st.cache_data
def find_sample_image(class_name):
    folder = DATA_DIR / class_name
    if not folder.exists():
        return None
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            return str(path)
    return None


def get_operation_range(op_name):
    ranges = {
        "ShearX": (0.0, 0.3), "ShearY": (0.0, 0.3),
        "TranslateX": (0.0, 0.3), "TranslateY": (0.0, 0.3),
        "Rotate": (0, 30), "Cutout": (0.0, 0.3),
        "Brightness": (0.1, 1.9), "Contrast": (0.1, 1.9),
        "Color": (0.1, 1.9), "Sharpness": (0.1, 1.9),
        "Posterize": (4, 8), "Solarize": (0, 256),
    }
    return ranges.get(op_name, (0, 1))


st.title("RL Augmentation Search for Indian Paintings")
st.caption("A guided demo of the dataset, real image transformations, policy evaluation, and saved results.")

baseline_df = load_baselines()
history = load_history()
policy_data = load_policy()

with st.sidebar:
    st.header("Demo sections")
    page = st.radio("Go to", ["Project at a glance", "Try augmentations", "How policy evaluation works", "Results and evidence"])
    st.divider()
    st.caption("Explore dataset examples, policy evaluation, and saved experiment results.")


if page == "Project at a glance":
    st.header("The project in one view")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Painting images", "2,800")
    c2.metric("Art styles", "14")
    c3.metric("Augmentation operations", str(len(OPERATIONS)))
    c4.metric("Baseline runs", str(len(baseline_df)) if not baseline_df.empty else "Not found")

    st.markdown("""
    **Research question:** can a reinforcement-learning controller choose image transformations
    that improve classification of Indian painting styles?

    The agent proposes an augmentation policy. A smaller classifier evaluates it, validation
    macro-F1 becomes the reward, and REINFORCE updates the controller. This repeats so the
    controller can learn which *combinations* are promising.
    """)

    st.subheader("End-to-end flow")
    st.code("""Painting dataset (14 styles)
        ↓
    LSTM policy controller
        ↓ samples a policy
    Augment training images → ProxyCNN training
        ↓
    Validation macro-F1 reward
        ↓
    REINFORCE update → next policies""", language="text")

    st.info("The saved split contains 1,960 training, 420 validation, and 420 test images. The test split should be reserved for final evaluation after policy selection.")


elif page == "Try augmentations":
    st.header("See transformations on a real painting")
    st.write("Choose a dataset class and operation. The viewer applies the selected operation to one sample image so you can see what that transformation does.")

    class_names = [
        "bhil", "cheriyal", "chittara", "gond", "kalamkari", "kalighat", "madhubani",
        "pahari", "pattachitra", "pichwai", "santhal", "tanjore", "thangka", "warli",
    ]
    left, right = st.columns([1, 1])
    with left:
        selected_class = st.selectbox("Painting style", class_names)
        operation = st.selectbox("Augmentation operation", list(OPERATIONS.keys()))
        magnitude_level = st.slider("Magnitude (0–9)", 0, 9, 4)
        st.caption("This visual example forces the operation to apply. During policy evaluation, each operation is applied only according to its learned probability.")

    sample_path = find_sample_image(selected_class)
    if sample_path is None:
        st.warning(f"No image was found under {DATA_DIR / selected_class}. Check that the dataset folder is available.")
    else:
        original = Image.open(sample_path).convert("RGB")
        transformed = apply_operation(original.copy(), operation, 1.0, magnitude_level)
        with left:
            st.image(original, caption=f"Original sample — {selected_class}", use_container_width=True)
        with right:
            st.image(transformed, caption=f"{operation} — magnitude {magnitude_level}", use_container_width=True)
        st.caption(f"Sample file: {Path(sample_path).relative_to(ROOT)}")

    st.subheader("What a policy contains")
    st.write("A policy has five sub-policies, each with two operations. For each image, the system selects one sub-policy and applies its operations according to their probabilities.")
    st.dataframe(pd.DataFrame([
        {"Part": "Sub-policies", "Meaning": "Five alternative pairs of operations"},
        {"Part": "Operation", "Meaning": "For example Rotate, Contrast, ShearX, or Cutout"},
        {"Part": "Probability", "Meaning": "Chance that an operation is applied"},
        {"Part": "Magnitude", "Meaning": "Strength of the operation, represented on a 0–9 search scale"},
    ]), hide_index=True, use_container_width=True)


elif page == "How policy evaluation works":
    st.header("How the agent judges a policy")
    st.markdown("""
    1. The controller samples a policy: five sub-policies, two operations per sub-policy.
    2. Training images are augmented using the policy.
    3. ProxyCNN is trained on those training images.
    4. The trained model predicts labels for the validation set.
    5. Macro-F1 across the 14 classes is the policy reward.
    6. REINFORCE updates the controller using the reward, then another batch of policies is sampled.
    """)

    st.subheader("Why macro-F1?")
    st.write("Macro-F1 calculates F1 separately for each class and averages the scores. This gives each painting style equal weight instead of letting the largest classes dominate.")

    st.subheader("What does 0.89306 tell us?")
    st.metric("Best GPU F1", "0.89306")
    st.warning("A high score evaluates the complete policy. It does not, by itself, prove that one operation caused the improvement. To identify a best individual technique, compare the actual winning policy and run ablations that remove or replace one operation at a time.")

    st.subheader("Saved policy payload")
    if policy_data:
        st.info("This file contains a saved policy example. Confirm it matches the winning GPU run before attributing the 0.89306 score to these specific operations.")
        raw_policy = policy_data.get("policy")
        if isinstance(raw_policy, list):
            rows = []
            for sub_idx, sub_policy in enumerate(raw_policy, start=1):
                for item in sub_policy:
                    if isinstance(item, (list, tuple)) and len(item) == 3:
                        rows.append({"Sub-policy": sub_idx, "Operation": item[0], "Probability": item[1], "Magnitude": item[2]})
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("No saved policy file was found.")


elif page == "Results and evidence":
    st.header("Saved experiment results")
    if not baseline_df.empty and "best_val_f1" in baseline_df:
        best_row = baseline_df.loc[baseline_df["best_val_f1"].astype(float).idxmax()]
        col1, col2, col3 = st.columns(3)
        col1.metric("Baseline runs in CSV", f"{len(baseline_df)}")
        col2.metric("Best recorded baseline validation F1", f"{float(best_row['best_val_f1']):.5f}")
        col3.metric("Best GPU F1", "0.89306")
        st.caption(f"Best baseline row: strategy={best_row['strategy']}, subset={best_row['subset_size']}, seed={best_row['seed']}. Scores shown in the CSV are validation scores.")

        st.subheader("Best validation F1 by baseline strategy")
        summary = baseline_df.groupby("strategy", as_index=False)["best_val_f1"].max().sort_values("best_val_f1", ascending=False)
        st.bar_chart(summary.set_index("strategy"))
        with st.expander("Inspect all baseline rows"):
            st.dataframe(baseline_df, hide_index=True, use_container_width=True)
    else:
        st.warning("Baseline CSV was not found or does not contain the expected best_val_f1 column.")

    st.subheader("100-iteration GPU progress")
    if history:
        frame = pd.DataFrame(history)
        score_col = "best_f1"
        iter_col = "iteration"
        if score_col in frame and iter_col in frame:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=frame[iter_col],
                y=frame[score_col],
                mode="lines+markers",
                line={"shape": "hv", "width": 2},
                marker={"size": 4},
                name="Best F1 so far",
                hovertemplate="Iteration %{x}<br>Best F1 %{y:.5f}<extra></extra>",
            ))
            fig.update_layout(
                xaxis_title="Iteration",
                yaxis_title="Best F1 so far",
                height=430,
                margin={"l": 20, "r": 20, "t": 20, "b": 20},
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Each point shows the best score reached up to that iteration.")
            st.dataframe(frame[[iter_col, score_col]], hide_index=True, use_container_width=True)
    else:
        st.info("No RL search history was found.")

    st.markdown("**Files to inspect:** `results/baselines.csv`, `results/rl_search_realistic/search_history.json`, and `results/rl_search_realistic/checkpoint_iter1.json` through `checkpoint_iter100.json`.")

st.divider()
st.caption("This guided app shows real image transformations and reads saved artifacts. It does not launch training or present simulated iterations as measured experiment results.")
