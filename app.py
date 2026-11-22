"""
Interactive Web Dashboard for RL-Driven Augmentation Search
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import torch
import json
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.augmentations import Policy, OPERATIONS, apply_operation
from src.child_model import get_model
from src.rl_controller import LSTMController
from src.search_space import get_search_space

# Page configuration
st.set_page_config(
    page_title="RL Augmentation Search",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("🎨 RL-Driven Augmentation Policy Search")
st.markdown("### Interactive Dashboard for Indian Paintings Classification")

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Overview", "Augmentation Demo", "Baseline Results", "RL Controller", "Model Architecture", "Run Search"]
)

#==============================================================================
# PAGE 1: OVERVIEW
#==============================================================================
if page == "Overview":
    st.header("📊 Project Overview")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Images", "2,800")
        st.metric("Number of Classes", "14")
        st.metric("Image Size", "224x224")
    
    with col2:
        st.metric("Augmentation Operations", "17")
        st.metric("Baseline Experiments", "72/72 ✓")
        st.metric("Best Baseline F1", "0.5756")
    
    with col3:
        st.metric("ProxyCNN Params", "393K")
        st.metric("ResNet-18 Params", "11.2M")
        st.metric("RL Controller Params", "274K")
    
    st.markdown("---")
    
    # Project stages
    st.subheader("📋 Project Stages")
    
    stages = [
        ("Stage 0", "Dataset Audit", "✓ Complete", True),
        ("Stage 1", "Data Splitting", "✓ Complete", True),
        ("Stage 2", "Augmentation Engine", "✓ Complete", True),
        ("Stage 3", "Models & Training", "✓ Complete", True),
        ("Stage 4", "Baseline Experiments", "✓ Complete (72/72)", True),
        ("Stage 5", "RL Controller", "✓ Complete", True),
        ("Stage 6", "RL Policy Search", "⏳ Ready to Run", False),
        ("Stage 7", "Random Search Baseline", "⏳ Ready to Run", False),
        ("Stage 8", "Final Training", "⏳ Ready to Run", False),
        ("Stage 9", "Data Efficiency", "⏳ Ready to Run", False),
        ("Stage 10", "Ablation Studies", "⏳ Ready to Run", False),
        ("Stage 11", "Analysis", "⏳ Ready to Run", False),
        ("Stage 12", "Final Report", "⏳ Ready to Run", False),
    ]
    
    for stage, desc, status, done in stages:
        col1, col2, col3 = st.columns([1, 3, 2])
        with col1:
            st.markdown(f"**{stage}**")
        with col2:
            st.markdown(desc)
        with col3:
            if done:
                st.success(status)
            else:
                st.info(status)
    
    st.markdown("---")
    
    # System info
    st.subheader("💻 System Information")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Framework Components:**
        - Augmentation Engine (17 operations)
        - ProxyCNN (fast proxy model)
        - ResNet-18 (final model)
        - LSTM Controller (policy generation)
        - REINFORCE (policy optimization)
        """)
    
    with col2:
        st.markdown("""
        **Search Spaces:**
        - Full: 17 operations
        - Art-Safe: 13 operations (excludes Invert, Solarize, Posterize, Color)
        
        **Target:**
        - Beat F1 = 0.5756 (no augmentation baseline)
        """)

#==============================================================================
# PAGE 2: AUGMENTATION DEMO
#==============================================================================
elif page == "Augmentation Demo":
    st.header("🎨 Augmentation Operations Demo")
    
    st.markdown("""
    Interact with the 17 augmentation operations used in the search.
    Upload an image or use a sample to see how each operation transforms it.
    """)
    
    # Image upload or sample
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Image Source")
        source = st.radio("Choose image source:", ["Upload Image", "Sample Color"])
        
        if source == "Upload Image":
            uploaded_file = st.file_uploader("Upload an image", type=['png', 'jpg', 'jpeg'])
            if uploaded_file:
                img = Image.open(uploaded_file).convert('RGB')
                img = img.resize((224, 224))
            else:
                # Default sample
                img = Image.new('RGB', (224, 224), color=(100, 150, 200))
                st.info("Using default sample. Upload an image above.")
        else:
            color = st.color_picker("Pick a color", "#6496C8")
            # Convert hex to RGB
            rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
            img = Image.new('RGB', (224, 224), color=rgb)
        
        st.image(img, caption="Original Image", use_container_width=True)
    
    with col2:
        st.subheader("Apply Augmentation")
        
        # Operation selector
        operation = st.selectbox("Select Operation:", OPERATIONS)
        
        # Magnitude slider
        magnitude = st.slider("Magnitude:", min_value=0, max_value=9, value=5)
        
        # Apply button
        if st.button("Apply Operation", type="primary"):
            try:
                # apply_operation expects: img, op_name, probability, magnitude_level
                augmented = apply_operation(img, operation, probability=1.0, magnitude_level=magnitude)
                st.image(augmented, caption=f"{operation} (mag={magnitude})", use_container_width=True)
            except Exception as e:
                st.error(f"Error applying operation: {e}")
                import traceback
                st.code(traceback.format_exc())
    
    st.markdown("---")
    
    # Show all operations
    st.subheader("📋 All Operations at Once")
    
    if st.button("Generate Grid of All Operations"):
        # Create a sample image
        sample_img = Image.new('RGB', (224, 224), color=(100, 150, 200))
        
        # Apply each operation
        cols = st.columns(6)
        for idx, op in enumerate(OPERATIONS):
            with cols[idx % 6]:
                try:
                    aug_img = apply_operation(sample_img.copy(), op, probability=1.0, magnitude_level=5)
                    st.image(aug_img, caption=op, use_container_width=True)
                except Exception as e:
                    st.image(sample_img, caption=f"{op} (error)", use_container_width=True)
                    st.caption(str(e))
    
    # Policy demo
    st.markdown("---")
    st.subheader("🎯 Policy Demo")
    
    st.markdown("""
    A **policy** consists of 5 sub-policies. Each sub-policy has 2 operations with probabilities and magnitudes.
    """)
    
    # Create sample policy
    sample_policy = Policy([
        [('Rotate', 0.8, 5), ('Brightness', 0.6, 3)],
        [('TranslateX', 0.7, 4), ('Contrast', 0.5, 2)],
        [('ShearY', 0.9, 7), ('Sharpness', 0.4, 1)],
        [('Cutout', 0.6, 3), ('Equalize', 0.7, 4)],
        [('AutoContrast', 0.5, 2), ('HorizontalFlip', 0.8, 6)]
    ])
    
    with st.expander("View Sample Policy", expanded=False):
        st.code(str(sample_policy))

#==============================================================================
# PAGE 3: BASELINE RESULTS
#==============================================================================
elif page == "Baseline Results":
    st.header("📊 Baseline Experiment Results")
    
    # Load baseline results
    results_path = Path("results/baselines.csv")
    
    if not results_path.exists():
        st.error("Baseline results not found. Run Stage 4 first.")
    else:
        df = pd.read_csv(results_path)
        
        st.success(f"Loaded {len(df)} experiment results!")
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        best_f1 = df['final_val_f1'].max()
        best_acc = df['final_val_acc'].max()
        avg_time = df['train_time'].mean() if 'train_time' in df.columns else 0
        
        with col1:
            st.metric("Best F1 Score", f"{best_f1:.4f}")
        with col2:
            st.metric("Best Accuracy", f"{best_acc:.2f}%")
        with col3:
            st.metric("Avg Experiment Time", f"{avg_time:.0f}s")
        with col4:
            st.metric("Total Experiments", len(df))
        
        st.markdown("---")
        
        # Results by strategy
        st.subheader("Results by Strategy")
        
        strategy_stats = df.groupby('strategy').agg({
            'final_val_f1': ['mean', 'std', 'min', 'max'],
            'final_val_acc': 'mean'
        }).round(4)
        
        # Plot: F1 by strategy
        fig = px.box(df, x='strategy', y='final_val_f1', 
                     title='F1 Score Distribution by Strategy',
                     labels={'final_val_f1': 'Validation F1', 'strategy': 'Strategy'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Show table
        st.dataframe(strategy_stats, use_container_width=True)
        
        st.markdown("---")
        
        # Data scaling curve
        st.subheader("Data Scaling Analysis")
        
        none_df = df[df['strategy'] == 'none'].groupby('subset_size')['final_val_f1'].mean().reset_index()
        none_df = none_df.sort_values('subset_size')
        
        # Define order
        order = ['10pc', '20pc', '50pc', 'full']
        none_df['subset_size'] = pd.Categorical(none_df['subset_size'], categories=order, ordered=True)
        none_df = none_df.sort_values('subset_size')
        
        fig = px.line(none_df, x='subset_size', y='final_val_f1',
                      title='Data Scaling Curve (No Augmentation)',
                      labels={'subset_size': 'Data Size', 'final_val_f1': 'Validation F1'},
                      markers=True)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Top results
        st.subheader("🏆 Top 10 Results")
        
        top10_cols = ['strategy', 'subset_size', 'seed', 'final_val_f1', 'final_val_acc']
        if 'train_time' in df.columns:
            top10_cols.append('train_time')
        
        top10 = df.nlargest(10, 'final_val_f1')[top10_cols]
        st.dataframe(top10.reset_index(drop=True), use_container_width=True)
        
        st.markdown("---")
        
        # Interactive filter
        st.subheader("🔍 Explore Results")
        
        col1, col2 = st.columns(2)
        with col1:
            selected_strategy = st.multiselect("Filter by Strategy:", df['strategy'].unique(), default=df['strategy'].unique())
        with col2:
            selected_size = st.multiselect("Filter by Data Size:", df['subset_size'].unique(), default=df['subset_size'].unique())
        
        filtered_df = df[(df['strategy'].isin(selected_strategy)) & (df['subset_size'].isin(selected_size))]
        
        st.write(f"Showing {len(filtered_df)} results")
        st.dataframe(filtered_df, use_container_width=True)

#==============================================================================
# PAGE 4: RL CONTROLLER
#==============================================================================
elif page == "RL Controller":
    st.header("🧠 RL Controller Demo")
    
    st.markdown("""
    The RL controller is an LSTM that learns to generate augmentation policies.
    It uses REINFORCE to optimize policy selection based on validation F1 scores.
    """)
    
    # Controller info
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Controller Architecture")
        st.markdown("""
        - **Type:** LSTM
        - **Parameters:** 274,086
        - **Hidden Size:** 128
        - **Num Layers:** 2
        - **Output:** Augmentation policies
        """)
    
    with col2:
        st.subheader("Policy Structure")
        st.markdown("""
        - **Sub-policies:** 5 per policy
        - **Operations per sub-policy:** 2
        - **Each operation has:**
          - Operation type (1 of 17)
          - Probability (0.0 - 1.0)
          - Magnitude (0 - 9)
        """)
    
    st.markdown("---")
    
    # Generate policies
    st.subheader("🎲 Generate Sample Policies")
    
    search_space = st.radio("Search Space:", ["full", "art_safe"])
    num_policies = st.slider("Number of policies:", 1, 10, 3)
    
    if st.button("Generate Policies", type="primary"):
        with st.spinner("Generating policies..."):
            # Create controller
            ops = get_search_space(search_space)
            controller = LSTMController(
                num_operations=len(ops),
                num_sub_policies=5,
                ops_per_sub_policy=2
            )
            
            # Generate policies
            controller.eval()
            with torch.no_grad():
                operations, probabilities, magnitudes, _ = controller(batch_size=num_policies)
            
            # Decode policies
            decoded_policies = controller.decode_policy(operations, probabilities, magnitudes, ops)
            
            st.success(f"Generated {len(decoded_policies)} policies!")
            
            # Display each policy
            for i, policy_ops in enumerate(decoded_policies, 1):
                with st.expander(f"Policy {i}", expanded=(i == 1)):
                    for j, subpolicy in enumerate(policy_ops, 1):
                        st.markdown(f"**Sub-policy {j}:**")
                        for op_name, prob, mag in subpolicy:
                            st.text(f"  {op_name}(prob={prob:.2f}, mag={mag})")
    
    st.markdown("---")
    
    # Training visualization
    st.subheader("📈 Training Process")
    
    st.markdown("""
    **REINFORCE Algorithm:**
    1. Controller generates N policies
    2. Each policy is evaluated (train child model, measure F1)
    3. Rewards are computed based on F1 scores
    4. Controller is updated to favor high-reward policies
    5. Repeat for many iterations
    
    **Key Hyperparameters:**
    - Batch size: 10 policies per iteration
    - Learning rate: 0.00035
    - Baseline EMA decay: 0.95
    - Entropy weight: 0.0001
    """)

#==============================================================================
# PAGE 5: MODEL ARCHITECTURE
#==============================================================================
elif page == "Model Architecture":
    st.header("🏗️ Model Architectures")
    
    # Model selection
    model_type = st.radio("Select Model:", ["ProxyCNN (Proxy)", "ResNet-18 (Final)"])
    
    if model_type == "ProxyCNN (Proxy)":
        st.subheader("ProxyCNN - Fast Proxy Model")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Purpose:** Fast policy evaluation during RL search
            
            **Architecture:**
            - Conv2d(3, 64, 3x3) + ReLU + MaxPool
            - Conv2d(64, 128, 3x3) + ReLU + MaxPool
            - Conv2d(128, 256, 3x3) + ReLU + MaxPool
            - Conv2d(256, 512, 3x3) + ReLU + AdaptiveAvgPool
            - FC(512 → 14 classes)
            """)
        
        with col2:
            st.metric("Total Parameters", "392,974")
            st.metric("Input Size", "96×96 RGB")
            st.metric("Training Time", "~17s/epoch")
            st.metric("Purpose", "RL Search")
        
        # Test forward pass
        if st.button("Test Forward Pass"):
            with st.spinner("Running forward pass..."):
                model = get_model('proxy', num_classes=14)
                x = torch.randn(4, 3, 96, 96)
                output = model(x)
                
                st.success("Forward pass successful!")
                st.text(f"Input shape: {tuple(x.shape)}")
                st.text(f"Output shape: {tuple(output.shape)}")
                st.text(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    else:
        st.subheader("ResNet-18 - Final Model")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Purpose:** Final training with best discovered policies
            
            **Architecture:**
            - Standard ResNet-18 from torchvision
            - Pretrained on ImageNet
            - Final FC layer adapted for 14 classes
            - 4 residual blocks (2 conv layers each)
            """)
        
        with col2:
            st.metric("Total Parameters", "11,183,694")
            st.metric("Input Size", "224×224 RGB")
            st.metric("Training Time", "~120s/epoch")
            st.metric("Purpose", "Final Training")
        
        # Test forward pass
        if st.button("Test Forward Pass"):
            with st.spinner("Running forward pass..."):
                model = get_model('final', num_classes=14, pretrained=False)
                x = torch.randn(2, 3, 224, 224)
                output = model(x)
                
                st.success("Forward pass successful!")
                st.text(f"Input shape: {tuple(x.shape)}")
                st.text(f"Output shape: {tuple(output.shape)}")
                st.text(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

#==============================================================================
# PAGE 6: RUN SEARCH
#==============================================================================
elif page == "Run Search":
    st.header("🚀 Run RL Policy Search")
    
    st.markdown("""
    Configure and launch the RL search to discover optimal augmentation policies.
    """)
    
    st.warning("⚠️ Running search from the dashboard is not yet implemented. Use the command line:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Quick Test (5 min)")
        st.code("python run_stage6.py --subset 10pc --iterations 5", language="bash")
        st.markdown("Tests the search with 5 iterations")
    
    with col2:
        st.subheader("Full Search (~2 hours)")
        st.code("python run_stage6.py --subset 10pc --iterations 100", language="bash")
        st.markdown("Complete search with 100 iterations")
    
    st.markdown("---")
    
    # Search configuration
    st.subheader("⚙️ Configuration")
    
    subset = st.selectbox("Data Subset:", ["10pc", "20pc", "50pc", "full"])
    iterations = st.slider("Iterations:", 5, 200, 100)
    batch_size = st.slider("Batch Size (policies per iteration):", 5, 20, 10)
    search_space = st.radio("Search Space:", ["full", "art_safe"])
    
    st.info(f"Estimated time: {iterations * 10 / 60:.0f} minutes")
    
    # Command preview
    st.subheader("Command Preview")
    cmd = f"python run_stage6.py --subset {subset} --iterations {iterations} --search_space {search_space}"
    st.code(cmd, language="bash")
    
    st.markdown("---")
    
    # Other stages
    st.subheader("📋 Other Stages")
    
    stages = {
        "Stage 7: Random Search": "python run_stage7.py --num_policies 100",
        "Stage 8: Final Training": "python run_stage8.py --policy_source rl_search --subset full",
        "Stage 9: Data Efficiency": "python run_stage9.py",
        "Stage 10: Ablation Studies": "python run_stage10.py",
        "Stage 11: Analysis": "python run_stage11.py",
        "Stage 12: Final Report": "python run_stage12.py"
    }
    
    for stage, cmd in stages.items():
        with st.expander(stage):
            st.code(cmd, language="bash")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>RL-Driven Augmentation Policy Search for Indian Paintings Classification</p>
    <p>Built with PyTorch, Streamlit, and ❤️</p>
</div>
""", unsafe_allow_html=True)
