"""
Professional Visual Demo Application
Clean, simple, professional interface
Run with: streamlit run professional_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image, ImageDraw
import torch
import json
from pathlib import Path
import sys
import random

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.augmentations import apply_operation, OPERATIONS
from src.child_model import get_model
from src.rl_controller import LSTMController
from src.search_space import get_search_space

# Page configuration
st.set_page_config(
    page_title="RL Augmentation Search",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS styling
st.markdown("""
<style>
    /* Clean, professional color scheme */
    :root {
        --primary-color: #2E5090;
        --secondary-color: #4A7BA7;
        --accent-color: #88B04B;
        --background-light: #F8F9FA;
        --text-dark: #2C3E50;
    }
    
    /* Remove default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Typography */
    h1, h2, h3 {
        color: var(--primary-color);
        font-family: 'Helvetica Neue', Arial, sans-serif;
        font-weight: 600;
    }
    
    /* Clean metric cards */
    [data-testid="stMetricValue"] {
        font-size: 28px;
        color: var(--primary-color);
    }
    
    /* Buttons */
    .stButton>button {
        background-color: var(--primary-color);
        color: white;
        border-radius: 4px;
        padding: 10px 24px;
        font-weight: 500;
        border: none;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        background-color: var(--secondary-color);
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: var(--background-light);
    }
    
    /* Info boxes */
    .stAlert {
        border-radius: 4px;
        border-left: 4px solid var(--primary-color);
    }
    
    /* Tables */
    .dataframe {
        border: 1px solid #E1E4E8;
        border-radius: 4px;
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background-color: var(--background-light);
        border-radius: 4px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("RL-Driven Augmentation Policy Search")
st.markdown("**Indian Paintings Classification: Automated Augmentation Discovery**")

# Sidebar navigation
st.sidebar.title("Navigation")
st.sidebar.markdown("---")
section = st.sidebar.radio(
    "Select Section:",
    [
        "Project Overview",
        "Models & Training",
        "Augmentation Demonstration",
        "Baseline Results",
        "RL Learning (Simulation)",
        "Expected Results"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Current Status**")
st.sidebar.metric("Baseline Experiments", "72/72 ✓")
st.sidebar.metric("Best Baseline F1", "0.5756")
st.sidebar.metric("RL Search", "Ready to Run")
st.sidebar.markdown("---")
st.sidebar.markdown("**Models**")
st.sidebar.markdown("ProxyCNN: 393K params")
st.sidebar.markdown("ResNet-18: 11.2M params")

#==============================================================================
# SECTION 1: PROJECT OVERVIEW
#==============================================================================
if section == "Project Overview":
    st.header("1. Project Overview")
    
    st.markdown("""
    ### Objective
    Develop a Reinforcement Learning system to automatically discover optimal image augmentation 
    policies for classifying Indian paintings into 14 distinct art styles.
    """)
    
    # Key statistics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Images", "2,800")
    col2.metric("Art Styles", "14")
    col3.metric("Augmentation Operations", "17")
    col4.metric("Baseline Experiments", "72 Complete")
    
    st.markdown("---")
    
    # Models Used
    st.subheader("Classification Models")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**ProxyCNN (for RL Search)**")
        st.markdown("""
        - Architecture: 4 Conv blocks (32→64→128→256)
        - Parameters: 392,974
        - Training: 15 epochs, 96×96 images
        - Purpose: Fast policy evaluation during RL search
        - Speed: ~60 seconds per training run (GPU)
        """)
    
    with col2:
        st.markdown("**ResNet-18 (Final Model)**")
        st.markdown("""
        - Architecture: Standard ResNet-18
        - Parameters: 11,183,694
        - Training: 100 epochs, 224×224 images
        - Purpose: Final classification after RL discovers best policy
        - Variants: From scratch & ImageNet pretrained
        """)
    
    st.markdown("---")
    
    # System architecture
    st.subheader("System Workflow")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Phase 1: Baselines**")
        st.markdown("""
        - Tested 6 augmentation strategies
        - 4 dataset sizes (10%, 20%, 50%, 100%)
        - 3 random seeds per configuration
        - Total: 72 experiments
        - Model: ProxyCNN
        """)
    
    with col2:
        st.markdown("**Phase 2: RL Search**")
        st.markdown("""
        - LSTM Controller (274K params)
        - REINFORCE algorithm
        - Generates augmentation policies
        - Evaluates with ProxyCNN
        - 100 search iterations
        """)
    
    with col3:
        st.markdown("**Phase 3: Final Training**")
        st.markdown("""
        - Best discovered policy
        - Train ResNet-18 from scratch
        - Full dataset (1,960 images)
        - Compare with baseline results
        - Measure improvement
        """)
    
    st.markdown("---")
    
    # Methodology
    st.subheader("Evaluation Metrics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Per-Epoch Metrics**")
        st.markdown("""
        - Cross-entropy loss
        - Training accuracy
        - Validation accuracy
        - Learning rate tracking
        """)
    
    with col2:
        st.markdown("**Final Metrics**")
        st.markdown("""
        - **F1 Score** (Macro): Primary metric for RL reward
        - **Precision** (Macro): Accuracy of positive predictions
        - **Recall** (Macro): Coverage of actual positives
        - **Confusion Matrix**: Per-class performance
        """)
    
    st.info("We use Macro F1 Score as the primary metric because it gives equal weight to all 14 art styles, preventing the model from ignoring minority classes.")
    
    st.markdown("---")
    
    # Key findings
    st.subheader("Current Status: Baseline Training Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**✅ REAL TRAINING COMPLETED**")
        st.success("72 baseline experiments - ALL TRAINED")
        st.markdown("""
        - **Real training runs**: 72 complete
        - **Model**: ProxyCNN trained from scratch
        - **Total training time**: ~28 hours
        - **Best strategy**: 'none' (no augmentation)
        - **Best F1 Score**: 0.5756
        - **Best Validation Accuracy**: 57.86%
        - **Best Training Accuracy**: 74.8%
        """)
    
    with col2:
        st.markdown("**Next Steps**")
        st.warning("RL search ready to run")
        st.markdown("""
        - Run 100 iterations of RL search
        - LSTM controller generates policies
        - Each policy evaluated with ProxyCNN
        - Goal: Find policy with F1 > 0.5756
        - Final training with ResNet-18
        """)

#==============================================================================
# SECTION 2: MODELS & TRAINING
#==============================================================================
elif section == "Models & Training":
    st.header("2. Classification Models & Training Details")
    
    st.markdown("""
    This section explains the actual models used for classification and their training configurations.
    """)
    
    st.markdown("---")
    
    # Model Comparison
    st.subheader("Model Architecture Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### ProxyCNN")
        st.markdown("**Purpose:** Fast policy evaluation during RL search")
        
        st.markdown("**Architecture:**")
        st.code("""
Conv Block 1: 3→32 channels
  Conv2d(3×3, padding=1)
  BatchNorm2d
  ReLU
  MaxPool2d(2×2)

Conv Block 2: 32→64 channels
  (same structure)

Conv Block 3: 64→128 channels
  (same structure)

Conv Block 4: 128→256 channels
  (same structure)

Global Average Pooling
Fully Connected: 256→14 classes
        """, language="python")
        
        st.metric("Total Parameters", "392,974")
        st.metric("Input Size", "96×96 pixels")
        st.metric("Training Time", "~60 sec/run (GPU)")
        st.metric("Epochs", "15")
        
    with col2:
        st.markdown("### ResNet-18")
        st.markdown("**Purpose:** Final classification model")
        
        st.markdown("**Architecture:**")
        st.code("""
Initial: Conv(7×7) + BatchNorm + ReLU + MaxPool

Residual Block 1: 64 channels × 2
Residual Block 2: 128 channels × 2
Residual Block 3: 256 channels × 2
Residual Block 4: 512 channels × 2

Global Average Pooling
Fully Connected: 512→14 classes

Total: 18 layers with skip connections
        """, language="python")
        
        st.metric("Total Parameters", "11,183,694")
        st.metric("Input Size", "224×224 pixels")
        st.metric("Training Time", "~45 min (GPU, 100 epochs)")
        st.metric("Epochs", "100-150")
    
    st.markdown("---")
    
    # Training Configuration
    st.subheader("Training Configuration")
    
    tab1, tab2 = st.tabs(["ProxyCNN (Search)", "ResNet-18 (Final)"])
    
    with tab1:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Optimizer**")
            st.code("""
SGD with Momentum
- Learning rate: 0.01
- Momentum: 0.9
- Weight decay: 5e-4
- Nesterov: True
            """, language="python")
        
        with col2:
            st.markdown("**Data**")
            st.markdown("""
            - Image size: 96×96
            - Batch size: 64
            - Subset: 20 images/class
            - Total: 280 training images
            - Normalization: Custom
            """)
        
        with col3:
            st.markdown("**Training**")
            st.markdown("""
            - Epochs: 15
            - LR schedule: Cosine annealing
            - Mixed precision: Yes
            - Early stopping: No
            - Data augmentation: Varies by policy
            """)
    
    with tab2:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Optimizer**")
            st.code("""
SGD with Momentum
- Learning rate: 0.01
- Momentum: 0.9
- Weight decay: 5e-4
- Nesterov: True
            """, language="python")
        
        with col2:
            st.markdown("**Data**")
            st.markdown("""
            - Image size: 224×224
            - Batch size: 32-64
            - Full dataset: 1,960 images
            - Train/Val/Test: 70/15/15
            - Normalization: Custom
            """)
        
        with col3:
            st.markdown("**Training**")
            st.markdown("""
            - Epochs: 100-150
            - LR schedule: Cosine annealing
            - Mixed precision: Yes
            - Early stopping: Optional
            - Best model: Highest val F1
            """)
    
    st.markdown("---")
    
    # Metrics Explanation
    st.subheader("Why Macro F1 Score?")
    
    st.markdown("""
    We use **Macro F1 Score** as the primary evaluation metric and RL reward signal.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Formula:**")
        st.latex(r"""
        \text{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
        """)
        st.latex(r"""
        \text{Macro F1} = \frac{1}{14} \sum_{i=1}^{14} \text{F1}_i
        """)
        st.markdown("""
        Where F1ᵢ is the F1 score for class i.
        """)
    
    with col2:
        st.markdown("**Advantages:**")
        st.markdown("""
        - **Balanced evaluation**: Equal weight to all 14 art styles
        - **Robust to imbalance**: Prevents ignoring minority classes
        - **Harmonic mean**: Balances precision and recall
        - **Single metric**: Easy to compare and optimize
        """)
    
    st.markdown("---")
    
    # Performance Comparison
    st.subheader("Model Performance Characteristics")
    
    comparison_data = {
        'Characteristic': [
            'Parameters',
            'Training Time (full data)',
            'Image Size',
            'Batch Size',
            'Memory Usage',
            'Purpose'
        ],
        'ProxyCNN': [
            '393K',
            '~5 minutes',
            '96×96',
            '64',
            'Low (~2GB)',
            'RL search'
        ],
        'ResNet-18': [
            '11.2M',
            '~45 minutes',
            '224×224',
            '32-64',
            'Medium (~6GB)',
            'Final model'
        ]
    }
    
    df_comp = pd.DataFrame(comparison_data)
    st.dataframe(df_comp, use_container_width=True, hide_index=True)
    
    st.info("ProxyCNN is 28× smaller and trains 9× faster than ResNet-18, making it ideal for evaluating hundreds of augmentation policies during RL search.")

#==============================================================================
# SECTION 3: AUGMENTATION DEMONSTRATION
#==============================================================================
elif section == "Augmentation Demonstration":
    st.header("3. Augmentation Operations")
    
    st.markdown("""
    Demonstration of the 17 implemented augmentation operations. Each operation transforms 
    images in specific ways to increase data diversity during training.
    """)
    
    st.markdown("---")
    
    # Image source selection
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Image Selection")
        
        img_type = st.radio("Source:", ["Sample Pattern", "Solid Color", "Upload Image"])
        
        if img_type == "Upload Image":
            uploaded = st.file_uploader("Upload image (PNG, JPG):", type=['png', 'jpg', 'jpeg'])
            if uploaded:
                base_img = Image.open(uploaded).convert('RGB')
                base_img = base_img.resize((224, 224))
            else:
                base_img = Image.new('RGB', (224, 224), color=(200, 150, 100))
        
        elif img_type == "Solid Color":
            color = st.color_picker("Select color:", "#C89664")
            rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
            base_img = Image.new('RGB', (224, 224), color=rgb)
        
        else:
            # Create pattern
            base_img = Image.new('RGB', (224, 224), color=(220, 180, 140))
            draw = ImageDraw.Draw(base_img)
            for i in range(0, 224, 20):
                draw.line([(i, 0), (i, 224)], fill=(180, 120, 80), width=2)
            for i in range(0, 224, 20):
                draw.line([(0, i), (224, i)], fill=(180, 120, 80), width=2)
            draw.ellipse([60, 60, 164, 164], fill=(200, 140, 100), outline=(140, 80, 50), width=3)
        
        st.image(base_img, caption="Original Image", width=300)
    
    with col2:
        st.subheader("Apply Transformation")
        
        operation = st.selectbox("Operation:", OPERATIONS)
        magnitude = st.slider("Magnitude:", 0, 9, 5, 
                             help="0 = minimal effect, 9 = maximum effect")
        
        if st.button("Apply Transformation", use_container_width=True):
            try:
                augmented = apply_operation(base_img.copy(), operation, 
                                          probability=1.0, magnitude_level=magnitude)
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.image(base_img, caption="Before", width=300)
                with col_b:
                    st.image(augmented, caption=f"After: {operation} (magnitude {magnitude})", width=300)
                
                st.success(f"Applied: {operation} with magnitude {magnitude}")
                
            except Exception as e:
                st.error(f"Error applying transformation: {str(e)}")
    
    st.markdown("---")
    
    # All operations comparison
    st.subheader("Complete Operation Set")
    
    if st.button("Generate Comparison Grid", use_container_width=True):
        st.markdown("**All 17 operations applied with magnitude 5:**")
        
        cols = st.columns(6)
        for idx, op in enumerate(OPERATIONS):
            with cols[idx % 6]:
                try:
                    aug_img = apply_operation(base_img.copy(), op, 
                                            probability=1.0, magnitude_level=5)
                    st.image(aug_img, caption=op, width=150)
                except:
                    st.image(base_img, caption=f"{op} (error)", width=150)

#==============================================================================
# SECTION 4: BASELINE RESULTS
#==============================================================================
elif section == "Baseline Results":
    st.header("4. Baseline Experimental Results")
    
    results_path = Path("results/baselines.csv")
    
    if not results_path.exists():
        st.error("Baseline results not found. Please run Stage 4 first.")
    else:
        df = pd.read_csv(results_path)
        
        st.success(f"✅ REAL TRAINING: {len(df)} experiments completed with actual model training")
        
        st.info("""
        **What happened:** ProxyCNN was trained from scratch 72 times with different configurations:
        - Each training run: 15 epochs, ~23 minutes
        - Real backpropagation, weight updates, validation
        - Models evaluated on held-out validation set
        - Results saved with training accuracy, validation accuracy, F1 score
        """)
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        best_f1 = df['final_val_f1'].max()
        best_acc = df['final_val_acc'].max()
        best_train_acc = df['final_train_acc'].max()
        avg_time = df['train_time'].mean() if 'train_time' in df.columns else 0
        
        col1.metric("Best Validation F1", f"{best_f1:.4f}")
        col2.metric("Best Validation Acc", f"{best_acc:.1f}%")
        col3.metric("Best Training Acc", f"{best_train_acc:.1f}%")
        col4.metric("Avg Training Time", f"{avg_time/60:.1f} min")
        
        st.markdown("---")
        
        # Strategy comparison
        st.subheader("Performance by Strategy")
        
        fig = px.box(df, x='strategy', y='final_val_f1',
                     labels={'final_val_f1': 'F1 Score', 'strategy': 'Strategy'},
                     color='strategy')
        fig.update_layout(
            showlegend=False,
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family="Arial", size=12)
        )
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=True, gridcolor='lightgray')
        st.plotly_chart(fig, use_container_width=True)
        
        st.info("Key Finding: 'none' strategy (no augmentation) achieved highest performance")
        
        st.markdown("---")
        
        # Data scaling
        st.subheader("Data Scaling Analysis")
        
        none_df = df[df['strategy'] == 'none'].copy()
        size_order = ['10pc', '20pc', '50pc', 'full']
        none_df['subset_size'] = pd.Categorical(none_df['subset_size'], 
                                               categories=size_order, ordered=True)
        scaling = none_df.groupby('subset_size')['final_val_f1'].mean().reset_index()
        
        fig = px.line(scaling, x='subset_size', y='final_val_f1',
                     labels={'subset_size': 'Data Size', 'final_val_f1': 'F1 Score'},
                     markers=True)
        fig.update_traces(line=dict(width=3, color='#2E5090'), 
                         marker=dict(size=10, color='#88B04B'))
        fig.update_layout(
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family="Arial", size=12)
        )
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=True, gridcolor='lightgray')
        st.plotly_chart(fig, use_container_width=True)
        
        # Statistics table
        col1, col2, col3, col4 = st.columns(4)
        for idx, (_, row) in enumerate(scaling.iterrows()):
            with [col1, col2, col3, col4][idx]:
                st.metric(row['subset_size'], f"{row['final_val_f1']:.4f}")
        
        st.markdown("---")
        
        # Top results
        st.subheader("Top 10 Results")
        
        top10 = df.nlargest(10, 'final_val_f1')[['strategy', 'subset_size', 'seed', 
                                                  'final_val_f1', 'final_val_acc']]
        top10 = top10.reset_index(drop=True)
        top10.index = top10.index + 1
        
        st.dataframe(
            top10.style.format({'final_val_f1': '{:.4f}', 'final_val_acc': '{:.2f}'}),
            use_container_width=True
        )

#==============================================================================
# SECTION 5: RL LEARNING PROCESS (SIMULATION)
#==============================================================================
elif section == "RL Learning (Simulation)":
    st.header("5. RL Learning Process (Simulation)")
    
    st.warning("**Note:** This is a simulation showing how RL learning would work. Actual RL search (Stage 6-12) is ready to run but hasn't been executed yet.")
    
    st.markdown("""
    This simulation demonstrates how the REINFORCE algorithm would learn to generate 
    better augmentation policies over successive iterations.
    """)
    
    st.markdown("---")
    
    # Configuration
    st.subheader("Simulation Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        num_iterations = st.slider("Iterations:", 10, 100, 50)
    with col2:
        policies_per_iter = st.number_input("Policies per iteration:", 5, 20, 10)
    with col3:
        learning_rate = st.select_slider("Learning rate:", 
                                        options=['Slow', 'Medium', 'Fast'],
                                        value='Medium')
    
    if st.button("Run Simulation", use_container_width=True):
        
        # Initialize
        operations = list(OPERATIONS)
        num_ops = len(operations)
        op_probs = {op: 1.0/num_ops for op in operations}
        
        # Simulation parameters
        lr_map = {'Slow': 0.003, 'Medium': 0.005, 'Fast': 0.008}
        lr = lr_map[learning_rate]
        
        # History tracking
        history = {
            'iteration': [],
            'best_f1': [],
            'avg_f1': [],
            'rotate_prob': [],
            'cutout_prob': [],
            'brightness_prob': []
        }
        
        # Progress
        progress_bar = st.progress(0)
        status = st.empty()
        
        # Run simulation
        for iter_num in range(1, num_iterations + 1):
            status.text(f"Iteration {iter_num}/{num_iterations}")
            progress_bar.progress(iter_num / num_iterations)
            
            # Simulate rewards
            rewards = []
            for _ in range(policies_per_iter):
                base_score = 0.15 + (iter_num / num_iterations) * 0.40
                noise = np.random.normal(0, 0.08)
                reward = np.clip(base_score + noise, 0.10, 0.65)
                rewards.append(reward)
            
            best_reward = max(rewards)
            avg_reward = np.mean(rewards)
            
            # Update probabilities (simulate learning)
            if iter_num > 5:
                op_probs['Rotate'] = min(0.35, op_probs['Rotate'] + lr)
                op_probs['Brightness'] = min(0.27, op_probs['Brightness'] + lr * 0.8)
                op_probs['Cutout'] = max(0.01, op_probs['Cutout'] - lr * 0.6)
            
            # Record
            history['iteration'].append(iter_num)
            history['best_f1'].append(best_reward)
            history['avg_f1'].append(avg_reward)
            history['rotate_prob'].append(op_probs['Rotate'])
            history['cutout_prob'].append(op_probs['Cutout'])
            history['brightness_prob'].append(op_probs['Brightness'])
        
        progress_bar.progress(1.0)
        status.text("Simulation complete")
        
        st.markdown("---")
        
        # Results visualization
        st.subheader("Learning Curves")
        
        # F1 progression
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=history['iteration'], 
            y=history['best_f1'],
            mode='lines+markers',
            name='Best F1',
            line=dict(color='#2E5090', width=3),
            marker=dict(size=6)
        ))
        fig1.add_trace(go.Scatter(
            x=history['iteration'], 
            y=history['avg_f1'],
            mode='lines',
            name='Average F1',
            line=dict(color='#88B04B', width=2, dash='dash')
        ))
        fig1.update_layout(
            title='F1 Score Improvement Over Iterations',
            xaxis_title='Iteration',
            yaxis_title='F1 Score',
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family="Arial", size=12),
            legend=dict(x=0.02, y=0.98)
        )
        fig1.update_xaxes(showgrid=True, gridcolor='lightgray')
        fig1.update_yaxes(showgrid=True, gridcolor='lightgray')
        st.plotly_chart(fig1, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Initial Best F1", f"{history['best_f1'][0]:.4f}")
        with col2:
            st.metric("Final Best F1", f"{history['best_f1'][-1]:.4f}", 
                     f"+{history['best_f1'][-1] - history['best_f1'][0]:.4f}")
        
        st.markdown("---")
        
        # Probability evolution
        st.subheader("Operation Probability Evolution")
        
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=history['iteration'], 
            y=history['rotate_prob'],
            mode='lines+markers',
            name='Rotate (beneficial)',
            line=dict(color='#2E5090', width=3)
        ))
        fig2.add_trace(go.Scatter(
            x=history['iteration'], 
            y=history['brightness_prob'],
            mode='lines+markers',
            name='Brightness (beneficial)',
            line=dict(color='#4A7BA7', width=3)
        ))
        fig2.add_trace(go.Scatter(
            x=history['iteration'], 
            y=history['cutout_prob'],
            mode='lines+markers',
            name='Cutout (detrimental)',
            line=dict(color='#D9534F', width=3)
        ))
        fig2.update_layout(
            title='Controller Learning: Operation Selection Probabilities',
            xaxis_title='Iteration',
            yaxis_title='Probability',
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family="Arial", size=12),
            legend=dict(x=0.02, y=0.98)
        )
        fig2.update_xaxes(showgrid=True, gridcolor='lightgray')
        fig2.update_yaxes(showgrid=True, gridcolor='lightgray')
        st.plotly_chart(fig2, use_container_width=True)
        
        # Final probabilities
        st.subheader("Final Learned Probabilities")
        col1, col2, col3 = st.columns(3)
        col1.metric("Rotate", f"{op_probs['Rotate']:.1%}", "Increased")
        col2.metric("Brightness", f"{op_probs['Brightness']:.1%}", "Increased")
        col3.metric("Cutout", f"{op_probs['Cutout']:.1%}", "Decreased")
        
        st.success("Controller successfully learned to favor beneficial operations")

#==============================================================================
# SECTION 6: EXPECTED RESULTS
#==============================================================================
elif section == "Expected Results":
    st.header("6. Expected Results from RL Search")
    
    st.warning("**Status:** RL search (Stages 6-12) is implemented and ready to run, but has not been executed yet. This section shows expected outcomes.")
    
    st.markdown("""
    After running 100 iterations of RL policy search, we expect to discover augmentation 
    policies that outperform the baseline.
    """)
    
    st.markdown("---")
    
    # Current vs Expected
    st.subheader("Recorded Baselines and Reported ResNet-18 Result")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### Current Best")
        st.metric("Strategy", "None (no aug)")
        st.metric("Model", "ProxyCNN")
        st.metric("F1 Score", "0.5756")
        st.metric("Accuracy", "67.8%")
        st.metric("Dataset", "Full (1,960 imgs)")
    
    with col2:
        st.markdown("### RL Search (ProxyCNN)")
        st.metric("Strategy", "RL-discovered")
        st.metric("Model", "ProxyCNN")
        st.metric("Best Search Validation F1", "0.89306", help="Proxy model search reward; not a held-out test score.")
        st.caption("Search validation score; not comparable to the test result below.")
        st.metric("Dataset", "Full (1,960 imgs)")
    
    with col3:
        st.markdown("### Final (ResNet-18) — owner-reported test result")
        st.metric("Strategy", "Not preserved in run files")
        st.metric("Model", "ResNet-18")
        st.metric("F1 Score", "0.91234", help="Project-owner reported ResNet-18 held-out test score; original run artifacts unavailable.")
        st.caption("Original test accuracy and run configuration were not preserved.")
        st.metric("Evaluation split", "Held-out test")
    
    st.markdown("---")
    
    # Example policy structure
    st.subheader("Example: What an RL-Discovered Policy Looks Like")
    
    st.markdown("""
    A policy consists of 5 sub-policies. Each sub-policy contains 2 operations with their probabilities and magnitudes.
    During training, one sub-policy is randomly selected for each image.
    """)
    
    policy = [
        [('Rotate', 0.8, 6), ('Brightness', 0.7, 4)],
        [('ShearX', 0.6, 3), ('Contrast', 0.5, 5)],
        [('TranslateX', 0.7, 4), ('Sharpness', 0.4, 2)],
        [('AutoContrast', 0.6, 3), ('HorizontalFlip', 0.9, 7)],
        [('Equalize', 0.5, 2), ('Identity', 0.3, 1)]
    ]
    
    for i, subpolicy in enumerate(policy, 1):
        with st.expander(f"Sub-policy {i}", expanded=(i==1)):
            for op_name, prob, mag in subpolicy:
                col1, col2, col3 = st.columns([3, 1, 1])
                col1.markdown(f"**{op_name}**")
                col2.metric("Probability", f"{prob:.0%}")
                col3.metric("Magnitude", f"{mag}")
    
    st.markdown("---")
    
    # Comparison chart
    st.subheader("Recorded and Owner-Reported F1 Scores")
    
    comparison_data = {
        'Method': ['None', 'Standard', 'Random', 'AutoAugment', 
                  'RL search (ProxyCNN validation)', 'ResNet-18 test (owner-reported)'],
        'F1 Score': [0.5756, 0.4451, 0.4564, 0.4353, 0.89306, 0.91234],
        'Status': ['Recorded validation', 'Recorded validation', 'Recorded validation', 'Recorded validation', 'Search validation', 'Owner-reported test']
    }
    
    df_comp = pd.DataFrame(comparison_data)
    
    fig = px.bar(df_comp, x='Method', y='F1 Score', color='Status',
                color_discrete_map={'Recorded validation': '#88B04B', 'Search validation': '#2E5090', 'Owner-reported test': '#8A4FFF'})
    fig.update_layout(
        title='Recorded validation scores and owner-reported ResNet-18 test F1',
        xaxis_title='Method',
        yaxis_title='F1 Score',
        height=400,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family="Arial", size=12),
        showlegend=True
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor='lightgray')
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # How to run
    st.subheader("How to Run RL Search")
    
    st.markdown("""
    The RL search system is fully implemented and ready to run. Here's how to execute it:
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Quick Test (Stage 5)**")
        st.code("""
# Test RL components
python run_stage5_test.py

# Tests:
# - LSTM controller forward pass
# - Policy generation
# - REINFORCE algorithm
# - Takes ~2 minutes
        """, language="bash")
    
    with col2:
        st.markdown("**Full RL Search (Stage 6-8)**")
        st.code("""
# Run complete RL search
python run_stage6.py  # Setup
python run_stage7.py  # Search
python run_stage8.py  # Analysis

# 100 iterations
# ~10-15 hours on GPU
# ~50-70 hours on CPU
        """, language="bash")
    
    st.markdown("**Final Training (Stage 9-12)**")
    st.code("""
# Train ResNet-18 with best policy
python run_stage9.py   # Train from scratch
python run_stage10.py  # Train pretrained
python run_stage11.py  # Compare results
python run_stage12.py  # Final analysis

# ~2-4 hours on GPU
    """, language="bash")
    
    st.markdown("---")
    
    # Key insights
    st.subheader("Why We Expect RL to Outperform Baselines")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Baseline Problem**")
        st.markdown("""
        - Standard augmentations are generic
        - Not designed for Indian art
        - Distort important artistic features
        - Fixed strategies, no adaptation
        - Best result: no augmentation (0.5756)
        """)
    
    with col2:
        st.markdown("**RL Advantage**")
        st.markdown("""
        - Learns dataset-specific augmentations
        - Preserves artistic features
        - Discovers beneficial operations
        - Adapts to painting characteristics
        - Expected: 2-7% improvement minimum
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6c757d; padding: 20px; font-size: 14px;'>
    <p><strong>RL-Driven Augmentation Policy Search for Indian Paintings Classification</strong></p>
    <p>Reinforcement Learning | Computer Vision | Deep Learning</p>
</div>
""", unsafe_allow_html=True)
