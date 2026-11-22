# Quick Start - Interactive Dashboard

## 🚀 Start in 3 Steps

### Step 1: Open Your Browser
```
http://localhost:8502
```

### Step 2: Navigate Using Sidebar
Click on any page:
- **Overview** - See project status
- **Augmentation Demo** - Try transformations (⭐ Start here!)
- **Baseline Results** - Explore 72 experiments
- **RL Controller** - Generate policies
- **Model Architecture** - Test models
- **Run Search** - Configure search

### Step 3: Interact!
Upload images, adjust sliders, click buttons, explore charts.

---

## ⭐ Recommended First Experience

### Try the Augmentation Demo:

1. Click **"Augmentation Demo"** in sidebar
2. Pick a color (or upload your own image)
3. Select **"Rotate"** from dropdown
4. Move the **magnitude slider** to 7
5. Click **"Apply Operation"**
6. See your image rotate! 🎨

Then try:
- Different operations (Brightness, Cutout, etc.)
- Different magnitudes (0 = none, 9 = maximum)
- Click "Generate Grid" to see all 17 at once

---

## 📊 Explore Your Results

### View Baseline Results:

1. Click **"Baseline Results"** in sidebar
2. See your **72 completed experiments**
3. **Hover over charts** to see details
4. **Scroll down** to see Top 10 results
5. **Filter** by strategy or data size

Key finding: **F1 = 0.5756** is your target!

---

## 🧠 Generate RL Policies

### Try the RL Controller:

1. Click **"RL Controller"** in sidebar
2. Choose **"full"** search space
3. Set slider to **3 policies**
4. Click **"Generate Policies"**
5. Expand **Policy 1** to see details

Each policy has:
- 5 sub-policies
- 2 operations per sub-policy
- Probability (0-1) and Magnitude (0-9) for each

---

## 🏗️ Test Models

### Model Architecture Page:

1. Click **"Model Architecture"**
2. Choose **ProxyCNN** or **ResNet-18**
3. Read the specs
4. Click **"Test Forward Pass"**
5. See the model process a test batch!

---

## 💡 Cool Features

### Interactive Charts (Baseline Results)
- **Zoom**: Click and drag
- **Pan**: Drag to move
- **Hover**: See exact values
- **Reset**: Double-click

### Live Policy Generation (RL Controller)
- Generate up to 10 policies at once
- Each generation is random (using current controller)
- See probability and magnitude values

### Image Upload (Augmentation Demo)
- Upload PNG, JPG, or JPEG
- Automatically resized to 224x224
- Try operations on your own photos!

---

## 📱 Dashboard Layout

```
┌─────────────────────────────────────┐
│  🎨 RL-Driven Augmentation Search   │
│  Interactive Dashboard              │
├──────────┬──────────────────────────┤
│          │                          │
│ Sidebar  │   Main Content Area      │
│          │                          │
│ - Over-  │   [Dynamic content       │
│   view   │    based on selected     │
│ - Aug    │    page]                 │
│   Demo   │                          │
│ - Base   │   - Charts               │
│   line   │   - Widgets              │
│ - RL     │   - Tables               │
│   Ctrl   │   - Images               │
│ - Model  │   - Buttons              │
│ - Search │                          │
│          │                          │
└──────────┴──────────────────────────┘
```

---

## 🎯 What Each Page Teaches You

| Page | What You Learn | Time |
|------|---------------|------|
| **Overview** | Project status, all stages | 2 min |
| **Augmentation Demo** | How operations transform images | 5 min |
| **Baseline Results** | Which strategies work best | 5 min |
| **RL Controller** | How policies are structured | 3 min |
| **Model Architecture** | Proxy vs final models | 3 min |
| **Run Search** | How to configure RL search | 2 min |

**Total exploration time: ~20 minutes**

---

## 🔥 Try These Experiments

### Experiment 1: Compare Augmentations
1. Go to Augmentation Demo
2. Upload same image
3. Try "Rotate" mag 5
4. Try "Brightness" mag 5
5. Try "Cutout" mag 5
6. Compare results!

### Experiment 2: Policy Diversity
1. Go to RL Controller
2. Generate 10 policies
3. Compare Policy 1 and Policy 10
4. Notice the variety in operations and parameters

### Experiment 3: Strategy Analysis
1. Go to Baseline Results
2. Filter to only "autoaugment" strategy
3. Look at the F1 distribution
4. Now filter to "none" strategy
5. Compare - which is better?

---

## 📚 Need Help?

### Tooltips
Hover over elements for helpful hints

### Expanders
Click "▶" to expand sections with more details

### Refresh
If something breaks, refresh the page (F5)

### Full Guide
Read `DASHBOARD_GUIDE.md` for comprehensive documentation

---

## 🎉 Key Takeaways

After exploring the dashboard, you'll understand:

✅ **How augmentations work** - Visual, interactive demos
✅ **Your baseline results** - 72 experiments, best F1 = 0.5756
✅ **RL policy structure** - 5 sub-policies, 2 ops each
✅ **Model differences** - ProxyCNN (fast) vs ResNet-18 (accurate)
✅ **Next steps** - Ready to run Stage 6 RL search

---

## 🚀 After the Dashboard

Once you've explored everything:

```bash
# Run RL search to beat the baseline
python run_stage6.py --subset 10pc --iterations 100

# Watch progress
tail -f results/stage6_rl_search_10pc.log

# Analyze results
python analyze_stage4.py
```

---

## ⌨️ Keyboard Shortcuts

In your browser:
- **F5** - Refresh page
- **Ctrl+F** - Find text
- **Ctrl+Plus** - Zoom in
- **Ctrl+Minus** - Zoom out

---

## 🌐 URL Reference

**Main Dashboard:**
```
http://localhost:8502
```

**If that doesn't work, try:**
```
http://127.0.0.1:8502
```

**To share on your network:**
```
http://172.29.15.132:8502
```

---

## 🛑 To Stop

When you're done exploring:

**Option 1:** Press `Ctrl+C` in terminal

**Option 2:** Run this command:
```bash
pkill -f streamlit
```

**Option 3:** Close terminal window

---

## ✨ Have Fun!

Your RL augmentation search system is now fully interactive. Explore, experiment, and discover how everything works together!

**Ready to dive in? Open http://localhost:8502 now!** 🚀
