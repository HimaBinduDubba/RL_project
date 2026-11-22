# Interactive Dashboard Guide

## 🎉 Your Dashboard is Running!

### Access the Dashboard

Open your web browser and go to:

**Local URL:** http://localhost:8502

Or use one of these alternatives:
- **Network URL:** http://172.29.15.132:8502
- **External URL:** http://210.212.205.19:8502

---

## 📱 Dashboard Features

### Page 1: Overview
**What you'll see:**
- Project metrics (2,800 images, 14 classes, 72 baselines complete)
- All 13 stages with completion status
- System information and components
- Target F1 score to beat (0.5756)

**What you can do:**
- Get a quick overview of the entire project
- See which stages are complete and which are ready to run
- Understand the system architecture

---

### Page 2: Augmentation Demo 🎨
**What you'll see:**
- Interactive augmentation operations
- Visual preview of transformations
- All 17 operations available

**What you can do:**
- **Upload your own image** or use a sample color
- **Select any augmentation operation** (Rotate, Brightness, Cutout, etc.)
- **Adjust magnitude** (0-9) with a slider
- **Apply operation** and see the result instantly
- **Generate a grid** showing all 17 operations at once
- **View sample policies** to understand how policies are structured

**Try this:**
1. Click "Upload Image" or pick a color
2. Select "Rotate" from the dropdown
3. Set magnitude to 7
4. Click "Apply Operation" and see the rotation!

---

### Page 3: Baseline Results 📊
**What you'll see:**
- All 72 baseline experiment results
- Interactive charts and graphs
- Strategy comparisons
- Data scaling analysis

**What you can do:**
- **View summary metrics**: Best F1 (0.5756), average time (608s)
- **Explore box plots**: See F1 distribution by strategy
- **Analyze data scaling**: How performance improves with more data
- **View top 10 results**: Best performing experiments
- **Filter results**: By strategy and data size
- **Download data**: View full results table

**Key insights:**
- "none" strategy performs best (F1 = 0.5756)
- More data = better performance
- Random augmentation can hurt performance

---

### Page 4: RL Controller 🧠
**What you'll see:**
- RL controller architecture (LSTM, 274K params)
- Policy structure explanation
- REINFORCE algorithm details

**What you can do:**
- **Generate sample policies**: Create 1-10 policies on demand
- **Choose search space**: Full (17 ops) or Art-Safe (13 ops)
- **View policy details**: See operation sequences with probabilities
- **Understand training**: Learn how REINFORCE optimizes policies

**Try this:**
1. Select "full" search space
2. Set slider to 3 policies
3. Click "Generate Policies"
4. Expand Policy 1 to see its structure
5. Each sub-policy has 2 operations with probabilities and magnitudes

---

### Page 5: Model Architecture 🏗️
**What you'll see:**
- ProxyCNN (393K params, fast)
- ResNet-18 (11.2M params, accurate)
- Architecture details
- Performance metrics

**What you can do:**
- **Switch between models**: Toggle ProxyCNN vs ResNet-18
- **View architecture**: See layer-by-layer structure
- **Test forward pass**: Run a test image through the model
- **Compare specs**: Parameters, input size, training time

**Key differences:**
- **ProxyCNN**: Fast (17s/epoch), used during RL search
- **ResNet-18**: Accurate (120s/epoch), used for final training

---

### Page 6: Run Search 🚀
**What you'll see:**
- Configuration options for RL search
- Command previews
- Estimated run times
- Links to other stages

**What you can do:**
- **Configure search**: Select data subset, iterations, batch size
- **Preview commands**: See exact command to run
- **View other stages**: Quick reference for Stages 7-12
- **Copy commands**: Ready-to-run terminal commands

**Note:** 
- Running search from dashboard is not yet implemented
- Use the provided terminal commands instead

---

## 💡 Interactive Features

### What You Can Interact With:

1. **Augmentation Demo:**
   - Upload images
   - Adjust operation magnitude
   - Apply transformations
   - Generate operation grids

2. **Baseline Results:**
   - Filter by strategy and data size
   - Explore interactive charts (zoom, pan, hover)
   - View detailed statistics

3. **RL Controller:**
   - Generate policies on demand
   - Choose search spaces
   - See policy variations

4. **Model Architecture:**
   - Test model forward passes
   - Compare architectures
   - View real-time metrics

---

## 🎯 Use Cases

### Scenario 1: Understand the System
**Navigate:** Overview → Model Architecture → RL Controller

Learn what each component does and how they work together.

### Scenario 2: Explore Augmentations
**Navigate:** Augmentation Demo

Upload your own images and see how different operations transform them.

### Scenario 3: Analyze Results
**Navigate:** Baseline Results

Understand which strategies work best and why.

### Scenario 4: Plan Your Search
**Navigate:** RL Controller → Run Search

Generate sample policies and plan your RL search configuration.

---

## 🔧 Tips & Tricks

### Performance Tips:
- The dashboard loads data on demand - first load may be slow
- Charts are interactive - hover, zoom, pan
- Use filters to focus on specific results

### Augmentation Tips:
- Try magnitude 0 vs 9 to see the full range
- Upload a photo with clear features to see transformations better
- Generate the grid to compare all operations at once

### Baseline Analysis Tips:
- Filter by "none" strategy to see pure data scaling
- Compare "random" vs "autoaugment" strategies
- Look at standard deviation to see consistency

---

## 🐛 Troubleshooting

### Dashboard won't load?
**Check:** Is the server running?
```bash
# Check if process is running
ps aux | grep streamlit

# If not running, restart:
streamlit run app.py --server.port 8502
```

### Can't upload images?
**Try:** Using the color picker instead, or check image format (PNG, JPG, JPEG only)

### Charts not showing?
**Refresh** the page, or check that `results/baselines.csv` exists

### Policy generation fails?
**Check:** That PyTorch is installed and src/ modules are accessible

---

## 🚀 Next Steps

After exploring the dashboard:

1. **Run RL Search:**
   ```bash
   python run_stage6.py --subset 10pc --iterations 100
   ```

2. **Monitor progress** in real-time:
   - Check `results/stage6_rl_search_10pc.log`
   - Best policies saved as they're discovered

3. **Compare methods:**
   ```bash
   python compare_search_methods.py
   ```

4. **Generate final report:**
   ```bash
   python run_stage12.py
   ```

---

## 🎨 Dashboard Navigation

**Sidebar Menu:**
- Use radio buttons to switch between pages
- Current page is highlighted
- Navigation persists across page changes

**Main Area:**
- Expandable sections for details
- Interactive widgets (sliders, dropdowns, buttons)
- Real-time updates when you interact

**Footer:**
- Project info and credits

---

## 📸 Screenshot Guide

### What to Look For on Each Page:

**Overview:**
- Green checkmarks for completed stages
- Blue info boxes for ready stages
- Key metrics at the top

**Augmentation Demo:**
- Original image on left
- Augmented result on right
- Control panel in middle

**Baseline Results:**
- Box plot showing F1 distribution
- Data scaling line chart
- Top 10 results table

**RL Controller:**
- Expandable policy cards
- Probability and magnitude values
- Multiple sub-policies per policy

**Model Architecture:**
- Architecture details in columns
- Metrics displayed prominently
- Test button for forward pass

---

## 🎉 Enjoy Exploring!

Your interactive dashboard gives you full visibility into:
- ✅ Data and augmentations
- ✅ Baseline results
- ✅ Model architectures
- ✅ RL controller behavior
- ✅ Search configuration

**Have fun exploring your RL augmentation search system!** 🚀

---

## To Stop the Dashboard

When you're done:

```bash
# Press Ctrl+C in the terminal where Streamlit is running
# Or use:
pkill -f streamlit
```

---

## Quick Reference

**Start Dashboard:**
```bash
streamlit run app.py --server.port 8502
```

**Access URL:**
```
http://localhost:8502
```

**Dashboard Pages:**
1. Overview - Project status
2. Augmentation Demo - Interactive transformations
3. Baseline Results - Analyze 72 experiments
4. RL Controller - Generate policies
5. Model Architecture - Explore models
6. Run Search - Configure and launch

**Your Target:**
Beat F1 = 0.5756 with RL-discovered policies!
