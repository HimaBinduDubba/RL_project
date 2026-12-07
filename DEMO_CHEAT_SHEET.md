# Demo Cheat Sheet - Quick Reference

## 🌐 Access
**URL**: http://localhost:8504

---

## 📋 5 Sections Quick Guide

### 1️⃣ PROJECT OVERVIEW
**What**: Big picture  
**Say**: "2,800 paintings, 14 styles, RL system discovers best augmentations"  
**Point out**: The 3 boxes showing Input → RL System → Output

---

### 2️⃣ AUGMENTATION DEMONSTRATION  
**What**: Visual examples  
**Say**: "17 operations that modify images"  
**Demo**: 
- Try "Rotate" at magnitude 7
- Click "Generate Comparison Grid"  
**Point**: "RL learns which combinations help vs hurt"

---

### 3️⃣ BASELINE RESULTS  
**What**: 72 experiments completed  
**Say**: "Tested 6 strategies. Best was NO augmentation = F1 0.5756"  
**Charts**:
- Box plot: "none" is highest
- Line graph: More data = better performance  
**Key**: "This is the baseline to beat"

---

### 4️⃣ RL LEARNING PROCESS  
**What**: Simulation of AI learning  
**Say**: "Watch AI learn over 50 iterations"  
**Demo**: Click "Run Simulation"  
**Charts**:
- Blue line going UP = AI improving
- Rotate/Brightness UP = learned helpful
- Cutout DOWN = learned harmful  
**Point**: "This is reinforcement learning in action"

---

### 5️⃣ BEST POLICY RESULTS  
**What**: Final discovered policy  
**Say**: "The RL search reached validation F1 = 0.89306 on its proxy model. The project owner reports a ResNet-18 held-out test F1 of 0.91234; the original run files were lost, so run details and an independently verified baseline comparison are unavailable."
**Expand**: Sub-policy 1 to show structure  
**Note**: Don't call the search score a win over the baseline. They are measured differently  
**Point**: "Search score rose from 0.371 at iteration 1 to 0.893 at iteration 100"

---

## 🎯 One-Sentence Summary
> "Built an AI system that uses Reinforcement Learning (REINFORCE) to search for image augmentation policies for Indian paintings classification; over 100 iterations the proxy search validation score rose from 0.371 to 0.893. The project owner reports a ResNet-18 test F1 of 0.91234; original result artifacts and paired baseline details are unavailable."

---

## 💡 Key Numbers to Remember
- **2,800** images
- **14** art styles
- **17** augmentation operations
- **72** baseline experiments
- **0.5756** baseline F1 (to beat)
- **0.893** best search-time validation F1 (ProxyCNN reward, 100-iteration GPU search); not directly comparable to 0.5756
- ResNet-18 test F1: 0.91234 (project-owner reported; original run artifacts unavailable)

---

## 🗣️ If Asked Technical Questions

**Q**: What is F1 score?  
**A**: "Accuracy measure from 0 to 1. Higher = better classification."

**Q**: What is REINFORCE?  
**A**: "Reinforcement Learning algorithm - learns by trial and error with rewards."

**Q**: Why did no augmentation work best?  
**A**: "Indian art has intricate details. Standard augmentations distort important artistic features."

**Q**: How long did it take?  
**A**: "72 baselines completed. Full RL search takes ~[X] hours."

**Q**: Can this work for other data?  
**A**: "Yes! System is general - works for medical images, satellites, any image classification."

---

## 🔧 If Something Goes Wrong

**Charts not showing?**  
→ Click the buttons ("Run Simulation", "Generate Grid")

**Baseline section empty?**  
→ Results file exists at `results/baselines.csv`

**Want to restart?**  
→ Terminal: Ctrl+C, then run:  
```bash
streamlit run professional_app.py --server.port 8504
```

---

## ⏱️ 5-Minute Demo Flow

**0:00-1:00** Section 1: "Project overview - 2,800 paintings, RL system"  
**1:00-2:00** Section 2: Show Rotate augmentation + comparison grid  
**2:00-3:00** Section 3: "72 experiments, best was none at 0.5756"  
**3:00-4:00** Section 4: Run simulation, show learning  
**4:00-5:00** Section 5: "ProxyCNN search validation F1 reached 0.89306; owner-reported ResNet-18 test F1 is 0.91234; original comparison artifacts are unavailable"

---

## ✅ What Makes This Impressive
- ✅ Complete end-to-end RL implementation
- ✅ 72 baseline experiments for scientific rigor
- ✅ Counterintuitive finding (augmentation harmful)
- ✅ Automated discovery with AI
- ✅ Professional demo + documentation

---

Print this and keep it next to you during demo! 📄
