# GitHub Push Guide - Step by Step

## Prerequisites

### 1. Install Git
If not already installed:
- Download from: https://git-scm.com/download/win
- Run installer with default settings
- Verify: `git --version`

### 2. Configure Git (First Time Only)
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### 3. Create GitHub Account
- Go to: https://github.com
- Sign up if you don't have an account

---

## Step-by-Step Guide

### Step 1: Create GitHub Repository

1. Go to https://github.com
2. Click the **"+"** button (top right)
3. Select **"New repository"**
4. Fill in:
   - **Repository name:** `rl-augmentation-search`
   - **Description:** `RL-Driven Augmentation Policy Search for Indian Paintings Classification`
   - **Visibility:** Choose Public or Private
   - **Do NOT** initialize with README (we already have one)
5. Click **"Create repository"**
6. **COPY** the repository URL (shown on next page)
   - Example: `https://github.com/YOUR_USERNAME/rl-augmentation-search.git`

---

### Step 2: Initialize Local Git Repository

Open PowerShell in your project folder and run:

```bash
# Navigate to project directory
cd c:\Users\Himabindu\Desktop\RL_project

# Initialize git
git init

# Check status
git status
```

You should see: "On branch master" or "On branch main"

---

### Step 3: Stage Your Files

```bash
# Add all files except those in .gitignore
git add .

# Check what will be committed
git status
```

You should see all your Python files, markdown docs, etc. listed in green.

**Note:** Large data files and results are excluded by .gitignore

---

### Step 4: Create First Commit

```bash
# Commit with meaningful message
git commit -m "Initial commit: Complete RL augmentation search system

- Implemented 17 augmentation operations
- LSTM controller with REINFORCE algorithm  
- 72 baseline experiments completed
- Professional demo application
- Comprehensive documentation"
```

---

### Step 5: Rename Branch (if needed)

GitHub's default is now "main" instead of "master":

```bash
# Check current branch
git branch

# If it says "master", rename to "main"
git branch -M main
```

---

### Step 6: Add Remote Repository

```bash
# Replace YOUR_USERNAME with your actual GitHub username
git remote add origin https://github.com/YOUR_USERNAME/rl-augmentation-search.git

# Verify
git remote -v
```

You should see your repository URL listed twice (fetch and push).

---

### Step 7: Push to GitHub

```bash
# Push to main branch
git push -u origin main
```

**First time:** You'll be asked for credentials:
- Enter your GitHub username
- Enter your GitHub password (or Personal Access Token - see below)

**Success message:** You should see:
```
Enumerating objects: XX, done.
Counting objects: 100% (XX/XX), done.
...
To https://github.com/YOUR_USERNAME/rl-augmentation-search.git
 * [new branch]      main -> main
Branch 'main' set up to track remote branch 'main' from 'origin'.
```

---

## Authentication Options

### Option 1: Personal Access Token (Recommended)

GitHub no longer accepts passwords. Use a token instead:

1. Go to GitHub.com → Settings → Developer settings
2. Personal access tokens → Tokens (classic)
3. Generate new token (classic)
4. Select scopes: `repo` (all permissions)
5. Generate token
6. **COPY** the token (you won't see it again!)
7. Use this token instead of password when pushing

### Option 2: GitHub CLI

```bash
# Install GitHub CLI
winget install GitHub.cli

# Authenticate
gh auth login

# Follow prompts
```

### Option 3: SSH Keys

More complex but more secure - see GitHub's SSH documentation.

---

## Verify Upload

1. Go to: `https://github.com/YOUR_USERNAME/rl-augmentation-search`
2. You should see:
   - All your Python files
   - Documentation files
   - README displayed on main page
   - results/ and data/ folders (empty, with .gitkeep)

---

## What Gets Uploaded

### ✅ Included (pushed to GitHub):
- All Python source code (.py files)
- Documentation (.md files)
- Configuration files (.json, .txt)
- Project structure
- README, LICENSE, requirements.txt
- Empty directory placeholders

### ❌ Excluded (via .gitignore):
- Large dataset images
- Trained model checkpoints (.pth files)
- Results files (.csv, .json, .log)
- Temporary files
- Python cache (__pycache__)
- Virtual environments

---

## Update README

Before people see your repo, update the README:

1. Open `README_GITHUB.md`
2. Replace `YOUR_USERNAME` with your actual username
3. Replace `your.email@example.com` with your email
4. Save and commit:

```bash
# Rename to README.md
mv README_GITHUB.md README.md

# Commit changes
git add README.md
git commit -m "Update README with correct URLs"
git push
```

---

## Add Description to GitHub Repository

On GitHub website:
1. Go to your repository
2. Click **"⚙️ Settings"** (repository settings, not account)
3. In "About" section (top right of main page):
   - Click **"⚙️"** (gear icon)
   - Add description: `RL-Driven Augmentation Policy Search for Indian Paintings Classification`
   - Add topics: `reinforcement-learning`, `deep-learning`, `computer-vision`, `pytorch`, `augmentation`
   - Save changes

---

## Future Updates

When you make changes to your project:

```bash
# Check what changed
git status

# Stage changes
git add .

# Commit with message
git commit -m "Description of changes"

# Push to GitHub
git push
```

---

## Common Issues & Solutions

### Issue 1: "failed to push some refs"
**Solution:**
```bash
# Pull first, then push
git pull origin main --rebase
git push
```

### Issue 2: "Authentication failed"
**Solution:** Use Personal Access Token instead of password (see above)

### Issue 3: "Large files"
**Solution:** Large files are already in .gitignore. If error persists:
```bash
# Remove from staging
git rm --cached path/to/large/file

# Update .gitignore
echo "path/to/large/file" >> .gitignore

# Commit
git add .gitignore
git commit -m "Update gitignore"
```

### Issue 4: Want to undo last commit
**Solution:**
```bash
# Undo commit but keep changes
git reset --soft HEAD~1

# Or undo commit and discard changes (careful!)
git reset --hard HEAD~1
```

---

## Creating a Great Repository Page

### Add Topics
- `reinforcement-learning`
- `deep-learning`
- `computer-vision`
- `pytorch`
- `image-augmentation`
- `indian-art`
- `lstm`
- `policy-gradient`

### Pin Important Files
GitHub automatically shows:
- README.md (main page)
- LICENSE (shows license badge)
- requirements.txt (shows dependencies)

### Add Badges (Optional)
Add to top of README.md:
```markdown
![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/pytorch-1.9+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
```

---

## Making Repository Private vs Public

### Public Repository
- ✅ Anyone can view and clone
- ✅ Good for portfolio
- ✅ Free unlimited space
- ❌ Code is visible to everyone

### Private Repository
- ✅ Only you (and collaborators) can access
- ✅ Keep code confidential
- ✅ Free for individuals
- ❌ Not visible on profile

To change:
1. Go to repository Settings
2. Scroll to "Danger Zone"
3. Click "Change visibility"

---

## Sharing Your Project

After pushing:

**GitHub URL:**
```
https://github.com/YOUR_USERNAME/rl-augmentation-search
```

**Clone command others can use:**
```bash
git clone https://github.com/YOUR_USERNAME/rl-augmentation-search.git
```

**Share on:**
- LinkedIn (portfolio project)
- Resume (GitHub link)
- Research papers (code repository)
- Job applications

---

## Complete Command Summary

```bash
# One-time setup
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"

# Initialize repository
cd c:\Users\Himabindu\Desktop\RL_project
git init
git add .
git commit -m "Initial commit: Complete RL augmentation search system"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/rl-augmentation-search.git
git push -u origin main

# Future updates
git add .
git commit -m "Your change description"
git push
```

---

## Next Steps After Pushing

1. ✅ Verify all files uploaded correctly
2. ✅ Update README with your actual username
3. ✅ Add repository description and topics
4. ✅ Share on LinkedIn/portfolio
5. ✅ Consider adding demo GIF/screenshots
6. ✅ Enable GitHub Pages for documentation (optional)

---

## Getting Help

- **Git Documentation:** https://git-scm.com/doc
- **GitHub Guides:** https://guides.github.com/
- **GitHub Support:** https://support.github.com/

---

**You're ready to push to GitHub!** 🚀

Start with Step 1: Create a GitHub repository, then follow the steps in order.
