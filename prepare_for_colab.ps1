# PowerShell Script to Prepare Files for Colab
# Run this on your Windows computer

Write-Host "="*80 -ForegroundColor Cyan
Write-Host "PREPARING FILES FOR GOOGLE COLAB" -ForegroundColor Cyan
Write-Host "="*80 -ForegroundColor Cyan

# Set location
$projectPath = "C:\Users\Himabindu\Desktop\RL_project"
Set-Location $projectPath

Write-Host "`nCurrent directory: $projectPath" -ForegroundColor Yellow

# Step 1: Check required files exist
Write-Host "`n[1/5] Checking required files..." -ForegroundColor Green

$requiredFiles = @(
    "data\splits\train.json",
    "data\splits\val.json",
    "data\splits\test.json",
    "run_rl_colab_fast.py",
    "Indian Paintings_Final-20261120T062225Z-1-001\Indian Paintings_Final"
)

$allExist = $true
foreach ($file in $requiredFiles) {
    if (Test-Path $file) {
        Write-Host "  ✓ $file" -ForegroundColor Green
    } else {
        Write-Host "  ✗ $file NOT FOUND!" -ForegroundColor Red
        $allExist = $false
    }
}

if (-not $allExist) {
    Write-Host "`n❌ Some required files are missing!" -ForegroundColor Red
    Write-Host "Please ensure all files are in place before running this script." -ForegroundColor Red
    pause
    exit
}

# Step 2: Calculate size
Write-Host "`n[2/5] Calculating size..." -ForegroundColor Green

$dataSize = (Get-ChildItem "data\splits" -Recurse | Measure-Object -Property Length -Sum).Sum / 1MB
$imageSize = (Get-ChildItem "Indian Paintings_Final-20261120T062225Z-1-001" -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB
$totalSize = $dataSize + $imageSize + 0.1  # +0.1 for script

Write-Host "  Data splits: $([math]::Round($dataSize, 2)) MB" -ForegroundColor Yellow
Write-Host "  Images: $([math]::Round($imageSize, 2)) MB" -ForegroundColor Yellow
Write-Host "  Total: $([math]::Round($totalSize, 2)) MB" -ForegroundColor Yellow

# Step 3: Create clean directory
Write-Host "`n[3/5] Creating clean directory structure..." -ForegroundColor Green

$tempDir = "RL_project_for_colab"
if (Test-Path $tempDir) {
    Write-Host "  Removing old directory..." -ForegroundColor Yellow
    Remove-Item $tempDir -Recurse -Force
}

New-Item -ItemType Directory -Path $tempDir -Force | Out-Null
Write-Host "  ✓ Created $tempDir" -ForegroundColor Green

# Step 4: Copy files
Write-Host "`n[4/5] Copying files..." -ForegroundColor Green

# Copy data splits
Write-Host "  Copying data/splits..." -ForegroundColor Yellow
Copy-Item "data\splits" -Destination "$tempDir\data\splits" -Recurse -Force
Write-Host "  ✓ Data splits copied" -ForegroundColor Green

# Copy images
Write-Host "  Copying images (this may take a few minutes)..." -ForegroundColor Yellow
Copy-Item "Indian Paintings_Final-20261120T062225Z-1-001" -Destination "$tempDir\" -Recurse -Force
Write-Host "  ✓ Images copied" -ForegroundColor Green

# Copy script
Write-Host "  Copying RL script..." -ForegroundColor Yellow
Copy-Item "run_rl_colab_fast.py" -Destination "$tempDir\" -Force
Write-Host "  ✓ Script copied" -ForegroundColor Green

# Step 5: Create zip
Write-Host "`n[5/5] Creating zip file..." -ForegroundColor Green

$zipPath = "$projectPath\RL_project_colab.zip"
if (Test-Path $zipPath) {
    Write-Host "  Removing old zip..." -ForegroundColor Yellow
    Remove-Item $zipPath -Force
}

Write-Host "  Compressing (this may take a few minutes)..." -ForegroundColor Yellow
Compress-Archive -Path "$tempDir\*" -DestinationPath $zipPath -CompressionLevel Optimal

$zipSize = (Get-Item $zipPath).Length / 1MB
Write-Host "  ✓ Zip created: $([math]::Round($zipSize, 2)) MB" -ForegroundColor Green

# Cleanup
Write-Host "`nCleaning up temporary directory..." -ForegroundColor Yellow
Remove-Item $tempDir -Recurse -Force

# Summary
Write-Host "`n" + "="*80 -ForegroundColor Cyan
Write-Host "✅ PREPARATION COMPLETE!" -ForegroundColor Green
Write-Host "="*80 -ForegroundColor Cyan

Write-Host "`nZip file created: $zipPath" -ForegroundColor Yellow
Write-Host "Size: $([math]::Round($zipSize, 2)) MB" -ForegroundColor Yellow

Write-Host "`n📋 NEXT STEPS:" -ForegroundColor Cyan
Write-Host "  1. Upload RL_project_colab.zip to Google Drive" -ForegroundColor White
Write-Host "  2. Create folder: MyDrive/Colab_Projects/" -ForegroundColor White
Write-Host "  3. Put the zip in that folder" -ForegroundColor White
Write-Host "  4. Open Google Colab: https://colab.research.google.com" -ForegroundColor White
Write-Host "  5. Follow the notebook in SHIFT_TO_COLAB_COMPLETE.md" -ForegroundColor White

Write-Host "`n⏱️  ESTIMATED TIME ON COLAB:" -ForegroundColor Cyan
Write-Host "  Upload to Drive: ~5-10 minutes" -ForegroundColor White
Write-Host "  Setup in Colab: ~5 minutes" -ForegroundColor White
Write-Host "  RL Search: ~45-60 minutes" -ForegroundColor White
Write-Host "  Total: ~60-80 minutes" -ForegroundColor White

Write-Host "`n🎯 EXPECTED OUTCOME:" -ForegroundColor Cyan
Write-Host "  F1 Score: 0.40-0.55" -ForegroundColor White
Write-Host "  Chance to beat baseline (0.5756): 30-40%" -ForegroundColor White

Write-Host "`n"
pause
