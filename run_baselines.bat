@echo off
cd /d "c:\Users\Himabindu\Desktop\RL_project"
python experiments/baselines.py > baselines_log.txt 2>&1
echo Baselines completed! >> baselines_log.txt
