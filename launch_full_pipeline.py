"""
Complete Pipeline Launcher

Executes the full experimental pipeline from Stage 4 analysis through Stage 12.
Can be run in sequence or individual stages can be executed.
"""

import sys
import subprocess
import time
from pathlib import Path
from datetime import datetime


def run_command(command, description, timeout_hours=24):
    """Run a command and capture output."""
    print(f"\n{'='*70}")
    print(f"RUNNING: {description}")
    print(f"{'='*70}")
    print(f"Command: {command}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=False,
            text=True,
            timeout=timeout_hours * 3600
        )
        
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"\n{'='*70}")
            print(f"✓ COMPLETED: {description}")
            print(f"  Time: {elapsed/3600:.2f} hours")
            print(f"{'='*70}\n")
            return True
        else:
            print(f"\n{'='*70}")
            print(f"✗ FAILED: {description}")
            print(f"  Exit code: {result.returncode}")
            print(f"{'='*70}\n")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"\n{'='*70}")
        print(f"⏱ TIMEOUT: {description}")
        print(f"  Exceeded {timeout_hours} hours")
        print(f"{'='*70}\n")
        return False
    except KeyboardInterrupt:
        print(f"\n{'='*70}")
        print(f"⏸ INTERRUPTED: {description}")
        print(f"{'='*70}\n")
        raise
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"✗ ERROR: {description}")
        print(f"  {str(e)}")
        print(f"{'='*70}\n")
        return False


def check_baselines_complete():
    """Check if baseline experiments are complete."""
    import pandas as pd
    
    results_file = Path('results/baselines.csv')
    if not results_file.exists():
        return False, 0
    
    try:
        df = pd.read_csv(results_file)
        count = len(df)
        return count >= 72, count
    except:
        return False, 0


def launch_full_pipeline(start_from='stage4_analysis'):
    """Launch the complete experimental pipeline.
    
    Args:
        start_from: Which stage to start from
                   'stage4_analysis', 'stage6', 'stage7', 'stage8', 'stage9', 
                   'stage10', 'stage11', 'stage12'
    """
    print("\n" + "="*70)
    print("COMPLETE PIPELINE LAUNCHER")
    print("="*70)
    print(f"\nStarting from: {start_from}")
    print(f"Launch time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70 + "\n")
    
    # Define pipeline stages
    stages = {
        'stage4_analysis': {
            'command': 'python analyze_stage4.py',
            'description': 'Stage 4: Analyze Baseline Results',
            'timeout': 0.5
        },
        'stage6': {
            'command': 'python run_stage6.py --subset 10pc --iterations 100 --policies 8',
            'description': 'Stage 6: RL-Driven Policy Search',
            'timeout': 20
        },
        'stage7': {
            'command': 'python run_stage7.py --subset 10pc --num-policies 800',
            'description': 'Stage 7: Random Search Control',
            'timeout': 20
        },
        'compare': {
            'command': 'python compare_search_methods.py',
            'description': 'Compare RL vs Random Search',
            'timeout': 0.5
        },
        'stage8': {
            'command': 'python run_stage8.py --model resnet18 --epochs 200 --manual-policy',
            'description': 'Stage 8: Final Training with Best Policy',
            'timeout': 5
        },
        'stage9': {
            'command': 'python run_stage9.py --manual-policy --seeds 3',
            'description': 'Stage 9: Data Efficiency Study',
            'timeout': 10
        },
        'stage10': {
            'command': 'python run_stage10.py --subset 10pc --seeds 3',
            'description': 'Stage 10: Ablation Studies',
            'timeout': 10
        },
        'stage11': {
            'command': 'python run_stage11.py',
            'description': 'Stage 11: Comprehensive Analysis',
            'timeout': 0.5
        },
        'stage12': {
            'command': 'python run_stage12.py',
            'description': 'Stage 12: Final Report Generation',
            'timeout': 0.5
        }
    }
    
    # Get ordered list of stages
    stage_order = [
        'stage4_analysis', 'stage6', 'stage7', 'compare',
        'stage8', 'stage9', 'stage10', 'stage11', 'stage12'
    ]
    
    # Find starting index
    try:
        start_idx = stage_order.index(start_from)
    except ValueError:
        print(f"ERROR: Unknown starting stage '{start_from}'")
        return
    
    # Execute stages
    completed = []
    failed = []
    
    for stage_name in stage_order[start_idx:]:
        stage = stages[stage_name]
        
        # Special handling for stage8 and stage9 (need manual policy)
        if stage_name in ['stage8', 'stage9']:
            print(f"\n⚠️  WARNING: {stage_name} requires a manual policy specification.")
            print("   The script will use an example policy for testing.")
            response = input("   Continue with example policy? (y/n): ")
            if response.lower() != 'y':
                print(f"   Skipping {stage_name}")
                continue
        
        success = run_command(
            stage['command'],
            stage['description'],
            stage['timeout']
        )
        
        if success:
            completed.append(stage_name)
        else:
            failed.append(stage_name)
            print(f"\n⚠️  {stage_name} failed. Continue with remaining stages? (y/n): ")
            response = input()
            if response.lower() != 'y':
                break
    
    # Final summary
    print("\n" + "="*70)
    print("PIPELINE EXECUTION SUMMARY")
    print("="*70)
    print(f"\nCompleted: {len(completed)}/{len(stage_order[start_idx:])} stages")
    
    if completed:
        print(f"\n✓ Successful stages:")
        for stage in completed:
            print(f"  - {stage}")
    
    if failed:
        print(f"\n✗ Failed stages:")
        for stage in failed:
            print(f"  - {stage}")
    
    print("\n" + "="*70)
    print(f"Pipeline ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70 + "\n")


def main():
    """Main entry point with options."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Launch complete experimental pipeline')
    parser.add_argument('--start-from', type=str, default='stage4_analysis',
                       choices=['stage4_analysis', 'stage6', 'stage7', 'stage8', 
                               'stage9', 'stage10', 'stage11', 'stage12'],
                       help='Which stage to start from')
    parser.add_argument('--check-baselines', action='store_true',
                       help='Check if baselines are complete before starting')
    parser.add_argument('--wait-for-baselines', action='store_true',
                       help='Wait for baselines to complete before starting')
    
    args = parser.parse_args()
    
    # Check baselines if requested
    if args.check_baselines or args.wait_for_baselines:
        complete, count = check_baselines_complete()
        
        if complete:
            print(f"✓ Baselines complete: {count}/72 experiments")
        else:
            print(f"⏳ Baselines in progress: {count}/72 experiments")
            
            if args.wait_for_baselines:
                print("\nWaiting for baselines to complete...")
                print("Checking every 5 minutes...")
                
                while not complete:
                    time.sleep(300)  # 5 minutes
                    complete, count = check_baselines_complete()
                    print(f"  [{datetime.now().strftime('%H:%M:%S')}] Progress: {count}/72")
                
                print("\n✓ Baselines complete! Starting pipeline...\n")
            elif not complete:
                print("\n⚠️  Baselines not complete yet.")
                response = input("Continue anyway? (y/n): ")
                if response.lower() != 'y':
                    print("Exiting. Run with --wait-for-baselines to wait automatically.")
                    return
    
    # Launch pipeline
    launch_full_pipeline(start_from=args.start_from)


if __name__ == '__main__':
    main()
