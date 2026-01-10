"""
Rugby Portfolio Optimization - Main Entry Point
================================================

This script runs the complete ML pipeline for rugby player performance
prediction and portfolio optimization.

Research Question:
"Can Modern Portfolio Theory be applied to rugby team selection using
machine learning performance predictions, and how does prediction
accuracy affect portfolio reliability?"

Phases:
1. Points Prediction (points_per_80min)
2. Multi-KPI Prediction (tackles_per_80min, meters_per_80min)
3. Portfolio Optimization (Modern Portfolio Theory)

Usage:
    python main.py              # Run all phases
    python main.py --phase 1    # Run Phase 1 only
    python main.py --phase 2    # Run Phase 2 only
    python main.py --phase 3    # Run Phase 3 only
    python main.py --summary    # Show summary only
"""

import sys
import os
import argparse
import time
from pathlib import Path

# Set random seed for reproducibility
import numpy as np
np.random.seed(42)


def print_header():
    """Print project header."""
    print("\n" + "="*70)
    print("  RUGBY PORTFOLIO OPTIMIZATION")
    print("  Machine Learning for Player Performance Prediction")
    print("="*70)
    print("\n  Research Question:")
    print("  'Can Modern Portfolio Theory be applied to rugby team selection")
    print("  using machine learning performance predictions, and how does")
    print("  prediction accuracy affect portfolio reliability?'")
    print("\n  Author: Romane Jalle")
    print("  University: NEOMA Business School")
    print("  Date: January 2026")
    print("="*70 + "\n")


def run_phase1():
    """
    Phase 1: Points Prediction
    Predicts points_per_80min for forwards and backs.
    """
    print("\n" + "="*70)
    print("  PHASE 1: POINTS PREDICTION")
    print("="*70)
    
    phase1_dir = Path('phase1_points_prediction')
    
    if not phase1_dir.exists():
        print(" ERROR: phase1_points_prediction directory not found")
        return False
    
    original_dir = os.getcwd()
    os.chdir(phase1_dir)
    
    try:
        sys.path.insert(0, 'src')
        
        print("\n[1/2] Checking Phase 1 results...")
        
        # Check if models exist
        models_dir = Path('results/models')
        metrics_file = Path('results/metrics/phase1_final_metrics.csv')
        
        if metrics_file.exists():
            import pandas as pd
            df = pd.read_csv(metrics_file)
            print("\n  Phase 1 models already trained:")
            for _, row in df.iterrows():
                print(f"     - {row['Group']}: {row['Best_Model']} (R²={row['Test_R2']:.3f})")
        else:
            print("\n  Models not found. Run training:")
            print("     cd phase1_points_prediction && python train_phase1.py")
            return False
        
        # Check baseline comparison
        print("\n[2/2] Checking baseline comparison...")
        baseline_file = Path('results/metrics/baseline_comparison.csv')
        if baseline_file.exists():
            import pandas as pd
            df = pd.read_csv(baseline_file)
            print("\n   Baseline comparison results:")
            for _, row in df.iterrows():
                improvement = row['Improvement_vs_Lag1']
                emoji = "OK" if improvement > 0.05 else "WARN" if improvement > -0.05 else "FAIL"
                print(f"     {emoji} {row['Group']}: ML vs Lag1 = {improvement:+.3f}")
        else:
            print(" Baseline comparison not found")
        
        print("\nPHASE 1 COMPLETE")
        return True
        
    except Exception as e:
        print(f"\n ERROR in Phase 1: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        os.chdir(original_dir)
        if 'src' in sys.path:
            sys.path.remove('src')


def run_phase2():
    """
    Phase 2: Multi-KPI Prediction
    Predicts tackles_per_80min and meters_per_80min.
    """
    print("\n" + "="*70)
    print("  PHASE 2: TACKLES & METERS PREDICTION")
    print("="*70)
    
    phase2_dir = Path('phase2_multi_kpi')
    
    if not phase2_dir.exists():
        print(" ERROR: phase2_multi_kpi directory not found")
        return False
    
    original_dir = os.getcwd()
    os.chdir(phase2_dir)
    
    try:
        sys.path.insert(0, 'src')
        
        print("\n[1/2] Checking Phase 2 results...")
        
        # Check if models exist
        metrics_file = Path('results/metrics/phase2_final_metrics.csv')
        
        if metrics_file.exists():
            import pandas as pd
            df = pd.read_csv(metrics_file)
            print("\n   Phase 2 models already trained:")
            for _, row in df.iterrows():
                print(f"     - {row['Target']} {row['Group']}: {row['Best_Model']} (R²={row['Test_R2']:.3f})")
        else:
            print("\n   Models not found. Run training:")
            print("     cd phase2_multi_kpi && python train_phase2.py")
            return False
        
        # Check baseline comparison
        print("\n[2/2] Checking baseline comparison...")
        baseline_file = Path('results/metrics/baseline_comparison.csv')
        if baseline_file.exists():
            import pandas as pd
            df = pd.read_csv(baseline_file)
            print("\n   Baseline comparison results:")
            for _, row in df.iterrows():
                improvement = row['Improvement_vs_Lag1']
                emoji = "OK" if improvement > 0.05 else "WARN" if improvement > -0.05 else "FAIL"
                print(f"     {emoji} {row['Target']} {row['Group']}: ML vs Lag1 = {improvement:+.3f}")
        else:
            print("   Baseline comparison not found")
        
        print("\n PHASE 2 COMPLETE")
        return True
        
    except Exception as e:
        print(f"\n ERROR in Phase 2: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        os.chdir(original_dir)
        if 'src' in sys.path:
            sys.path.remove('src')


def run_phase3():
    """
    Phase 3: Portfolio Optimization
    Applies Modern Portfolio Theory to team selection.
    """
    print("\n" + "="*70)
    print("  PHASE 3: PORTFOLIO OPTIMIZATION")
    print("="*70)
    
    phase3_dir = Path('phase3_portfolio_optimizer')
    
    if not phase3_dir.exists():
        print(" ERROR: phase3_portfolio_optimizer directory not found")
        return False
    
    original_dir = os.getcwd()
    os.chdir(phase3_dir)
    
    try:
        sys.path.insert(0, 'src')
        
        print("\n[1/2] Checking Phase 3 results...")
        
        # Check if results exist
        metrics_file = Path('results/metrics/strategy_comparison.csv')
        
        if metrics_file.exists():
            import pandas as pd
            df = pd.read_csv(metrics_file)
            print("\n   Portfolio optimization results:")
            for _, row in df.iterrows():
                overlap = row['overlap_pct']
                emoji = "OK" if overlap >= 70 else "WARN"
                print(f"     {emoji} {row['strategy']}: {overlap:.1f}% overlap (ML vs True)")
        else:
            print("\n   Results not found. Run optimization:")
            print("     cd phase3_portfolio_optimizer && python run_optimization.py")
            return False
        
        # Check figures
        print("\n[2/2] Checking visualizations...")
        figures_dir = Path('results/figures')
        figures = list(figures_dir.glob('*.png'))
        print(f"\n   {len(figures)} visualizations generated")
        
        print("\n PHASE 3 COMPLETE")
        return True
        
    except Exception as e:
        print(f"\n ERROR in Phase 3: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        os.chdir(original_dir)
        if 'src' in sys.path:
            sys.path.remove('src')


def print_summary():
    """Print final summary of all results."""
    print("\n" + "="*70)
    print("  FINAL SUMMARY")
    print("="*70)
    
    print("\n" + "-"*70)
    print("  RESEARCH QUESTION:")
    print("-"*70)
    print("  'Can Modern Portfolio Theory be applied to rugby team selection")
    print("  using machine learning performance predictions, and how does")
    print("  prediction accuracy affect portfolio reliability?'")
    
    # Phase 1 results
    print("\n" + "-"*70)
    print("  PHASE 1 - POINTS PREDICTION:")
    print("-"*70)
    phase1_metrics = Path('phase1_points_prediction/results/metrics/phase1_final_metrics.csv')
    if phase1_metrics.exists():
        import pandas as pd
        df = pd.read_csv(phase1_metrics)
        for _, row in df.iterrows():
            print(f"  {row['Group']}: {row['Best_Model']} (R²={row['Test_R2']:.3f})")
    else:
        print("  Results not available")
    
    # Phase 2 results
    print("\n" + "-"*70)
    print("  PHASE 2 - TACKLES & METERS PREDICTION:")
    print("-"*70)
    phase2_metrics = Path('phase2_multi_kpi/results/metrics/phase2_final_metrics.csv')
    if phase2_metrics.exists():
        import pandas as pd
        df = pd.read_csv(phase2_metrics)
        for _, row in df.iterrows():
            print(f"  {row['Target']} {row['Group']}: {row['Best_Model']} (R²={row['Test_R2']:.3f})")
    else:
        print("  Results not available")
    
    # Phase 3 results
    print("\n" + "-"*70)
    print("  PHASE 3 - PORTFOLIO OPTIMIZATION:")
    print("-"*70)
    phase3_metrics = Path('phase3_portfolio_optimizer/results/metrics/strategy_comparison.csv')
    if phase3_metrics.exists():
        import pandas as pd
        df = pd.read_csv(phase3_metrics)
        for _, row in df.iterrows():
            overlap = row['overlap_pct']
            emoji = "OK" if overlap >= 70 else "WARN"
            print(f"  {emoji} {row['strategy']}: {overlap:.1f}% overlap | Perf={row['perf_ml']:.2f} | Risk={row['risk_ml']:.2f}")
    else:
        print(" Results not available")
    
   
    
    # File locations
    print("-"*70)
    print("  OUTPUT LOCATIONS:")
    print("-"*70)
    print("  Phase 1: phase1_points_prediction/results/")
    print("  Phase 2: phase2_multi_kpi/results/")
    print("  Phase 3: phase3_portfolio_optimizer/results/")
    
    print("\n" + "-"*70)
    print("  NOTEBOOKS:")
    print("-"*70)
    print("  Phase 1: phase1_points_prediction/notebooks/")
    print("  Phase 2: phase2_multi_kpi/notebooks/")
    print("  Phase 3: phase3_portfolio_optimizer/notebooks/")
    
    print("\n" + "="*70 + "\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Rugby Portfolio Optimization - ML Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py              # Run all phases
  python main.py --phase 1    # Run Phase 1 only
  python main.py --phase 2    # Run Phase 2 only  
  python main.py --phase 3    # Run Phase 3 only
  python main.py --summary    # Show summary only
        """
    )
    
    parser.add_argument('--phase', type=int, choices=[1, 2, 3],
                        help='Run specific phase only (1, 2, or 3)')
    parser.add_argument('--summary', action='store_true',
                        help='Show summary of existing results')
    
    args = parser.parse_args()
    
    # Print header
    print_header()
    
    # Record start time
    start_time = time.time()
    
    # Summary only mode
    if args.summary:
        print_summary()
        elapsed = time.time() - start_time
        print(f"  Execution time: {elapsed:.1f} seconds\n")
        return
    
    # Run specific phase or all phases
    if args.phase == 1:
        success = run_phase1()
    elif args.phase == 2:
        success = run_phase2()
    elif args.phase == 3:
        success = run_phase3()
    else:
        # Run all phases
        print("\n Running all phases...\n")
        
        success1 = run_phase1()
        success2 = run_phase2()
        success3 = run_phase3()
        
        success = success1 and success2 and success3
    
    # Print summary
    print_summary()
    
    # Print execution time
    elapsed = time.time() - start_time
    print(f"  Total execution time: {elapsed:.1f} seconds")
    
    if success:
        print("\n Pipeline completed successfully!\n")
    else:
        print("\n Pipeline completed with some errors. Check logs above.\n")


if __name__ == "__main__":
    main()