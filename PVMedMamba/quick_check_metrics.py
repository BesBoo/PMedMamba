#!/usr/bin/env python3
"""
Quick script to check metrics from checkpoint or evaluation results
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
from tabulate import tabulate


def parse_args():
    parser = argparse.ArgumentParser(description='Quick metrics viewer')
    parser.add_argument('--checkpoint', type=str, 
                        help='Path to checkpoint file (best_model.pth)')
    parser.add_argument('--results_dir', type=str,
                        help='Path to evaluation results directory')
    return parser.parse_args()


def load_checkpoint_info(checkpoint_path):
    """Load and display checkpoint information"""
    print("\n" + "="*80)
    print("CHECKPOINT INFORMATION")
    print("="*80)
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    except:
        import numpy as np
        from torch.serialization import add_safe_globals
        add_safe_globals([np.core.multiarray.scalar, np.ndarray])
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    
    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'Unknown')}")
    print(f"  Best Accuracy: {checkpoint.get('best_acc', 0):.4f} ({checkpoint.get('best_acc', 0)*100:.2f}%)")
    
    # Model configuration
    if 'args' in checkpoint:
        args = checkpoint['args']
        print(f"\nModel Configuration:")
        print(f"  Model Type: {args.get('model', 'Unknown').upper()}")
        print(f"  Number of Classes: {args.get('num_classes', 'Unknown')}")
        print(f"  Image Size: {args.get('img_size', 'Unknown')}")
        print(f"  Batch Size: {args.get('batch_size', 'Unknown')}")
        print(f"  Learning Rate: {args.get('lr', 'Unknown')}")
        print(f"  Epochs Trained: {args.get('epochs', 'Unknown')}")
        print(f"  Segments: {args.get('num_segments', 'Unknown')}")
        print(f"  Segment Overlap: {args.get('segment_overlap', 'Unknown')}")
    
    print("="*80 + "\n")


def load_evaluation_results(results_dir):
    """Load and display evaluation results"""
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    
    # Load metrics
    metrics_path = os.path.join(results_dir, 'metrics.json')
    if not os.path.exists(metrics_path):
        print(f"Error: metrics.json not found in {results_dir}")
        return
    
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    # Overall metrics
    print(f"\n{'Overall Accuracy:':<30} {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    
    # Check if binary or multi-class
    is_binary = 'precision' in metrics and 'f1' in metrics
    
    if is_binary:
        print(f"\n{'Binary Classification Metrics:':^80}")
        print("-" * 80)
        
        table_data = [
            ["Metric", "Score"],
            ["Precision", f"{metrics['precision']:.4f}"],
            ["Recall", f"{metrics['recall']:.4f}"],
            ["F1-Score", f"{metrics['f1']:.4f}"],
            ["Specificity", f"{metrics['specificity']:.4f}"],
            ["ROC-AUC", f"{metrics['roc_auc']:.4f}"]
        ]
        
        print(tabulate(table_data, headers="firstrow", tablefmt="grid"))
        
    else:
        print(f"\n{'Multi-class Classification Metrics:':^80}")
        print("-" * 80)
        
        table_data = [
            ["Metric", "Macro", "Weighted"],
            ["Precision", 
             f"{metrics.get('precision_macro', 0):.4f}", 
             f"{metrics.get('precision_weighted', 0):.4f}"],
            ["Recall", 
             f"{metrics.get('recall_macro', 0):.4f}", 
             f"{metrics.get('recall_weighted', 0):.4f}"],
            ["F1-Score", 
             f"{metrics.get('f1_macro', 0):.4f}", 
             f"{metrics.get('f1_weighted', 0):.4f}"]
        ]
        
        print(tabulate(table_data, headers="firstrow", tablefmt="grid"))
        
        if 'roc_auc_ovr' in metrics and metrics['roc_auc_ovr'] is not None:
            print(f"\nROC-AUC (One-vs-Rest): {metrics['roc_auc_ovr']:.4f}")
        
        # Per-class metrics
        print(f"\n{'Per-Class Metrics:':^80}")
        print("-" * 80)
        
        # Extract class names from metrics keys
        class_names = []
        for key in metrics.keys():
            if key.startswith('accuracy_'):
                class_name = key.replace('accuracy_', '')
                class_names.append(class_name)
        
        if class_names:
            per_class_data = [["Class", "Accuracy", "Precision", "Recall", "F1-Score"]]
            
            for class_name in class_names:
                per_class_data.append([
                    class_name,
                    f"{metrics.get(f'accuracy_{class_name}', 0):.4f}",
                    f"{metrics.get(f'precision_{class_name}', 0):.4f}",
                    f"{metrics.get(f'recall_{class_name}', 0):.4f}",
                    f"{metrics.get(f'f1_{class_name}', 0):.4f}"
                ])
            
            print(tabulate(per_class_data, headers="firstrow", tablefmt="grid"))
    
    # Confusion matrix
    cm_path = os.path.join(results_dir, 'confusion_matrix.npy')
    if os.path.exists(cm_path):
        cm = np.load(cm_path)
        print(f"\n{'Confusion Matrix:':^80}")
        print("-" * 80)
        
        # Try to get class names
        class_indices_path = os.path.join(results_dir, 'class_indices.json')
        if os.path.exists(class_indices_path):
            with open(class_indices_path, 'r') as f:
                idx_to_class = json.load(f)
                class_names = [idx_to_class[str(i)] for i in range(len(idx_to_class))]
        else:
            class_names = [f"Class {i}" for i in range(cm.shape[0])]
        
        # Create confusion matrix table
        cm_data = [["True \\ Pred"] + class_names]
        for i, true_class in enumerate(class_names):
            row = [true_class] + [str(cm[i, j]) for j in range(cm.shape[1])]
            cm_data.append(row)
        
        print(tabulate(cm_data, headers="firstrow", tablefmt="grid"))
        
        # Normalized confusion matrix
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print(f"\n{'Confusion Matrix (Normalized):':^80}")
        print("-" * 80)
        
        cm_norm_data = [["True \\ Pred"] + class_names]
        for i, true_class in enumerate(class_names):
            row = [true_class] + [f"{cm_norm[i, j]:.2%}" for j in range(cm.shape[1])]
            cm_norm_data.append(row)
        
        print(tabulate(cm_norm_data, headers="firstrow", tablefmt="grid"))
    
    # List generated files
    print(f"\n{'Generated Files:':^80}")
    print("-" * 80)
    files = os.listdir(results_dir)
    for f in sorted(files):
        file_path = os.path.join(results_dir, f)
        size = os.path.getsize(file_path)
        size_str = f"{size/1024:.1f} KB" if size < 1024*1024 else f"{size/(1024*1024):.1f} MB"
        print(f"  {f:<40} {size_str:>10}")
    
    print("="*80 + "\n")


def main():
    args = parse_args()
    
    if args.checkpoint:
        load_checkpoint_info(args.checkpoint)
    
    if args.results_dir:
        load_evaluation_results(args.results_dir)
    
    if not args.checkpoint and not args.results_dir:
        print("Please specify --checkpoint or --results_dir")
        print("\nExamples:")
        print("  python quick_check_metrics.py --checkpoint checkpoints/best_model.pth")
        print("  python quick_check_metrics.py --results_dir evaluation_results")
        print("  python quick_check_metrics.py --checkpoint checkpoints/best_model.pth --results_dir evaluation_results")


if __name__ == '__main__':
    main()