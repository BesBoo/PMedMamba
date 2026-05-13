import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# Auto-detect and import model file
def find_and_import_model():
    """Auto-detect PVMedMambaCNNGate.py in multiple locations"""
    
    # Possible locations
    search_paths = [
        '.',  # Current directory
        './models',
        '../',
        '/kaggle/input',
        '/kaggle/working',
    ]
    
    # Also search all subdirectories in /kaggle/input
    if os.path.exists('/kaggle/input'):
        for subdir in os.listdir('/kaggle/input'):
            search_paths.append(f'/kaggle/input/{subdir}')
    
    model_file = 'PVMedMambaCNNGate.py'
    found_path = None
    
    print("Searching for model file...")
    for path in search_paths:
        if os.path.exists(path):
            check_path = os.path.join(path, model_file)
            if os.path.exists(check_path):
                found_path = path
                print(f"✓ Found model file at: {check_path}")
                break
    
    if found_path is None:
        print(f"\n✗ ERROR: Could not find {model_file}")
        print("\nSearched in:")
        for path in search_paths:
            print(f"  - {path}")
        print("\n" + "="*80)
        print("SOLUTION FOR KAGGLE:")
        print("="*80)
        print("1. Upload PVMedMambaCNNGate.py as a dataset")
        print("2. Add it as input to your notebook")
        print("3. Or copy the file to /kaggle/working/")
        print("="*80)
        sys.exit(1)
    
    # Add to path if not already there
    if found_path not in sys.path:
        sys.path.insert(0, found_path)
    
    # Import the models
    try:
        from PVMedMambaCNNGate import (
            hybrid_vssm_t,
            hybrid_vssm_s,
            hybrid_vssm_b
        )
        print("✓ Successfully imported model classes\n")
        return hybrid_vssm_t, hybrid_vssm_s, hybrid_vssm_b
    except ImportError as e:
        print(f"✗ Error importing model: {e}")
        sys.exit(1)

# Import models
hybrid_vssm_t, hybrid_vssm_s, hybrid_vssm_b = find_and_import_model()

# Import metrics libraries
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
    balanced_accuracy_score
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import cycle


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Evaluate Hybrid VSSM Model')
    
    # Model and checkpoint
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (best_model.pth)')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config.json (auto-detect if None)')
    parser.add_argument('--class_indices', type=str, default=None,
                        help='Path to class_indices.json (auto-detect if None)')
    
    # Data configuration
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to test/validation dataset')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of dataloader workers')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Input image size')
    
    # Output
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                        help='Directory to save evaluation results')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Save per-sample predictions to CSV')
    
    # Performance
    parser.add_argument('--use_amp', action='store_true', default=True,
                        help='Use automatic mixed precision')
    parser.add_argument('--channels_last', action='store_true', default=True,
                        help='Use channels_last memory format')
    
    return parser.parse_args()


def load_config(checkpoint_path, config_path=None):
    """Load training configuration from checkpoint or config file"""
    checkpoint_dir = os.path.dirname(checkpoint_path)
    
    if config_path is None:
        config_path = os.path.join(checkpoint_dir, 'config.json')
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"✓ Loaded config from {config_path}")
        return config
    else:
        print(f"⚠ Config file not found at {config_path}")
        print("  Using default configuration...")
        return {
            'model': 'tiny',
            'architecture': 'three_way',
            'num_segments': 4,
            'segment_overlap': 0.25,
            'd_state': 16,
            'drop_path_rate': 0.1,
            'gated_kernel_size': 7,
            'gated_expansion': 2.0,
        }


def load_class_indices(checkpoint_path, class_indices_path=None):
    """Load class indices mapping"""
    checkpoint_dir = os.path.dirname(checkpoint_path)
    
    if class_indices_path is None:
        class_indices_path = os.path.join(checkpoint_dir, 'class_indices.json')
    
    if os.path.exists(class_indices_path):
        with open(class_indices_path, 'r') as f:
            idx_to_class = json.load(f)
        # Convert keys back to int
        idx_to_class = {int(k): v for k, v in idx_to_class.items()}
        print(f"✓ Loaded class indices from {class_indices_path}")
        return idx_to_class
    else:
        print(f"⚠ Class indices file not found at {class_indices_path}")
        return None


def get_model(config, num_classes):
    """Create model based on config"""
    model_dict = {
        'tiny': hybrid_vssm_t,
        'small': hybrid_vssm_s,
        'base': hybrid_vssm_b
    }
    
    model_type = config.get('model', 'tiny')
    
    model = model_dict[model_type](
        num_classes=num_classes,
        architecture=config.get('architecture', 'three_way'),
        num_segments=config.get('num_segments', 4),
        segment_overlap=config.get('segment_overlap', 0.25),
        d_state=config.get('d_state', 16),
        drop_path_rate=config.get('drop_path_rate', 0.1),
        use_checkpoint=False,  # Not needed for evaluation
        gated_kernel_size=config.get('gated_kernel_size', 7),
        gated_expansion=config.get('gated_expansion', 2.0),
    )
    
    return model


def get_data_loader(data_path, batch_size, img_size, num_workers):
    """Create data loader for evaluation"""
    
    # Check if data_path has train/val structure or is direct class folders
    potential_test_dir = os.path.join(data_path, 'test')
    potential_val_dir = os.path.join(data_path, 'val')
    
    if os.path.exists(potential_test_dir):
        eval_dir = potential_test_dir
        print(f"✓ Found test directory: {eval_dir}")
    elif os.path.exists(potential_val_dir):
        eval_dir = potential_val_dir
        print(f"✓ Found val directory: {eval_dir}")
    else:
        eval_dir = data_path
        print(f"✓ Using data directory: {eval_dir}")
    
    # Define transforms (same as validation in training)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create dataset
    dataset = datasets.ImageFolder(eval_dir, transform=transform)
    
    # Create data loader
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
    )
    
    class_names = dataset.classes
    class_to_idx = dataset.class_to_idx
    
    print(f"✓ Loaded {len(dataset)} images")
    print(f"✓ Classes: {class_names}")
    
    return loader, class_names, class_to_idx


@torch.no_grad()
def evaluate_model(model, data_loader, device, args):
    """Evaluate model and collect predictions"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    all_losses = []
    
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    eval_bar = tqdm(data_loader, desc='Evaluating', file=sys.stdout)
    
    for images, labels in eval_bar:
        if args.channels_last:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        # Forward pass with AMP if enabled
        if args.use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                losses = criterion(outputs, labels)
        else:
            with torch.inference_mode():
                outputs = model(images)
                losses = criterion(outputs, labels)
        
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        
        # Collect results
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        all_losses.extend(losses.cpu().numpy())
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_losses = np.array(all_losses)
    
    return all_preds, all_labels, all_probs, all_losses


def calculate_metrics(y_true, y_pred, y_probs, class_names):
    """Calculate comprehensive metrics"""
    
    metrics = {}
    
    # Basic metrics
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['balanced_accuracy'] = float(balanced_accuracy_score(y_true, y_pred))
    
    # Weighted metrics (for imbalanced datasets)
    metrics['precision_weighted'] = float(precision_score(y_true, y_pred, average='weighted', zero_division=0))
    metrics['recall_weighted'] = float(recall_score(y_true, y_pred, average='weighted', zero_division=0))
    metrics['f1_weighted'] = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
    
    # Macro metrics (equal weight per class)
    metrics['precision_macro'] = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['f1_macro'] = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    
    # Micro metrics (aggregate contributions)
    metrics['precision_micro'] = float(precision_score(y_true, y_pred, average='micro', zero_division=0))
    metrics['recall_micro'] = float(recall_score(y_true, y_pred, average='micro', zero_division=0))
    metrics['f1_micro'] = float(f1_score(y_true, y_pred, average='micro', zero_division=0))
    
    # Per-class metrics
    per_class_precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    metrics['per_class'] = {}
    for i, class_name in enumerate(class_names):
        metrics['per_class'][class_name] = {
            'precision': float(per_class_precision[i]),
            'recall': float(per_class_recall[i]),
            'f1_score': float(per_class_f1[i])
        }
    
    # Additional metrics
    metrics['cohen_kappa'] = float(cohen_kappa_score(y_true, y_pred))
    metrics['matthews_corrcoef'] = float(matthews_corrcoef(y_true, y_pred))
    
    # ROC AUC (if binary or multi-class)
    num_classes = len(class_names)
    try:
        if num_classes == 2:
            # Binary classification
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_probs[:, 1]))
            metrics['average_precision'] = float(average_precision_score(y_true, y_probs[:, 1]))
        else:
            # Multi-class (one-vs-rest)
            metrics['roc_auc_ovr'] = float(roc_auc_score(y_true, y_probs, multi_class='ovr', average='weighted'))
            metrics['roc_auc_ovo'] = float(roc_auc_score(y_true, y_probs, multi_class='ovo', average='weighted'))
    except Exception as e:
        print(f"⚠ Warning: Could not calculate ROC AUC: {e}")
        metrics['roc_auc'] = None
    
    # Confusion matrix
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=18, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved confusion matrix to {save_path}")


def plot_normalized_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot normalized confusion matrix (percentages)"""
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage'})
    plt.title('Normalized Confusion Matrix (%)', fontsize=18, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved normalized confusion matrix to {save_path}")


def plot_per_class_metrics(metrics, class_names, save_path):
    """Plot per-class precision, recall, F1-score"""
    per_class = metrics['per_class']
    
    classes = list(per_class.keys())
    precision = [per_class[c]['precision'] for c in classes]
    recall = [per_class[c]['recall'] for c in classes]
    f1 = [per_class[c]['f1_score'] for c in classes]
    
    x = np.arange(len(classes))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(14, 8))
    bars1 = ax.bar(x - width, precision, width, label='Precision', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x, recall, width, label='Recall', color='#2ecc71', alpha=0.8)
    bars3 = ax.bar(x + width, f1, width, label='F1-Score', color='#e74c3c', alpha=0.8)
    
    ax.set_xlabel('Class', fontsize=14, fontweight='bold')
    ax.set_ylabel('Score', fontsize=14, fontweight='bold')
    ax.set_title('Per-Class Metrics', fontsize=18, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend(fontsize=12)
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)
    
    autolabel(bars1)
    autolabel(bars2)
    autolabel(bars3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved per-class metrics plot to {save_path}")


def plot_roc_curves(y_true, y_probs, class_names, save_path):
    """Plot ROC curves for each class (one-vs-rest)"""
    from sklearn.preprocessing import label_binarize
    
    n_classes = len(class_names)
    
    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    # Compute ROC curve for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc[i] = roc_auc_score(y_true_bin[:, i], y_probs[:, i])
    
    # Plot
    plt.figure(figsize=(12, 10))
    colors = cycle(['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c'])
    
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'{class_names[i]} (AUC = {roc_auc[i]:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    plt.title('ROC Curves (One-vs-Rest)', fontsize=18, fontweight='bold', pad=20)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved ROC curves to {save_path}")


def plot_precision_recall_curves(y_true, y_probs, class_names, save_path):
    """Plot Precision-Recall curves for each class"""
    from sklearn.preprocessing import label_binarize
    
    n_classes = len(class_names)
    
    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    # Compute PR curve for each class
    precision = dict()
    recall = dict()
    avg_precision = dict()
    
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(y_true_bin[:, i], y_probs[:, i])
        avg_precision[i] = average_precision_score(y_true_bin[:, i], y_probs[:, i])
    
    # Plot
    plt.figure(figsize=(12, 10))
    colors = cycle(['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c'])
    
    for i, color in zip(range(n_classes), colors):
        plt.plot(recall[i], precision[i], color=color, lw=2,
                label=f'{class_names[i]} (AP = {avg_precision[i]:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=14, fontweight='bold')
    plt.ylabel('Precision', fontsize=14, fontweight='bold')
    plt.title('Precision-Recall Curves', fontsize=18, fontweight='bold', pad=20)
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved Precision-Recall curves to {save_path}")


def plot_loss_distribution(losses, save_path):
    """Plot distribution of per-sample losses"""
    plt.figure(figsize=(12, 7))
    
    plt.subplot(1, 2, 1)
    plt.hist(losses, bins=50, color='#3498db', alpha=0.7, edgecolor='black')
    plt.xlabel('Loss', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency', fontsize=12, fontweight='bold')
    plt.title('Loss Distribution', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.boxplot(losses, vert=True)
    plt.ylabel('Loss', fontsize=12, fontweight='bold')
    plt.title('Loss Box Plot', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved loss distribution to {save_path}")


def save_predictions_csv(y_true, y_pred, y_probs, losses, class_names, save_path):
    """Save per-sample predictions to CSV"""
    import csv
    
    with open(save_path, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Header
        header = ['Sample_ID', 'True_Label', 'Predicted_Label', 'Correct', 'Loss']
        header += [f'Prob_{class_name}' for class_name in class_names]
        header += ['Max_Prob', 'Confidence']
        writer.writerow(header)
        
        # Data rows
        for i in range(len(y_true)):
            row = [
                i,
                class_names[y_true[i]],
                class_names[y_pred[i]],
                y_true[i] == y_pred[i],
                f'{losses[i]:.4f}'
            ]
            row += [f'{prob:.4f}' for prob in y_probs[i]]
            row += [f'{y_probs[i].max():.4f}', f'{y_probs[i, y_pred[i]]:.4f}']
            writer.writerow(row)
    
    print(f"✓ Saved predictions to {save_path}")


def print_metrics_summary(metrics, losses):
    """Print comprehensive metrics summary"""
    print("\n" + "="*80)
    print("EVALUATION METRICS SUMMARY")
    print("="*80)
    
    print("\n--- Overall Metrics ---")
    print(f"Accuracy:           {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Balanced Accuracy:  {metrics['balanced_accuracy']:.4f}")
    print(f"Cohen's Kappa:      {metrics['cohen_kappa']:.4f}")
    print(f"Matthews Corr Coef: {metrics['matthews_corrcoef']:.4f}")
    
    print("\n--- Weighted Metrics (for imbalanced data) ---")
    print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
    print(f"Recall (weighted):    {metrics['recall_weighted']:.4f}")
    print(f"F1-Score (weighted):  {metrics['f1_weighted']:.4f}")
    
    print("\n--- Macro Metrics (equal weight per class) ---")
    print(f"Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"Recall (macro):    {metrics['recall_macro']:.4f}")
    print(f"F1-Score (macro):  {metrics['f1_macro']:.4f}")
    
    print("\n--- Micro Metrics (aggregate) ---")
    print(f"Precision (micro): {metrics['precision_micro']:.4f}")
    print(f"Recall (micro):    {metrics['recall_micro']:.4f}")
    print(f"F1-Score (micro):  {metrics['f1_micro']:.4f}")
    
    if 'roc_auc' in metrics and metrics['roc_auc'] is not None:
        print("\n--- ROC AUC ---")
        if 'roc_auc_ovr' in metrics:
            print(f"ROC AUC (OvR): {metrics['roc_auc_ovr']:.4f}")
            print(f"ROC AUC (OvO): {metrics['roc_auc_ovo']:.4f}")
        else:
            print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    
    print("\n--- Loss Statistics ---")
    print(f"Mean Loss:   {np.mean(losses):.4f}")
    print(f"Median Loss: {np.median(losses):.4f}")
    print(f"Std Loss:    {np.std(losses):.4f}")
    print(f"Min Loss:    {np.min(losses):.4f}")
    print(f"Max Loss:    {np.max(losses):.4f}")
    
    print("\n--- Per-Class Metrics ---")
    for class_name, class_metrics in metrics['per_class'].items():
        print(f"\n{class_name}:")
        print(f"  Precision: {class_metrics['precision']:.4f}")
        print(f"  Recall:    {class_metrics['recall']:.4f}")
        print(f"  F1-Score:  {class_metrics['f1_score']:.4f}")
    
    print("\n" + "="*80 + "\n")


def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"✓ Output directory: {args.output_dir}")
    
    # Setup device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*80}")
    print(f"DEVICE INFORMATION")
    print(f"{'='*80}")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"{'='*80}\n")
    
    # Load configuration
    print(f"{'='*80}")
    print(f"LOADING MODEL CONFIGURATION")
    print(f"{'='*80}")
    config = load_config(args.checkpoint, args.config)
    idx_to_class = load_class_indices(args.checkpoint, args.class_indices)
    print(f"{'='*80}\n")
    
    # Load data
    print(f"{'='*80}")
    print(f"LOADING DATASET")
    print(f"{'='*80}")
    data_loader, class_names, class_to_idx = get_data_loader(
        args.data_path,
        args.batch_size,
        args.img_size,
        args.num_workers
    )
    print(f"{'='*80}\n")
    
    # Verify class names match
    num_classes = len(class_names)
    if idx_to_class is not None:
        loaded_class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
        if loaded_class_names != class_names:
            print(f"⚠ Warning: Class name mismatch!")
            print(f"  Checkpoint classes: {loaded_class_names}")
            print(f"  Dataset classes: {class_names}")
    
    # Create model
    print(f"{'='*80}")
    print(f"CREATING MODEL")
    print(f"{'='*80}")
    model = get_model(config, num_classes)
    
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
        print("✓ Using channels_last memory format")
    
    model = model.to(device)
    
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {config.get('model', 'tiny').upper()}")
    print(f"Architecture: {config.get('architecture', 'three_way')}")
    print(f"Parameters: {n_parameters / 1e6:.2f}M")
    print(f"{'='*80}\n")
    
    # Load checkpoint
    print(f"{'='*80}")
    print(f"LOADING CHECKPOINT")
    print(f"{'='*80}")
    print(f"Checkpoint: {args.checkpoint}")
    
    try:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✓ Model weights loaded successfully")
        
        if 'epoch' in checkpoint:
            print(f"  Trained epochs: {checkpoint['epoch'] + 1}")
        if 'best_acc' in checkpoint:
            print(f"  Best training accuracy: {checkpoint['best_acc']:.4f}")
    except Exception as e:
        print(f"✗ Error loading checkpoint: {e}")
        raise
    
    print(f"{'='*80}\n")
    
    # Evaluate model
    print(f"{'='*80}")
    print(f"EVALUATING MODEL")
    print(f"{'='*80}")
    
    start_time = datetime.now()
    y_pred, y_true, y_probs, losses = evaluate_model(model, data_loader, device, args)
    eval_time = (datetime.now() - start_time).total_seconds()
    
    print(f"\n✓ Evaluation completed in {eval_time:.1f}s ({eval_time/60:.1f}min)")
    print(f"{'='*80}\n")
    
    # Calculate metrics
    print(f"{'='*80}")
    print(f"CALCULATING METRICS")
    print(f"{'='*80}")
    
    metrics = calculate_metrics(y_true, y_pred, y_probs, class_names)
    
    # Print summary
    print_metrics_summary(metrics, losses)
    
    # Save metrics to JSON
    metrics_path = os.path.join(args.output_dir, 'evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"✓ Saved metrics to {metrics_path}")
    
    # Save loss statistics
    loss_stats = {
        'mean': float(np.mean(losses)),
        'median': float(np.median(losses)),
        'std': float(np.std(losses)),
        'min': float(np.min(losses)),
        'max': float(np.max(losses)),
        'q25': float(np.percentile(losses, 25)),
        'q75': float(np.percentile(losses, 75))
    }
    
    loss_stats_path = os.path.join(args.output_dir, 'loss_statistics.json')
    with open(loss_stats_path, 'w') as f:
        json.dump(loss_stats, f, indent=4)
    print(f"✓ Saved loss statistics to {loss_stats_path}")
    
    # Generate plots
    print(f"\n{'='*80}")
    print(f"GENERATING VISUALIZATION PLOTS")
    print(f"{'='*80}")
    
    # 1. Confusion Matrix
    cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(y_true, y_pred, class_names, cm_path)
    
    # 2. Normalized Confusion Matrix
    cm_norm_path = os.path.join(args.output_dir, 'confusion_matrix_normalized.png')
    plot_normalized_confusion_matrix(y_true, y_pred, class_names, cm_norm_path)
    
    # 3. Per-class metrics bar plot
    per_class_path = os.path.join(args.output_dir, 'per_class_metrics.png')
    plot_per_class_metrics(metrics, class_names, per_class_path)
    
    # 4. ROC curves (if multi-class)
    if len(class_names) >= 2:
        try:
            roc_path = os.path.join(args.output_dir, 'roc_curves.png')
            plot_roc_curves(y_true, y_probs, class_names, roc_path)
        except Exception as e:
            print(f"⚠ Warning: Could not plot ROC curves: {e}")
    
    # 5. Precision-Recall curves
    if len(class_names) >= 2:
        try:
            pr_path = os.path.join(args.output_dir, 'precision_recall_curves.png')
            plot_precision_recall_curves(y_true, y_probs, class_names, pr_path)
        except Exception as e:
            print(f"⚠ Warning: Could not plot PR curves: {e}")
    
    # 6. Loss distribution
    loss_dist_path = os.path.join(args.output_dir, 'loss_distribution.png')
    plot_loss_distribution(losses, loss_dist_path)
    
    print(f"{'='*80}\n")
    
    # Save predictions CSV (optional)
    if args.save_predictions:
        print(f"{'='*80}")
        print(f"SAVING PER-SAMPLE PREDICTIONS")
        print(f"{'='*80}")
        
        pred_path = os.path.join(args.output_dir, 'predictions.csv')
        save_predictions_csv(y_true, y_pred, y_probs, losses, class_names, pred_path)
        
        print(f"{'='*80}\n")
    
    # Generate classification report
    print(f"{'='*80}")
    print(f"DETAILED CLASSIFICATION REPORT")
    print(f"{'='*80}\n")
    
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)
    
    # Save classification report
    report_path = os.path.join(args.output_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write("DETAILED CLASSIFICATION REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(report)
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("OVERALL METRICS\n")
        f.write("=" * 80 + "\n")
        f.write(f"Accuracy:           {metrics['accuracy']:.4f}\n")
        f.write(f"Balanced Accuracy:  {metrics['balanced_accuracy']:.4f}\n")
        f.write(f"Cohen's Kappa:      {metrics['cohen_kappa']:.4f}\n")
        f.write(f"Matthews Corr Coef: {metrics['matthews_corrcoef']:.4f}\n")
    
    print(f"✓ Saved classification report to {report_path}")
    print(f"{'='*80}\n")
    
    # Summary
    print(f"{'='*80}")
    print(f"EVALUATION COMPLETED SUCCESSFULLY")
    print(f"{'='*80}")
    print(f"\nResults saved to: {args.output_dir}")
    print(f"\nGenerated files:")
    print(f"  ✓ evaluation_metrics.json")
    print(f"  ✓ loss_statistics.json")
    print(f"  ✓ classification_report.txt")
    print(f"  ✓ confusion_matrix.png")
    print(f"  ✓ confusion_matrix_normalized.png")
    print(f"  ✓ per_class_metrics.png")
    print(f"  ✓ roc_curves.png")
    print(f"  ✓ precision_recall_curves.png")
    print(f"  ✓ loss_distribution.png")
    if args.save_predictions:
        print(f"  ✓ predictions.csv")
    
    print(f"\nKey Results:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  F1-Score:  {metrics['f1_weighted']:.4f}")
    print(f"  Precision: {metrics['precision_weighted']:.4f}")
    print(f"  Recall:    {metrics['recall_weighted']:.4f}")
    print(f"  Mean Loss: {np.mean(losses):.4f}")
    
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()