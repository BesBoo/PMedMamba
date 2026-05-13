import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import numpy as np
from PIL import Image

# Auto-detect and import model file
def find_and_import_model():
    """Auto-detect PVMedMambaCNNGate.py in multiple locations"""
    
    search_paths = [
        '.',
        './models',
        '../',
        '/kaggle/input',
        '/kaggle/working',
    ]
    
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
        sys.exit(1)
    
    if found_path not in sys.path:
        sys.path.insert(0, found_path)
    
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

hybrid_vssm_t, hybrid_vssm_s, hybrid_vssm_b = find_and_import_model()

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


class NPZDataset(Dataset):
    """Custom Dataset for loading .npz files (e.g., MedMNIST)"""
    
    def __init__(self, npz_path, split='test', transform=None):
        self.transform = transform
        
        print(f"Loading NPZ file: {npz_path}")
        data = np.load(npz_path)
        
        available_keys = list(data.keys())
        print(f"Available keys in NPZ: {available_keys}")
        
        image_key = None
        label_key = None
        
        if split == 'test':
            if 'test_images' in data:
                image_key, label_key = 'test_images', 'test_labels'
            elif f'{split}_images' in data:
                image_key, label_key = f'{split}_images', f'{split}_labels'
        elif split == 'val':
            if 'val_images' in data:
                image_key, label_key = 'val_images', 'val_labels'
            elif 'valid_images' in data:
                image_key, label_key = 'valid_images', 'valid_labels'
        
        if image_key is None:
            if 'train_images' in data:
                print(f"⚠ '{split}' split not found, using 'train' split")
                image_key, label_key = 'train_images', 'train_labels'
            else:
                raise KeyError(f"Could not find image data. Available keys: {available_keys}")
        
        self.images = data[image_key]
        self.labels = data[label_key]
        
        if len(self.labels.shape) > 1:
            self.labels = self.labels.squeeze()
        
        print(f"✓ Loaded {len(self.images)} images from '{split}' split")
        print(f"  Image shape: {self.images.shape}")
        print(f"  Label shape: {self.labels.shape}")
        print(f"  Unique labels: {np.unique(self.labels)}")
        
        self.num_classes = len(np.unique(self.labels))
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = int(self.labels[idx])
        
        if len(image.shape) == 2:
            image = Image.fromarray(image).convert('RGB')
        elif image.shape[-1] == 1:
            image = Image.fromarray(image.squeeze()).convert('RGB')
        else:
            image = Image.fromarray(image).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Evaluate Hybrid VSSM Model')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (best_model.pth)')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config.json (auto-detect if None)')
    parser.add_argument('--class_indices', type=str, default=None,
                        help='Path to class_indices.json (auto-detect if None)')
    
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to test/validation dataset (folder or .npz file)')
    parser.add_argument('--data_format', type=str, default='auto',
                        choices=['auto', 'folder', 'npz'],
                        help='Dataset format (auto-detect by default)')
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'],
                        help='Which split to use from NPZ file')
    
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of dataloader workers')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Input image size')
    
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                        help='Directory to save evaluation results')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Save per-sample predictions to CSV')
    
    parser.add_argument('--use_amp', action='store_true', default=True,
                        help='Use automatic mixed precision')
    parser.add_argument('--channels_last', action='store_true', default=True,
                        help='Use channels_last memory format')
    
    return parser.parse_args()


def inspect_checkpoint(checkpoint_path):
    """
    IMPROVED: Inspect checkpoint to accurately detect architecture
    """
    print(f"\n{'='*80}")
    print("INSPECTING CHECKPOINT FOR ARCHITECTURE DETECTION")
    print(f"{'='*80}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    
    # Analyze state dict keys
    keys = list(state_dict.keys())
    print(f"Total parameters: {len(keys)}")
    
    # Sample some keys for debugging
    print(f"\nSample keys from checkpoint:")
    for k in keys[:10]:
        print(f"  {k}")
    
    # Detect architecture based on layer structure
    # Check for different branch patterns
    has_conv_branch = any('conv_branch' in k for k in keys)
    has_pssm_branch = any('pssm_branch' in k for k in keys)
    has_gated_branch = any('gated_branch' in k for k in keys)
    has_ln_conv = any('ln_conv' in k for k in keys)
    has_ln_pssm = any('ln_pssm' in k for k in keys)
    
    print(f"\nDetected components:")
    print(f"  Conv Branch:   {has_conv_branch}")
    print(f"  PSSM Branch:   {has_pssm_branch}")
    print(f"  Gated Branch:  {has_gated_branch}")
    print(f"  LN Conv:       {has_ln_conv}")
    print(f"  LN PSSM:       {has_ln_pssm}")
    
    # Determine architecture type
    if has_conv_branch and has_pssm_branch and has_gated_branch:
        architecture = 'three_way'
        print(f"\n✓ Detected architecture: THREE_WAY (Conv || PSSM-A || GatedCNN)")
    elif has_pssm_branch and has_gated_branch and not has_conv_branch:
        architecture = 'two_way_pssm_gated'
        print(f"\n✓ Detected architecture: TWO_WAY_PSSM_GATED (PSSM-A || GatedCNN)")
    elif has_conv_branch and has_gated_branch and not has_pssm_branch:
        architecture = 'two_way_conv_gated'
        print(f"\n✓ Detected architecture: TWO_WAY_CONV_GATED (Conv || GatedCNN)")
    elif has_conv_branch and has_pssm_branch and has_gated_branch:
        architecture = 'sequential'
        print(f"\n✓ Detected architecture: SEQUENTIAL (Conv -> PSSM-A -> GatedCNN)")
    else:
        print(f"\n⚠ WARNING: Could not clearly detect architecture!")
        print(f"  Defaulting to 'three_way', but this may cause issues")
        architecture = 'three_way'
    
    # Detect number of segments from segment_ssms
    segment_keys = [k for k in keys if 'segment_ssms' in k]
    if segment_keys:
        segment_indices = []
        for k in segment_keys:
            if 'segment_ssms.' in k:
                try:
                    idx = int(k.split('segment_ssms.')[1].split('.')[0])
                    segment_indices.append(idx)
                except:
                    pass
        if segment_indices:
            num_segments = max(segment_indices) + 1
            print(f"  Number of segments: {num_segments}")
        else:
            num_segments = 4
            print(f"  Number of segments: {num_segments} (default)")
    else:
        num_segments = 4
        print(f"  Number of segments: {num_segments} (not found, using default)")
    
    # Detect model size by checking first layer dimensions
    first_layer_keys = [k for k in keys if 'layers.0.blocks.0' in k and 'weight' in k]
    if first_layer_keys:
        first_weight = state_dict[first_layer_keys[0]]
        dim = first_weight.shape[0]
        if dim <= 100:
            model_size = 'tiny'
        elif dim <= 200:
            model_size = 'small'
        else:
            model_size = 'base'
        print(f"  Model size: {model_size} (based on dim={dim})")
    else:
        model_size = 'tiny'
        print(f"  Model size: {model_size} (default)")
    
    # Check for saved config in checkpoint
    if 'config' in checkpoint:
        saved_config = checkpoint['config']
        print(f"\n✓ Found saved config in checkpoint:")
        for k, v in saved_config.items():
            print(f"    {k}: {v}")
        print(f"{'='*80}\n")
        return saved_config
    
    # Build detected config
    detected_config = {
        'model': model_size,
        'architecture': architecture,
        'num_segments': num_segments,
        'segment_overlap': 0.25,
        'd_state': 16,
        'drop_path_rate': 0.1,
        'gated_kernel_size': 7,
        'gated_expansion': 2.0,
    }
    
    print(f"\nDetected config:")
    for k, v in detected_config.items():
        print(f"  {k}: {v}")
    print(f"{'='*80}\n")
    
    return detected_config


def load_config(checkpoint_path, config_path=None):
    """Load or detect training configuration"""
    checkpoint_dir = os.path.dirname(checkpoint_path)
    
    # Try to load config.json first
    if config_path is None:
        config_path = os.path.join(checkpoint_dir, 'config.json')
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"✓ Loaded config from {config_path}")
        return config
    else:
        print(f"⚠ Config file not found at {config_path}")
        print(f"  Inspecting checkpoint to detect architecture...")
        return inspect_checkpoint(checkpoint_path)


def load_class_indices(checkpoint_path, class_indices_path=None):
    """Load class indices mapping"""
    checkpoint_dir = os.path.dirname(checkpoint_path)
    
    if class_indices_path is None:
        class_indices_path = os.path.join(checkpoint_dir, 'class_indices.json')
    
    if os.path.exists(class_indices_path):
        with open(class_indices_path, 'r') as f:
            idx_to_class = json.load(f)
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
    architecture = config.get('architecture', 'three_way')
    
    print(f"\n{'='*80}")
    print("CREATING MODEL")
    print(f"{'='*80}")
    print(f"  Model type: {model_type}")
    print(f"  Architecture: {architecture}")
    print(f"  Num classes: {num_classes}")
    print(f"  Num segments: {config.get('num_segments', 4)}")
    print(f"  Segment overlap: {config.get('segment_overlap', 0.25)}")
    print(f"  D-state: {config.get('d_state', 16)}")
    print(f"  Gated kernel: {config.get('gated_kernel_size', 7)}")
    print(f"  Gated expansion: {config.get('gated_expansion', 2.0)}")
    
    model = model_dict[model_type](
        num_classes=num_classes,
        architecture=architecture,
        num_segments=config.get('num_segments', 4),
        segment_overlap=config.get('segment_overlap', 0.25),
        d_state=config.get('d_state', 16),
        drop_path_rate=config.get('drop_path_rate', 0.1),
        use_checkpoint=False,
        gated_kernel_size=config.get('gated_kernel_size', 7),
        gated_expansion=config.get('gated_expansion', 2.0),
    )
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    print(f"{'='*80}\n")
    
    return model


def get_data_loader(data_path, batch_size, img_size, num_workers, data_format='auto', split='test'):
    """Create data loader for evaluation"""
    
    if data_format == 'auto':
        if data_path.endswith('.npz'):
            data_format = 'npz'
        elif os.path.isdir(data_path):
            data_format = 'folder'
        else:
            raise ValueError(f"Cannot auto-detect format for: {data_path}")
    
    print(f"✓ Detected format: {data_format}")
    
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    if data_format == 'npz':
        dataset = NPZDataset(data_path, split=split, transform=transform)
        num_classes = dataset.num_classes
        class_names = [f"Class_{i}" for i in range(num_classes)]
        class_to_idx = {name: i for i, name in enumerate(class_names)}
        
    else:
        potential_test_dir = os.path.join(data_path, 'test')
        potential_val_dir = os.path.join(data_path, 'val')
        
        if os.path.exists(potential_test_dir):
            eval_dir = potential_test_dir
        elif os.path.exists(potential_val_dir):
            eval_dir = potential_val_dir
        else:
            eval_dir = data_path
        
        dataset = datasets.ImageFolder(eval_dir, transform=transform)
        class_names = dataset.classes
        class_to_idx = dataset.class_to_idx
        
        print(f"✓ Loaded {len(dataset)} images")
        print(f"✓ Classes: {class_names}")
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
    )
    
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
        
        if args.use_amp:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                losses = criterion(outputs, labels)
        else:
            outputs = model(images)
            losses = criterion(outputs, labels)
        
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        all_losses.extend(losses.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs), np.array(all_losses)


def calculate_metrics(y_true, y_pred, y_probs, class_names):
    """Calculate comprehensive metrics"""
    
    metrics = {}
    
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['balanced_accuracy'] = float(balanced_accuracy_score(y_true, y_pred))
    
    metrics['precision_weighted'] = float(precision_score(y_true, y_pred, average='weighted', zero_division=0))
    metrics['recall_weighted'] = float(recall_score(y_true, y_pred, average='weighted', zero_division=0))
    metrics['f1_weighted'] = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
    
    metrics['precision_macro'] = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['f1_macro'] = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    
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
    
    metrics['cohen_kappa'] = float(cohen_kappa_score(y_true, y_pred))
    metrics['matthews_corrcoef'] = float(matthews_corrcoef(y_true, y_pred))
    
    num_classes = len(class_names)
    try:
        if num_classes == 2:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_probs[:, 1]))
            metrics['average_precision'] = float(average_precision_score(y_true, y_probs[:, 1]))
        else:
            metrics['roc_auc_ovr'] = float(roc_auc_score(y_true, y_probs, multi_class='ovr', average='weighted'))
            metrics['roc_auc_ovo'] = float(roc_auc_score(y_true, y_probs, multi_class='ovo', average='weighted'))
    except Exception as e:
        print(f"⚠ Warning: Could not calculate ROC AUC: {e}")
        metrics['roc_auc'] = None
    
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved confusion matrix to {save_path}")


def plot_per_class_metrics(metrics, class_names, save_path):
    """Plot per-class metrics"""
    per_class = metrics['per_class']
    
    classes = list(per_class.keys())
    precision = [per_class[c]['precision'] for c in classes]
    recall = [per_class[c]['recall'] for c in classes]
    f1 = [per_class[c]['f1_score'] for c in classes]
    
    x = np.arange(len(classes))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
    ax.bar(x, recall, width, label='Recall', alpha=0.8)
    ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Score')
    ax.set_title('Per-Class Metrics')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved per-class metrics to {save_path}")


def print_metrics_summary(metrics, losses):
    """Print metrics summary"""
    print("\n" + "="*80)
    print("EVALUATION METRICS")
    print("="*80)
    
    print(f"\nAccuracy:          {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"F1-Score (macro):  {metrics['f1_macro']:.4f}")
    print(f"F1-Score (weighted): {metrics['f1_weighted']:.4f}")
    
    print(f"\nMean Loss: {np.mean(losses):.4f}")
    
    print("\n" + "="*80 + "\n")


def main():
    args = parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load config with improved architecture detection
    config = load_config(args.checkpoint, args.config)
    idx_to_class = load_class_indices(args.checkpoint, args.class_indices)
    
    # Load data
    data_loader, class_names, class_to_idx = get_data_loader(
        args.data_path,
        args.batch_size,
        args.img_size,
        args.num_workers,
        args.data_format,
        args.split
    )
    
    # Create model with detected architecture
    num_classes = len(class_names)
    model = get_model(config, num_classes)
    
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    
    model = model.to(device)
    
    # Load checkpoint with proper error handling
    print(f"{'='*80}")
    print("LOADING CHECKPOINT")
    print(f"{'='*80}")
    
    try:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        missing_keys, unexpected_keys = model.load_state_dict(
            checkpoint['model_state_dict'], 
            strict=False
        )
        
        if len(missing_keys) == 0 and len(unexpected_keys) == 0:
            print("✓ Model weights loaded successfully (perfect match)")
        else:
            print("⚠ Model weights loaded with mismatches:")
            if len(missing_keys) > 0:
                print(f"  Missing keys: {len(missing_keys)}")
                if len(missing_keys) <= 10:
                    for k in missing_keys:
                        print(f"    - {k}")
            if len(unexpected_keys) > 0:
                print(f"  Unexpected keys: {len(unexpected_keys)}")
                if len(unexpected_keys) <= 10:
                    for k in unexpected_keys:
                        print(f"    + {k}")
        
        # Check if critical components are loaded
        loaded_params = sum(p.numel() for p in model.parameters())
        print(f"  Loaded parameters: {loaded_params:,}")
        
    except Exception as e:
        print(f"✗ Error loading checkpoint: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print(f"{'='*80}\n")
    
    # Evaluate
    y_pred, y_true, y_probs, losses = evaluate_model(model, data_loader, device, args)
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred, y_probs, class_names)
    
    # Print summary
    print_metrics_summary(metrics, losses)
    
    # Save results
    metrics_path = os.path.join(args.output_dir, 'evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)