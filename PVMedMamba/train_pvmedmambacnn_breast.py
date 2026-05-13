import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms, datasets
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm
import numpy as np

# Import hybrid models
from PVMedMambaCNNGate import (
    hybrid_vssm_t,
    hybrid_vssm_s,
    hybrid_vssm_b
)

from custom_data_handler_hybrid import get_medical_data_loaders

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
    matthews_corrcoef
)
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import shutil


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train Hybrid VSSM (MedMamba + PVMamba + Gated CNN)')
    
    # Model configuration
    parser.add_argument('--model', type=str, default='tiny', choices=['tiny', 'small', 'base'],
                        help='Model size: tiny, small, or base')
    parser.add_argument('--num_classes', type=int, default=None,
                        help='Number of classes (auto-detect if None)')
    parser.add_argument('--architecture', type=str, default='three_way',
                        choices=['three_way', 'two_way_pssm_gated', 'two_way_conv_gated', 'sequential'],
                        help='Hybrid architecture type')
    
    # PSSM-A parameters
    parser.add_argument('--num_segments', type=int, default=4,
                        help='Number of segments for PSSM-A')
    parser.add_argument('--segment_overlap', type=float, default=0.25,
                        help='Overlap ratio between segments (0.0-0.5)')
    parser.add_argument('--d_state', type=int, default=16,
                        help='SSM state dimension')
    
    # Gated CNN parameters
    parser.add_argument('--gated_kernel_size', type=int, default=7,
                        help='Kernel size for Gated CNN')
    parser.add_argument('--gated_expansion', type=float, default=2.0,
                        help='Expansion ratio for Gated CNN FFN')
    
    # Data configuration
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to dataset root directory (will auto-split if needed)')
    parser.add_argument('--val_split', type=float, default=0.2,
                        help='Validation split ratio (if train/val not provided)')
    parser.add_argument('--stratify', action='store_true', default=True,
                        help='Use stratified split for train/val')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--num_workers', type=int, default=4,  
                        help='Number of dataloader workers')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Input image size')
    
    # Training configuration
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Initial learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-6,
                        help='Minimum learning rate for cosine scheduler')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='Number of warmup epochs')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='Weight decay')
    parser.add_argument('--drop_path_rate', type=float, default=0.1,
                        help='Drop path rate')
    parser.add_argument('--scheduler', type=str, default='cosine', choices=['cosine', 'step'],
                        help='Learning rate scheduler')
    
    # Optimization
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['adam', 'adamw', 'sgd'],
                        help='Optimizer type')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='Momentum for SGD')
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                        help='Label smoothing')
    
    # Checkpointing
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--save_freq', type=int, default=10,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--keep_last_n', type=int, default=3,
                        help='Keep only last N epoch checkpoints (0=keep all)')
    
    # Performance optimizations
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--use_amp', action='store_true', default=True,
                        help='Use automatic mixed precision training')
    parser.add_argument('--use_checkpoint', action='store_true',
                        help='Use gradient checkpointing to save memory')
    parser.add_argument('--compile_model', action='store_true',
                        help='Compile model with torch.compile (PyTorch 2.0+)')
    parser.add_argument('--channels_last', action='store_true', default=True,
                        help='Use channels_last memory format')
    
    # Performance flags
    parser.add_argument('--tf32', action='store_true', default=True,
                        help='Use TF32 on Ampere GPUs (A100, RTX 30xx+)')
    parser.add_argument('--cudnn_benchmark', action='store_true', default=True,
                        help='Enable cudnn.benchmark for faster training')
    parser.add_argument('--pin_memory', action='store_true', default=True,
                        help='Pin memory for faster data transfer')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help='Gradient accumulation steps')
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = False  
    torch.backends.cudnn.benchmark = True  


def setup_optimizations(args):
    """Setup PyTorch optimizations for faster training"""
    print("\n" + "="*80)
    print("SETTING UP PERFORMANCE OPTIMIZATIONS")
    print("="*80)
    
    if args.tf32 and torch.cuda.is_available():
        if torch.cuda.get_device_capability()[0] >= 8:  
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("✓ TF32 enabled for faster training on Ampere GPU")
        else:
            print("⚠ TF32 not available on this GPU (requires Ampere or newer)")
    
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        print("✓ cuDNN benchmark enabled")
    
    torch.set_float32_matmul_precision('high')
    print("✓ Matrix multiplication precision set to 'high'")
    
    print("="*80 + "\n")


def prepare_dataset_split(data_path, val_split=0.2, stratify=True, seed=42):
    """
    Prepare train/val split from a flat class-based directory structure.
    
    Expected input:
    data_path/
    ├── COVID/
    ├── NORMAL/
    └── PNEUMONIA/
    
    Creates:
    /kaggle/working/dataset_split/
    ├── train/
    │   ├── COVID/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── val/
        ├── COVID/
        ├── NORMAL/
        └── PNEUMONIA/
    """
    data_path = Path(data_path)
    
    # Check if train/val already exist
    train_dir = data_path / "train"
    val_dir = data_path / "val"
    
    if train_dir.exists() and val_dir.exists():
        print(f"✓ Found existing train/val split at {data_path}")
        return str(data_path)
    
    # Get all class folders
    class_folders = [d for d in data_path.iterdir() 
                     if d.is_dir() and not d.name.startswith('.')]
    
    if not class_folders:
        raise ValueError(f"No class folders found in {data_path}")
    
    print(f"\n{'='*80}")
    print(f"AUTO TRAIN/VAL SPLIT")
    print(f"{'='*80}")
    print(f"Source: {data_path}")
    print(f"Found classes: {[d.name for d in class_folders]}")
    print(f"Val split: {val_split:.1%}")
    print(f"Stratified: {stratify}")
    
    # Create split directory in writable location
    if '/kaggle/input/' in str(data_path):
        split_dir = Path('/kaggle/working/dataset_split')
        print(f"✓ Detected Kaggle environment - using /kaggle/working/")
    else:
        split_dir = data_path.parent / f"{data_path.name}_split"
    
    train_dir = split_dir / "train"
    val_dir = split_dir / "val"
    
    # Remove old split if exists
    if split_dir.exists():
        print(f"⚠ Removing existing split directory: {split_dir}")
        shutil.rmtree(split_dir)
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Created split directory: {split_dir}")
    
    # Split each class
    np.random.seed(seed)
    total_train = 0
    total_val = 0
    
    for class_folder in class_folders:
        class_name = class_folder.name
        
        # Get all images in class
        image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(class_folder.glob(ext)))
        
        if not image_files:
            print(f"⚠ No images found in {class_name}, skipping...")
            continue
        
        print(f"\nProcessing class: {class_name}")
        print(f"  Found {len(image_files)} images")
        
        # Create class folders in train/val
        (train_dir / class_name).mkdir(exist_ok=True)
        (val_dir / class_name).mkdir(exist_ok=True)
        
        # Split files
        if stratify and len(image_files) > 1:
            labels = [0] * len(image_files)
            train_files, val_files = train_test_split(
                image_files, 
                test_size=val_split, 
                random_state=seed,
                stratify=labels
            )
        else:
            n_val = max(1, int(len(image_files) * val_split))
            indices = np.random.permutation(len(image_files))
            val_indices = indices[:n_val]
            train_indices = indices[n_val:]
            train_files = [image_files[i] for i in train_indices]
            val_files = [image_files[i] for i in val_indices]
        
        # Copy files (FIXED: Always use copy, not symlink)
        print(f"  Copying {len(train_files)} files to train...")
        for img_file in train_files:
            dst = train_dir / class_name / img_file.name
            try:
                shutil.copy2(img_file, dst)
            except Exception as e:
                print(f"    ✗ Error copying {img_file.name}: {e}")
                continue
        
        print(f"  Copying {len(val_files)} files to val...")
        for img_file in val_files:
            dst = val_dir / class_name / img_file.name
            try:
                shutil.copy2(img_file, dst)
            except Exception as e:
                print(f"    ✗ Error copying {img_file.name}: {e}")
                continue
        
        # Verify files were copied
        actual_train = len(list((train_dir / class_name).glob('*')))
        actual_val = len(list((val_dir / class_name).glob('*')))
        
        total_train += actual_train
        total_val += actual_val
        
        print(f"  ✓ {class_name}: {actual_train} train, {actual_val} val")
    
    print(f"\n{'='*80}")
    print(f"Split Summary:")
    print(f"  Total train: {total_train}")
    print(f"  Total val: {total_val}")
    print(f"  Save location: {split_dir}")
    
    # Verify split is not empty
    if total_train == 0 or total_val == 0:
        raise ValueError(
            f"Dataset split failed! Train={total_train}, Val={total_val}\n"
            f"Check if images exist in source: {data_path}"
        )
    
    print(f"{'='*80}\n")
    
    return str(split_dir)


def get_model(args):
    """Create model based on arguments"""
    model_dict = {
        'tiny': hybrid_vssm_t,
        'small': hybrid_vssm_s,
        'base': hybrid_vssm_b
    }
    
    model = model_dict[args.model](
        num_classes=args.num_classes,
        architecture=args.architecture,
        num_segments=args.num_segments,
        segment_overlap=args.segment_overlap,
        d_state=args.d_state,
        drop_path_rate=args.drop_path_rate,
        use_checkpoint=args.use_checkpoint,
        gated_kernel_size=args.gated_kernel_size,
        gated_expansion=args.gated_expansion,
    )
    
    return model


def get_optimizer(model, args):
    """Create optimizer"""
    if args.optimizer == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    elif args.optimizer == 'adamw':
        try:
            optimizer = optim.AdamW(
                model.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay,
                fused=True  
            )
            print("✓ Using fused AdamW optimizer")
        except:
            optimizer = optim.AdamW(
                model.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay
            )
            print("⚠ Fused AdamW not available, using standard AdamW")
    elif args.optimizer == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")
    
    return optimizer


def get_scheduler(optimizer, args, train_loader):
    """Create learning rate scheduler"""
    num_steps = len(train_loader) * args.epochs
    warmup_steps = len(train_loader) * args.warmup_epochs
    
    if args.scheduler == 'cosine':
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(max(1, num_steps - warmup_steps))
            return max(args.min_lr / args.lr, 0.5 * (1.0 + np.cos(np.pi * progress)))
        
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    elif args.scheduler == 'step':
        scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
    else:
        raise ValueError(f"Unknown scheduler: {args.scheduler}")
    
    return scheduler


def train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device, epoch, args, scaler=None):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    running_corrects = 0
    
    train_bar = tqdm(
        train_loader, 
        desc=f'Epoch {epoch+1}/{args.epochs} [Train]', 
        file=sys.stdout,
        dynamic_ncols=True,
        mininterval=1.0  
    )
    
    accumulation_counter = 0
    
    for batch_idx, (images, labels) in enumerate(train_bar):
        if args.channels_last:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        if accumulation_counter == 0:
            optimizer.zero_grad(set_to_none=True)
        
        if args.use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss = loss / args.gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            accumulation_counter += 1
            if accumulation_counter == args.gradient_accumulation_steps:
                scaler.step(optimizer)
                scaler.update()
                accumulation_counter = 0
                
                if args.scheduler == 'cosine':
                    scheduler.step()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss = loss / args.gradient_accumulation_steps
            loss.backward()
            
            accumulation_counter += 1
            if accumulation_counter == args.gradient_accumulation_steps:
                optimizer.step()
                accumulation_counter = 0
                
                if args.scheduler == 'cosine':
                    scheduler.step()
        
        _, preds = torch.max(outputs, 1)
        running_loss += (loss.item() * args.gradient_accumulation_steps) * images.size(0)
        running_corrects += torch.sum(preds == labels.data)
        
        if batch_idx % 5 == 0:
            train_bar.set_postfix({
                'loss': f'{loss.item() * args.gradient_accumulation_steps:.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.6f}'
            })
    
    if args.scheduler == 'step':
        scheduler.step()
    
    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = running_corrects.double() / len(train_loader.dataset)
    
    return epoch_loss, epoch_acc.item()


@torch.no_grad()
def validate(model, val_loader, criterion, device, epoch, args):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    
    val_bar = tqdm(
        val_loader, 
        desc=f'Epoch {epoch+1}/{args.epochs} [Val]', 
        file=sys.stdout,
        dynamic_ncols=True,
        mininterval=1.0
    )
    
    for batch_idx, (images, labels) in enumerate(val_bar):
        if args.channels_last:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        with torch.inference_mode():
            outputs = model(images)
            loss = criterion(outputs, labels)
        
        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * images.size(0)
        running_corrects += torch.sum(preds == labels.data)
        
        if batch_idx % 5 == 0:
            val_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    epoch_loss = running_loss / len(val_loader.dataset)
    epoch_acc = running_corrects.double() / len(val_loader.dataset)
    
    return epoch_loss, epoch_acc.item()


def save_checkpoint(model, optimizer, scheduler, epoch, best_acc, args, filename='checkpoint.pth', scaler=None):
    """Save checkpoint with all training state"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_acc': best_acc,
        'args': vars(args)
    }
    
    if scaler is not None:
        checkpoint['scaler_state_dict'] = scaler.state_dict()
    
    filepath = os.path.join(args.save_dir, filename)
    torch.save(checkpoint, filepath)
    print(f"✓ Checkpoint saved to {filepath}")
    
    return filepath


def load_checkpoint(model, optimizer, scheduler, args, scaler=None):
    """Load checkpoint with all training state"""
    print(f"\n{'='*80}")
    print(f"LOADING CHECKPOINT")
    print(f"{'='*80}")
    print(f"Path: {args.resume}")
    
    try:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        print("✓ Checkpoint loaded successfully")
    except Exception as e:
        print(f"✗ Error loading checkpoint: {e}")
        raise
    
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ Model state loaded")
    
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print("✓ Optimizer state loaded")
    
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    print("✓ Scheduler state loaded")
    
    if scaler is not None and 'scaler_state_dict' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        print("✓ AMP scaler state loaded")
    
    start_epoch = checkpoint['epoch'] + 1
    best_acc = checkpoint['best_acc']
    
    print(f"\nResume from:")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Best accuracy: {best_acc:.4f}")
    print(f"{'='*80}\n")
    
    return start_epoch, best_acc


def manage_epoch_checkpoints(save_dir, keep_last_n):
    """Keep only the last N epoch checkpoints"""
    if keep_last_n <= 0:
        return
    
    epoch_checkpoints = []
    for fname in os.listdir(save_dir):
        if fname.startswith('checkpoint_epoch_') and fname.endswith('.pth'):
            try:
                epoch_num = int(fname.replace('checkpoint_epoch_', '').replace('.pth', ''))
                epoch_checkpoints.append((epoch_num, os.path.join(save_dir, fname)))
            except:
                continue
    
    epoch_checkpoints.sort(key=lambda x: x[0])
    
    if len(epoch_checkpoints) > keep_last_n:
        to_remove = epoch_checkpoints[:-keep_last_n]
        for epoch_num, fpath in to_remove:
            try:
                os.remove(fpath)
                print(f"  Removed old checkpoint: epoch {epoch_num}")
            except:
                pass


@torch.no_grad()
def comprehensive_evaluation(model, val_loader, device, class_names, save_dir, args):
    """Perform comprehensive evaluation"""
    print("\n" + "="*80)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*80)
    
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    eval_bar = tqdm(val_loader, desc='Evaluating', file=sys.stdout)
    for images, labels in eval_bar:
        if args.channels_last:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = images.to(device, non_blocking=True)
        
        with torch.inference_mode():
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
        
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Basic metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision_weighted = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall_weighted = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    print(f"\nOverall Accuracy: {accuracy:.4f}")
    print(f"Weighted F1-Score: {f1_weighted:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved confusion matrix")
    
    # Save metrics
    metrics_dict = {
        'accuracy': float(accuracy),
        'precision_weighted': float(precision_weighted),
        'recall_weighted': float(recall_weighted),
        'f1_weighted': float(f1_weighted),
        'confusion_matrix': cm.tolist()
    }
    
    with open(os.path.join(save_dir, 'evaluation_metrics.json'), 'w') as f:
        json.dump(metrics_dict, f, indent=4)
    
    print(f"✓ Saved evaluation metrics")
    print("="*80 + "\n")
    
    return metrics_dict

def main():
    args = parse_args()
    
    setup_optimizations(args)
    set_seed(args.seed)
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # ============================================================
    # DATASET TYPE DETECTION AND PREPARATION
    # ============================================================
    data_path = args.data_path
    
    # Check if it's a .npz file (MedMNIST)
    if os.path.isfile(data_path) and data_path.lower().endswith('.npz'):
        print("\n" + "="*80)
        print("✓ DETECTED MedMNIST .NPZ DATASET")
        print("="*80)
        print(f"  File: {data_path}")
        print("  Train/Val splits are already included in the .npz file")
        print("  Skipping dataset splitting...")
        print("="*80 + "\n")
        # No split needed - MedMNIST already has train/val inside
    else:
        # ImageFolder structure - need to prepare train/val split
        print("\n" + "="*80)
        print("✓ DETECTED ImageFolder-STYLE DATASET")
        print("="*80)
        print(f"  Root: {data_path}")
        print("  Preparing train/val split...")
        print("="*80 + "\n")
        
        data_path = prepare_dataset_split(
            args.data_path, 
            val_split=args.val_split,
            stratify=args.stratify,
            seed=args.seed
        )
    
    # ============================================================
    # DEVICE SETUP
    # ============================================================
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*80}")
    print(f"DEVICE INFORMATION")
    print(f"{'='*80}")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"{'='*80}\n")
    
    # ============================================================
    # DATA LOADERS
    # ============================================================
    print("Loading datasets...")
    train_loader, val_loader, class_names = get_medical_data_loaders(
        data_path=data_path,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=True if args.num_workers > 0 else False,
        prefetch_factor=2 if args.num_workers > 0 else None
    )
    
    # ============================================================
    # AUTO-DETECT NUM_CLASSES
    # ============================================================
    if args.num_classes is None:
        args.num_classes = len(class_names)
        print(f"✓ Auto-detected num_classes: {args.num_classes}")
    
    # Save class indices
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    idx_to_class = {idx: name for idx, name in enumerate(class_names)}
    
    with open(os.path.join(args.save_dir, 'class_indices.json'), 'w') as f:
        json.dump(idx_to_class, f, indent=4)
    
    # Save configuration
    with open(os.path.join(args.save_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=4)
    
    print(f"\n{'='*80}")
    print(f"DATASET SUMMARY")
    print(f"{'='*80}")
    print(f"Classes: {class_names}")
    print(f"Number of classes: {len(class_names)}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Training batches per epoch: {len(train_loader)}")
    print(f"Validation batches per epoch: {len(val_loader)}")
    print(f"{'='*80}\n")
    
    # ============================================================
    # MODEL CREATION
    # ============================================================
    print(f"{'='*80}")
    print(f"MODEL CONFIGURATION")
    print(f"{'='*80}")
    print(f"Creating Hybrid VSSM model...")
    print(f"  Model size: {args.model.upper()}")
    print(f"  Architecture: {args.architecture}")
    print(f"  Number of classes: {args.num_classes}")
    print(f"  Image size: {args.img_size}x{args.img_size}")
    print(f"  Drop path rate: {args.drop_path_rate}")
    
    model = get_model(args)
    
    # Apply channels_last memory format
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
        print("✓ Using channels_last memory format")
    
    model = model.to(device)
    
    # Compile model (PyTorch 2.0+)
    if args.compile_model:
        try:
            print("Compiling model with torch.compile...")
            model = torch.compile(model, mode='max-autotune')
            print("✓ Model compiled successfully")
        except Exception as e:
            print(f"⚠ Warning: torch.compile failed: {e}")
    
    # Count parameters
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Number of trainable parameters: {n_parameters:,} ({n_parameters / 1e6:.2f}M)")
    print(f"{'='*80}\n")
    
    # ============================================================
    # OPTIMIZER, SCHEDULER, LOSS
    # ============================================================
    print(f"{'='*80}")
    print(f"TRAINING CONFIGURATION")
    print(f"{'='*80}")
    
    optimizer = get_optimizer(model, args)
    print(f"✓ Optimizer: {args.optimizer.upper()}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Weight decay: {args.weight_decay}")
    
    scheduler = get_scheduler(optimizer, args, train_loader)
    print(f"✓ Scheduler: {args.scheduler}")
    if args.scheduler == 'cosine':
        print(f"  Warmup epochs: {args.warmup_epochs}")
        print(f"  Min LR: {args.min_lr}")
    
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    print(f"✓ Loss function: CrossEntropyLoss (label_smoothing={args.label_smoothing})")
    
    scaler = torch.cuda.amp.GradScaler() if args.use_amp else None
    if args.use_amp:
        print("✓ Using automatic mixed precision (AMP)")
    
    if args.gradient_accumulation_steps > 1:
        print(f"✓ Gradient accumulation steps: {args.gradient_accumulation_steps}")
    
    print(f"{'='*80}\n")
    
    # ============================================================
    # RESUME FROM CHECKPOINT (OPTIONAL)
    # ============================================================
    start_epoch = 0
    best_acc = 0.0
    
    if args.resume:
        start_epoch, best_acc = load_checkpoint(model, optimizer, scheduler, args, scaler)
    
    # ============================================================
    # GPU WARMUP
    # ============================================================
    if torch.cuda.is_available():
        print(f"{'='*80}")
        print("GPU WARMUP")
        print(f"{'='*80}")
        print("Warming up GPU with dummy forward pass...")
        
        dummy_input = torch.randn(2, 3, args.img_size, args.img_size).to(device)
        if args.channels_last:
            dummy_input = dummy_input.to(memory_format=torch.channels_last)
        
        with torch.no_grad():
            _ = model(dummy_input)
        
        del dummy_input
        torch.cuda.empty_cache()
        print("✓ GPU warmed up successfully")
        print(f"{'='*80}\n")
    
    # ============================================================
    # TRAINING LOOP
    # ============================================================
    print(f"{'='*80}")
    print(f"STARTING TRAINING")
    print(f"{'='*80}")
    print(f"Total epochs: {args.epochs}")
    print(f"Starting from epoch: {start_epoch + 1}")
    print(f"Current best accuracy: {best_acc:.4f}")
    print(f"Save directory: {args.save_dir}")
    print(f"{'='*80}\n")
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start_time = datetime.now()
        
        # Train one epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, epoch, args, scaler
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device, epoch, args)
        
        # Calculate epoch time
        epoch_time = (datetime.now() - epoch_start_time).total_seconds()
        
        # Print epoch summary
        print(f"\n{'='*80}")
        print(f"EPOCH [{epoch+1}/{args.epochs}] SUMMARY")
        print(f"{'='*80}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} ({train_acc*100:.2f}%)")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f} ({val_acc*100:.2f}%)")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"Epoch Time: {epoch_time:.1f}s ({epoch_time/60:.2f}min)")
        
        # Save best model
        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
            save_checkpoint(model, optimizer, scheduler, epoch, best_acc, args, 
                          'best_model.pth', scaler)
            print(f"{'*'*80}")
            print(f"✓ NEW BEST MODEL SAVED! (Val Acc: {best_acc:.4f} / {best_acc*100:.2f}%)")
            print(f"{'*'*80}")
        
        # Save periodic checkpoint
        if (epoch + 1) % args.save_freq == 0:
            save_checkpoint(model, optimizer, scheduler, epoch, best_acc, args, 
                          f'checkpoint_epoch_{epoch+1}.pth', scaler)
            
            # Manage old checkpoints (keep only last N)
            if args.keep_last_n > 0:
                manage_epoch_checkpoints(args.save_dir, args.keep_last_n)
        
        print(f"{'='*80}\n")
    
    # ============================================================
    # SAVE FINAL MODEL
    # ============================================================
    print(f"{'='*80}")
    print("TRAINING COMPLETED")
    print(f"{'='*80}")
    
    save_checkpoint(model, optimizer, scheduler, args.epochs - 1, best_acc, args, 
                   'final_model.pth', scaler)
    print(f"✓ Final model saved")
    
    # ============================================================
    # COMPREHENSIVE EVALUATION
    # ============================================================
    print(f"\n{'='*80}")
    print("LOADING BEST MODEL FOR FINAL EVALUATION")
    print(f"{'='*80}")
    
    best_checkpoint_path = os.path.join(args.save_dir, 'best_model.pth')
    best_checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint['model_state_dict'])
    print(f"✓ Loaded best model from: {best_checkpoint_path}")
    print(f"  Best epoch: {best_checkpoint['epoch'] + 1}")
    print(f"  Best validation accuracy: {best_checkpoint['best_acc']:.4f}")
    print(f"{'='*80}\n")
    
    # Run comprehensive evaluation
    final_metrics = comprehensive_evaluation(
        model, val_loader, device, class_names, args.save_dir, args
    )
    
    # ============================================================
    # FINAL SUMMARY
    # ============================================================
    print(f"\n{'='*80}")
    print("TRAINING SUMMARY")
    print(f"{'='*80}")
    print(f"Total epochs trained: {args.epochs}")
    print(f"Best validation accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"Final evaluation accuracy: {final_metrics['accuracy']:.4f} ({final_metrics['accuracy']*100:.2f}%)")
    print(f"Final F1-Score (weighted): {final_metrics['f1_weighted']:.4f}")
    print(f"\nSaved files:")
    print(f"  Checkpoints: {args.save_dir}")
    print(f"  Best model: {os.path.join(args.save_dir, 'best_model.pth')}")
    print(f"  Final model: {os.path.join(args.save_dir, 'final_model.pth')}")
    print(f"  Configuration: {os.path.join(args.save_dir, 'config.json')}")
    print(f"  Class indices: {os.path.join(args.save_dir, 'class_indices.json')}")
    print(f"  Evaluation metrics: {os.path.join(args.save_dir, 'evaluation_metrics.json')}")
    print(f"  Confusion matrix: {os.path.join(args.save_dir, 'confusion_matrix.png')}")
    print(f"{'='*80}\n")
    
    print("✓ ALL DONE! Training and evaluation completed successfully!")


if __name__ == '__main__':
    main()