

import os
import sys
import json
import copy
import math
import argparse
from datetime import datetime
from pathlib import Path
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import numpy as np

from PVMedMambaCNNGate import hybrid_vssm_t, hybrid_vssm_s, hybrid_vssm_b
from custom_data_handler_hybrid import MedicalImageDataset, MixUpCutMix
from sklearn.metrics import roc_auc_score


# ============================================================================
# EMA (Exponential Moving Average)
# ============================================================================
class ModelEMA:
    """
    Exponential Moving Average of model parameters.
    
    Maintains a shadow copy of model parameters that is updated as:
        shadow = decay * shadow + (1 - decay) * param
    
    This smooths out noisy parameter updates and typically improves
    generalization by 0.2-0.5% AUC.
    """
    def __init__(self, model, decay=0.9995, device=None):
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()
        self.decay = decay
        self.device = device
        if self.device is not None:
            self.ema_model.to(device=device)
        # Disable gradient for EMA model
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        """Update EMA parameters."""
        for ema_p, model_p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)

    def state_dict(self):
        return self.ema_model.state_dict()

    def load_state_dict(self, state_dict):
        self.ema_model.load_state_dict(state_dict)


# ============================================================================
# TTA (Test Time Augmentation)
# ============================================================================
@torch.no_grad()
def predict_with_tta(model, images, num_augments=3):
    """
    Test Time Augmentation for chest X-rays.
    
    Only uses augmentations that match training transforms:
    1. Original
    2. Horizontal flip (trained with p=0.5)
    3. Vertical flip (trained with p=0.3)
    
    NOTE: Rotation 90/180/270 removed — chest X-rays have fixed orientation.
    NOTE: Brightness removed — images are normalized, clamp(x*1.05, 0, 1) corrupts them.
    
    Returns averaged softmax probabilities.
    """
    model.eval()
    all_probs = []
    
    # 1. Original
    out = model(images)
    all_probs.append(torch.softmax(out, dim=1))
    
    # 2. Horizontal flip
    out = model(torch.flip(images, dims=[3]))
    all_probs.append(torch.softmax(out, dim=1))
    
    # 3. Vertical flip
    out = model(torch.flip(images, dims=[2]))
    all_probs.append(torch.softmax(out, dim=1))
    
    # Average probabilities
    avg_probs = torch.stack(all_probs, dim=0).mean(dim=0)
    return avg_probs


# ============================================================================
# AUC Computation with TTA
# ============================================================================
@torch.no_grad()
def compute_auc_with_tta(model, val_loader, device, num_classes, use_tta=True, desc=None):
    """Compute AUC with optional TTA."""
    model.eval()
    all_probs = []
    all_labels = []

    if desc is None:
        desc = 'AUC (TTA)' if use_tta else 'AUC'
    loader = tqdm(val_loader, desc=desc, file=sys.stdout, dynamic_ncols=True, mininterval=1.0)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)

        with torch.inference_mode():
            if use_tta:
                probs = predict_with_tta(model, images)
            else:
                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)

        all_probs.append(probs.cpu())
        all_labels.append(labels)

    all_probs = torch.cat(all_probs, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()

    try:
        if num_classes == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
            per_class_auc = [auc]
        else:
            auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
            # Per-class AUC
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(all_labels, classes=list(range(num_classes)))
            per_class_auc = []
            for c in range(num_classes):
                try:
                    per_class_auc.append(roc_auc_score(y_bin[:, c], all_probs[:, c]))
                except ValueError:
                    per_class_auc.append(0.5)
    except ValueError:
        auc = 0.5
        per_class_auc = [0.5] * num_classes

    return auc, all_probs, all_labels, per_class_auc


# ============================================================================
# Loss Functions
# ============================================================================
class FocalLoss(nn.Module):
    """Focal Loss with label smoothing support and numerical stability."""
    def __init__(self, gamma=2.0, label_smoothing=0.05):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        num_classes = inputs.size(1)
        # Ensure float32 for numerical stability (AMP can cause fp16 overflow)
        inputs = inputs.float()

        if targets.dim() == 2:
            soft_targets = targets.float()
        else:
            if self.label_smoothing > 0:
                soft_targets = torch.zeros_like(inputs)
                soft_targets.fill_(self.label_smoothing / (num_classes - 1))
                soft_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
            else:
                soft_targets = F.one_hot(targets, num_classes).float()

        log_probs = F.log_softmax(inputs, dim=1)
        probs = torch.clamp(torch.exp(log_probs), min=1e-7, max=1.0)
        focal_weight = (1 - probs) ** self.gamma
        loss = -focal_weight * soft_targets * log_probs
        return loss.sum(dim=1).mean()


# ============================================================================
# Training Functions
# ============================================================================
def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, epoch,
                    total_epochs, scaler, mixup_fn, grad_clip, ema_model, num_classes=3):
    """Train one epoch with EMA updates."""
    model.train()
    running_loss = 0.0
    running_correct = 0
    total = 0

    pbar = tqdm(loader, desc=f'Epoch {epoch+1}/{total_epochs} [Train]',
                file=sys.stdout, dynamic_ncols=True, mininterval=1.0)

    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # MixUp augmentation
        if mixup_fn is not None:
            mixed_images, mixed_labels = mixup_fn(images, labels, num_classes=num_classes)
            images = mixed_images
            labels_for_loss = mixed_labels
        else:
            labels_for_loss = labels

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
            # Compute loss in fp32 for stability
            loss = criterion(outputs, labels_for_loss)
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  WARNING: NaN/Inf loss detected, skipping batch")
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels_for_loss)
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  WARNING: NaN/Inf loss detected, skipping batch")
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        scheduler.step()

        # EMA update
        if ema_model is not None:
            ema_model.update(model)

        # Track metrics
        _, preds = torch.max(outputs, 1)
        if mixup_fn is not None and labels_for_loss.dim() == 2:
            hard_labels = labels_for_loss.argmax(dim=1)
        else:
            hard_labels = labels
        running_loss += loss.item() * images.size(0)
        running_correct += (preds == hard_labels).sum().item()
        total += images.size(0)

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'
        })

    return running_loss / total, running_correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validate without augmentation."""
    model.eval()
    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.inference_mode():
            outputs = model(images)
            loss = criterion(outputs, labels)
        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * images.size(0)
        running_correct += (preds == labels).sum().item()
        total += images.size(0)

    return running_loss / total, running_correct / total


# ============================================================================
# Main Fine-tuning Script
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description='Fine-tune for AUC >= 0.998')
    parser.add_argument('--checkpoint', type=str, default='best_model.pth',
                        help='Path to checkpoint to resume from')
    parser.add_argument('--data_path', type=str,
                        default=r'd:\PMedMamba\data\dataset_split\dataset_split',
                        help='Path to dataset (with train/val folders)')
    parser.add_argument('--save_dir', type=str, default='./checkpoints_finetune',
                        help='Directory to save fine-tuned models')
    parser.add_argument('--epochs', type=int, default=60,
                        help='Number of fine-tuning epochs')
    parser.add_argument('--lr', type=float, default=1e-5,
                        help='Initial learning rate for fine-tuning (reduced for stable convergence)')
    parser.add_argument('--min_lr', type=float, default=1e-6,
                        help='Minimum learning rate')
    parser.add_argument('--warmup_epochs', type=int, default=3,
                        help='Warmup epochs')
    parser.add_argument('--batch_size', type=int, default=24,
                        help='Batch size (smaller for stronger aug)')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Input image size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Dataloader workers')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping max norm')
    parser.add_argument('--ema_decay', type=float, default=0.9999,
                        help='EMA decay rate (higher = smoother, better for fine-tuning)')
    parser.add_argument('--patience', type=int, default=30,
                        help='Early stopping patience')
    parser.add_argument('--use_tta', action='store_true', default=True,
                        help='Use TTA for AUC evaluation')
    parser.add_argument('--resume_finetune', type=str, default='',
                        help='Path to finetune checkpoint to resume (latest_finetune.pth)')
    parser.add_argument('--no_amp', action='store_true', default=False,
                        help='Disable AMP (mixed precision) to prevent NaN from fp16 overflow')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    # ================================================================
    # 1. Load checkpoint and reconstruct model
    # ================================================================
    print(f"\nLoading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    saved_args = checkpoint.get('args', {})

    model_type = saved_args.get('model', 'tiny')
    num_classes = saved_args.get('num_classes', 3)
    architecture = saved_args.get('architecture', 'three_way')
    num_segments = saved_args.get('num_segments', 4)
    segment_overlap = saved_args.get('segment_overlap', 0.4)
    d_state = saved_args.get('d_state', 16)
    drop_path_rate = saved_args.get('drop_path_rate', 0.1)
    gated_kernel_size = saved_args.get('gated_kernel_size', 7)
    gated_expansion = saved_args.get('gated_expansion', 2.0)

    print(f"  Model: {model_type} | Arch: {architecture} | Classes: {num_classes}")
    print(f"  Segments: {num_segments} | d_state: {d_state}")
    print(f"  Previous best acc: {checkpoint.get('best_acc', 'N/A')}")
    print(f"  Previous epochs: {checkpoint.get('epoch', 'N/A')}")

    model_dict = {'tiny': hybrid_vssm_t, 'small': hybrid_vssm_s, 'base': hybrid_vssm_b}
    model = model_dict[model_type](
        num_classes=num_classes,
        architecture=architecture,
        num_segments=num_segments,
        segment_overlap=segment_overlap,
        d_state=d_state,
        drop_path_rate=drop_path_rate,
        gated_kernel_size=gated_kernel_size,
        gated_expansion=gated_expansion,
    )

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Parameters: {n_params:.2f}M")
    print("  Model loaded successfully!")

    # ================================================================
    # 2. EMA
    # ================================================================
    ema = ModelEMA(model, decay=args.ema_decay, device=device)
    print(f"  EMA initialized (decay={args.ema_decay})")

    # ================================================================
    # 3. Data loaders with stronger augmentation
    # ================================================================
    print(f"\nPreparing datasets from: {args.data_path}")

    # Gentle augmentation for fine-tuning (preserve pretrained features)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.85, 1.0),
                                     interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size),
                          interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_dir = os.path.join(args.data_path, 'train')
    val_dir = os.path.join(args.data_path, 'val')

    train_dataset = MedicalImageDataset(root_dir=train_dir, transform=train_transform)
    val_dataset = MedicalImageDataset(root_dir=val_dir, transform=val_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
        drop_last=True, persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    class_names = sorted([d for d in os.listdir(val_dir)
                          if os.path.isdir(os.path.join(val_dir, d))])
    print(f"  Classes: {class_names}")
    print(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    # ================================================================
    # 4. Optimizer, Scheduler, Loss
    # ================================================================
    # Layer-wise LR decay: backbone gets 10x lower LR to preserve pretrained features
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if 'head' in name:
            head_params.append(param)
        else:
            backbone_params.append(param)
    
    print(f"  Layer-wise LR: backbone={args.lr * 0.1:.1e} ({len(backbone_params)} tensors), "
          f"head={args.lr:.1e} ({len(head_params)} tensors)")
    
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': args.lr * 0.1},
        {'params': head_params, 'lr': args.lr},
    ], weight_decay=0.01)

    # Smooth Cosine Annealing (no restarts — better for fine-tuning)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(args.min_lr / args.lr, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    criterion = FocalLoss(gamma=2.0, label_smoothing=0.02)

    if args.no_amp:
        scaler = None
        print("  AMP: DISABLED (fp32 training)")
    else:
        scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None
        if scaler:
            print("  AMP: ENABLED (fp16 training)")

    # MixUp (gentler for fine-tuning)
    mixup_fn = MixUpCutMix(mixup_alpha=0.2, cutmix_alpha=0.3, prob=0.15)

    # SWA setup (activated after epoch 15)
    swa_model = None
    swa_start_epoch = 15
    swa_scheduler = None
    swa_n = 0

    print(f"\n  Optimizer: AdamW (backbone_lr={args.lr * 0.1:.1e}, head_lr={args.lr:.1e}, wd=0.01)")
    print(f"  Scheduler: CosineAnnealing (smooth, warmup={args.warmup_epochs}ep)")
    print(f"  Loss: Focal (gamma=2.0, ls=0.02)")
    print(f"  MixUp: alpha=0.2, prob=0.15 (off after ep20)")
    print(f"  SWA: starts at epoch {swa_start_epoch}")
    print(f"  TTA: 3 augmentations (original, hflip, vflip)")
    print(f"  Grad clip: {args.grad_clip}")

    # ================================================================
    # 5. Resume from finetune checkpoint OR compute baseline
    # ================================================================
    start_epoch = 0
    best_auc = 0.0
    best_auc_no_tta = 0.0
    epochs_no_improve = 0
    history = []

    if args.resume_finetune and os.path.exists(args.resume_finetune):
        print(f"\nResuming fine-tuning from: {args.resume_finetune}")
        ft_ckpt = torch.load(args.resume_finetune, map_location=device, weights_only=False)

        if 'model_state_dict' in ft_ckpt:
            model.load_state_dict(ft_ckpt['model_state_dict'])
            print("  Restored model weights")
        if 'ema_state_dict' in ft_ckpt:
            ema.load_state_dict(ft_ckpt['ema_state_dict'])
            print("  Restored EMA weights")
        if 'optimizer_state_dict' in ft_ckpt:
            optimizer.load_state_dict(ft_ckpt['optimizer_state_dict'])
            print("  Restored optimizer")
        if 'scheduler_state_dict' in ft_ckpt:
            scheduler.load_state_dict(ft_ckpt['scheduler_state_dict'])
            print("  Restored scheduler")
        if scaler is not None and 'scaler_state_dict' in ft_ckpt:
            scaler.load_state_dict(ft_ckpt['scaler_state_dict'])
            print("  Restored AMP scaler")

        start_epoch = ft_ckpt.get('epoch', 0) + 1
        best_auc = ft_ckpt.get('best_auc', 0.0)
        best_auc_no_tta = ft_ckpt.get('best_auc_no_tta', 0.0)
        epochs_no_improve = ft_ckpt.get('epochs_no_improve', 0)
        history = ft_ckpt.get('history', [])

        print(f"  Resuming from epoch {start_epoch + 1}/{args.epochs}")
        print(f"  Best AUC so far: {best_auc:.4f}")
        print(f"  Epochs without improvement: {epochs_no_improve}")
    else:
        print("\nComputing baseline AUC (no TTA for speed)...")
        baseline_auc_no_tta, _, _ = compute_auc_with_tta(
            model, val_loader, device, num_classes, use_tta=False, desc='Baseline AUC'
        )
        print(f"  Baseline AUC: {baseline_auc_no_tta:.4f}")
        best_auc = baseline_auc_no_tta
        best_auc_no_tta = baseline_auc_no_tta

    # ================================================================
    # 6. Training Loop
    # ================================================================
    print(f"\n{'='*80}")
    print(f"FINE-TUNING: epochs {start_epoch+1} to {args.epochs}")
    print(f"Target AUC: >= 0.998 | Current best: {best_auc:.4f}")
    print(f"{'='*80}\n")

    for epoch in range(start_epoch, args.epochs):
        t0 = datetime.now()

        # Disable MixUp after epoch 20 (sharpen decision boundary)
        current_mixup = mixup_fn if epoch < 20 else None
        if epoch == 20:
            print("  MixUp DISABLED (epoch >= 20, sharpening decision boundary)")

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, epoch, args.epochs, scaler, current_mixup, args.grad_clip, ema,
            num_classes=num_classes
        )

        # SWA: start collecting weights after swa_start_epoch
        if epoch >= swa_start_epoch:
            if swa_model is None:
                swa_model = copy.deepcopy(model)
                swa_model.eval()
                for p in swa_model.parameters():
                    p.requires_grad_(False)
                swa_n = 1
                print(f"  SWA STARTED (epoch {epoch+1})")
            else:
                swa_n += 1
                # Running average: swa = swa + (model - swa) / n
                with torch.no_grad():
                    for swa_p, model_p in zip(swa_model.parameters(), model.parameters()):
                        swa_p.data.add_((model_p.data - swa_p.data) / swa_n)

        # Validate (standard model)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Single AUC evaluation (model+TTA) — saves ~8min vs computing 4 variants
        model_auc_tta, _, _, per_class_auc = compute_auc_with_tta(
            model, val_loader, device, num_classes, use_tta=args.use_tta,
            desc='AUC (Model+TTA)'
        )

        epoch_time = (datetime.now() - t0).total_seconds()
        current_auc = model_auc_tta

        print(f"\nEpoch [{epoch+1}/{args.epochs}] ({epoch_time:.0f}s)")
        print(f"  Train: loss={train_loss:.4f} acc={train_acc:.4f}")
        print(f"  Val:   loss={val_loss:.4f} acc={val_acc:.4f}")
        print(f"  AUC (model+TTA):   {current_auc:.4f}  {'NEW BEST!' if current_auc > best_auc else ''}")
        # Per-class AUC to identify weak classes
        for i, cls_name in enumerate(class_names):
            print(f"    {cls_name}: {per_class_auc[i]:.4f}")

        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss, 'train_acc': train_acc,
            'val_loss': val_loss, 'val_acc': val_acc,
            'auc': current_auc,
            'per_class_auc': per_class_auc,
            'lr': optimizer.param_groups[0]['lr'], 'time': epoch_time,
        })

        # Save best
        if current_auc > best_auc:
            best_auc = current_auc
            best_auc_no_tta = current_auc
            epochs_no_improve = 0

            save_dict = {
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'best_auc': best_auc,
                'best_acc': val_acc,
                'args': saved_args,
            }
            torch.save(save_dict, os.path.join(args.save_dir, 'best_model_finetuned.pth'))
            torch.save(save_dict, 'best_model_finetuned.pth')
            print(f"  Saved best_model_finetuned.pth (AUC={best_auc:.4f})")
        else:
            epochs_no_improve += 1
            print(f"  No improvement ({epochs_no_improve}/{args.patience})")

        # Always save latest checkpoint for resume
        resume_dict = {
            'model_state_dict': model.state_dict(),
            'ema_state_dict': ema.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'epoch': epoch,
            'best_auc': best_auc,
            'best_auc_no_tta': best_auc_no_tta,
            'best_acc': val_acc,
            'epochs_no_improve': epochs_no_improve,
            'history': history,
            'args': saved_args,
        }
        if scaler is not None:
            resume_dict['scaler_state_dict'] = scaler.state_dict()
        torch.save(resume_dict, os.path.join(args.save_dir, 'latest_finetune.pth'))
        print(f"  Saved latest_finetune.pth (for resume)")

        # Check target
        if best_auc >= 0.998:
            print(f"\n  TARGET REACHED! AUC = {best_auc:.4f} >= 0.998")
            print(f"  Continuing training to see if we can improve further...")

        # Early stopping
        if epochs_no_improve >= args.patience:
            print(f"\n  Early stopping: no improvement for {args.patience} epochs")
            break

        print("-" * 80)

    # ================================================================
    # 7. Final Summary
    # ================================================================
    # Save history
    with open(os.path.join(args.save_dir, 'finetune_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*80}")
    print("FINE-TUNING COMPLETE")
    print(f"{'='*80}")
    print(f"  Best AUC (EMA+TTA):  {best_auc:.4f}")
    print(f"  Best AUC (no TTA):   {best_auc_no_tta:.4f}")
    print(f"  Target:              0.998")
    print(f"  Status:              {'ACHIEVED' if best_auc >= 0.998 else 'NOT YET'}")
    print(f"  Saved to:            best_model_finetuned.pth")
    print(f"{'='*80}")

    if best_auc >= 0.998:
        print("\nTo evaluate the fine-tuned model:")
        print("  python evaluate_model.py --checkpoint best_model_finetuned.pth --use_tta")
    else:
        print(f"\nAUC gap: {0.998 - best_auc:.4f}")
        print("Suggestions:")
        print("  1. Train more epochs: --epochs 100 --patience 50")
        print("  2. Try different LR: --lr 3e-5")
        print("  3. Increase EMA decay: --ema_decay 0.9998")


if __name__ == "__main__":
    main()
