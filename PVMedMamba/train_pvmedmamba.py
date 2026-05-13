import os
import sys
import json
import argparse
from datetime import datetime

import torch
import torch.nn as nn
from torchvision import transforms, datasets
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm
import numpy as np

from PVMedMamba import (
    medmamba_pssm_t,
    medmamba_pssm_s,
    medmamba_pssm_b
)

from custom_dataset_handler import get_medical_data_loaders


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train MedMamba-PSSM (OPTIMIZED)')
    
    # Model configuration
    parser.add_argument('--model', type=str, default='tiny', choices=['tiny', 'small', 'base'],
                        help='Model size: tiny, small, or base')
    parser.add_argument('--num_classes', type=int, default=2,
                        help='Number of classes')
    parser.add_argument('--num_segments', type=int, default=4,
                        help='Number of segments for PSSM-A')
    parser.add_argument('--segment_overlap', type=float, default=0.25,
                        help='Overlap ratio between segments (0.0-0.5)')
    parser.add_argument('--d_state', type=int, default=16,
                        help='SSM state dimension')
    
    # Data configuration
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to dataset root directory')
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
    
    # Performance optimizations
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--use_amp', action='store_true', default=True,  # OPTIMIZATION: Enable by default
                        help='Use automatic mixed precision training')
    parser.add_argument('--use_checkpoint', action='store_true',
                        help='Use gradient checkpointing to save memory')
    parser.add_argument('--compile_model', action='store_true',
                        help='Compile model with torch.compile (PyTorch 2.0+)')
    parser.add_argument('--channels_last', action='store_true', default=True,  # OPTIMIZATION: Enable by default
                        help='Use channels_last memory format')
    
    # performance flags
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
            print(" TF32 enabled for faster training on Ampere GPU")
        else:
            print(" TF32 not available on this GPU (requires Ampere or newer)")
    
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        print("✓ cuDNN benchmark enabled")
    
    torch.set_float32_matmul_precision('high')
    print("✓ Matrix multiplication precision set to 'high'")
    
    print("="*80 + "\n")


def get_model(args):
    """Create model based on arguments"""
    model_dict = {
        'tiny': medmamba_pssm_t,
        'small': medmamba_pssm_s,
        'base': medmamba_pssm_b
    }
    
    model = model_dict[args.model](
        num_classes=args.num_classes,
        num_segments=args.num_segments,
        segment_overlap=args.segment_overlap,
        d_state=args.d_state,
        drop_path_rate=args.drop_path_rate,
        use_checkpoint=args.use_checkpoint
    )
    
    return model


def get_optimizer(model, args):
    """Create optimizer with optimizations"""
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
    """Train for one epoch with optimizations"""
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
        
        # Statistics
        _, preds = torch.max(outputs, 1)
        running_loss += (loss.item() * args.gradient_accumulation_steps) * images.size(0)
        running_corrects += torch.sum(preds == labels.data)
        
        if batch_idx % 5 == 0:  # Update every 5 batches
            train_bar.set_postfix({
                'loss': f'{loss.item() * args.gradient_accumulation_steps:.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.6f}'
            })
    
    # Update scheduler per epoch
    if args.scheduler == 'step':
        scheduler.step()
    
    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = running_corrects.double() / len(train_loader.dataset)
    
    return epoch_loss, epoch_acc.item()


@torch.no_grad()  
def validate(model, val_loader, criterion, device, epoch, args):
    """Validate the model with optimizations"""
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


def save_checkpoint(model, optimizer, scheduler, epoch, best_acc, args, filename='checkpoint.pth'):
    """Save checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_acc': best_acc,
        'args': vars(args)
    }
    
    filepath = os.path.join(args.save_dir, filename)
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer, scheduler, args):
    """Load checkpoint - FIXED for PyTorch 2.6+"""
    print(f"Loading checkpoint from: {args.resume}")
    
    try:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        print("✓ Checkpoint loaded successfully (weights_only=False)")
    except Exception as e:
        print(f" Error loading checkpoint: {e}")
        print("  Trying alternative method...")
        
        import numpy as np
        from torch.serialization import add_safe_globals
        
        add_safe_globals([np.core.multiarray.scalar])
        add_safe_globals([np.ndarray])
        
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        print("✓ Checkpoint loaded successfully (with numpy allowlist)")
    
    # Load states
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    start_epoch = checkpoint['epoch'] + 1
    best_acc = checkpoint['best_acc']
    
    print(f"✓ Resumed from epoch {checkpoint['epoch']}, best_acc: {best_acc:.4f}")
    
    return start_epoch, best_acc


def main():

    args = parse_args()
    
    setup_optimizations(args)
    
    set_seed(args.seed)
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    with open(os.path.join(args.save_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=4)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Create model
    print(f"\nCreating MedMamba-PSSM-{args.model.upper()} model...")
    model = get_model(args)
    
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
        print("✓ Using channels_last memory format")
    
    model = model.to(device)
    
    if args.compile_model:
        try:
            print("Compiling model with torch.compile (this may take a few minutes)...")
            model = torch.compile(model, mode='max-autotune')
            print("✓ Model compiled successfully")
        except Exception as e:
            print(f"⚠ Warning: torch.compile failed: {e}")
            print("  Falling back to eager mode")
    
    # Count parameters
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters: {n_parameters / 1e6:.2f}M")
    
    # Create data loaders
    print("\nLoading datasets...")
    train_loader, val_loader, class_names = get_medical_data_loaders(
        data_path=args.data_path,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=True if args.num_workers > 0 else False,
        prefetch_factor=2 if args.num_workers > 0 else None
    )
    
    # Save class names
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    idx_to_class = {idx: name for idx, name in enumerate(class_names)}
    
    with open(os.path.join(args.save_dir, 'class_indices.json'), 'w') as f:
        json.dump(idx_to_class, f, indent=4)
    
    print(f"Classes: {class_names}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Batches per epoch: {len(train_loader)}")
    
    # Create optimizer
    optimizer = get_optimizer(model, args)
    print(f"Optimizer: {args.optimizer}")
    
    # Create scheduler
    scheduler = get_scheduler(optimizer, args, train_loader)
    print(f"Scheduler: {args.scheduler}")
    
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    scaler = torch.cuda.amp.GradScaler() if args.use_amp else None
    if args.use_amp:
        print("✓ Using automatic mixed precision (AMP)")
    
    if args.gradient_accumulation_steps > 1:
        print(f"✓ Using gradient accumulation: {args.gradient_accumulation_steps} steps")
        effective_batch_size = args.batch_size * args.gradient_accumulation_steps
        print(f"  Effective batch size: {effective_batch_size}")
    
    # Resume from checkpoint
    start_epoch = 0
    best_acc = 0.0
    if args.resume:
        start_epoch, best_acc = load_checkpoint(model, optimizer, scheduler, args)
    
    print(f"\nStarting training for {args.epochs} epochs...")
    print("=" * 80)
    
    if torch.cuda.is_available():
        print("Warming up GPU...")
        dummy_input = torch.randn(2, 3, args.img_size, args.img_size).to(device)
        if args.channels_last:
            dummy_input = dummy_input.to(memory_format=torch.channels_last)
        with torch.no_grad():
            _ = model(dummy_input)
        del dummy_input
        torch.cuda.empty_cache()
        print("✓ GPU warmed up")
        print("=" * 80)
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start_time = datetime.now()
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, epoch, args, scaler
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device, epoch, args)
        
        epoch_time = (datetime.now() - epoch_start_time).total_seconds()
        
        print(f"\nEpoch [{epoch+1}/{args.epochs}] Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"  Time: {epoch_time:.1f}s ({epoch_time/60:.1f}min)")
        
        if epoch > start_epoch:
            avg_epoch_time = epoch_time
            remaining_epochs = args.epochs - epoch - 1
            estimated_time = avg_epoch_time * remaining_epochs
            print(f"  Estimated remaining: {estimated_time/3600:.1f}h")
        
        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(model, optimizer, scheduler, epoch, best_acc, args, 'best_model.pth')
            print(f"  ✓ New best model saved! (Val Acc: {best_acc:.4f})")
        
        if (epoch + 1) % args.save_freq == 0:
            save_checkpoint(model, optimizer, scheduler, epoch, best_acc, args, f'checkpoint_epoch_{epoch+1}.pth')
        
        print("=" * 80)
    
    # Save final model
    save_checkpoint(model, optimizer, scheduler, args.epochs - 1, best_acc, args, 'final_model.pth')
    
    print(f"\nTraining completed!")
    print(f"Best validation accuracy: {best_acc:.4f}")
    print(f"Checkpoints saved to: {args.save_dir}")


if __name__ == '__main__':
    main()