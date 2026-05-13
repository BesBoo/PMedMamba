"""
Comprehensive Model Evaluation Script with TTA
================================================
Evaluates model checkpoint and reports:
- AUC (macro & per-class) with optional TTA
- FLOPs & Params
- P(%) Precision, Se(%) Sensitivity, Sp(%) Specificity, F1(%), OA(%) Overall Accuracy

Usage:
    python evaluate_model.py
    python evaluate_model.py --checkpoint best_model_finetuned.pth --use_tta
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from PVMedMambaCNNGate import hybrid_vssm_t, hybrid_vssm_s, hybrid_vssm_b
from custom_data_handler_hybrid import MedicalImageDataset

from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def compute_flops(model, input_size=(1, 3, 224, 224), device='cpu'):
    dummy = torch.randn(*input_size).to(device)
    try:
        from thop import profile
        flops, params = profile(model, inputs=(dummy,), verbose=False)
        return flops, params
    except ImportError:
        pass
    try:
        from fvcore.nn import FlopCountAnalysis
        fca = FlopCountAnalysis(model, dummy)
        return fca.total(), sum(p.numel() for p in model.parameters())
    except ImportError:
        pass
    params = sum(p.numel() for p in model.parameters())
    flops = params * 2 * input_size[2] * input_size[3] / 49
    return flops, params


# ============================================================================
# TTA (Test Time Augmentation)
# ============================================================================
@torch.no_grad()
def predict_with_tta(model, images, num_augments=5):
    """
    Test Time Augmentation - average predictions over augmentations:
    1. Original, 2. HFlip, 3. VFlip, 4. Rot90, 5. Rot270
    """
    model.eval()
    all_probs = []

    # 1. Original
    all_probs.append(torch.softmax(model(images), dim=1))
    # 2. Horizontal flip
    all_probs.append(torch.softmax(model(torch.flip(images, dims=[3])), dim=1))
    # 3. Vertical flip
    all_probs.append(torch.softmax(model(torch.flip(images, dims=[2])), dim=1))

    if num_augments >= 5:
        # 4. Rotate 90
        all_probs.append(torch.softmax(model(torch.rot90(images, k=1, dims=[2, 3])), dim=1))
        # 5. Rotate 270
        all_probs.append(torch.softmax(model(torch.rot90(images, k=3, dims=[2, 3])), dim=1))

    return torch.stack(all_probs, dim=0).mean(dim=0)


def compute_specificity_per_class(y_true, y_pred, num_classes):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    specificities = []
    for i in range(num_classes):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        specificities.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    return specificities, cm


@torch.no_grad()
def evaluate_model(model, val_loader, device, num_classes, class_names=None, use_tta=False):
    model.eval()
    all_probs, all_preds, all_labels = [], [], []

    tta_label = " (TTA)" if use_tta else ""
    print(f"\nEVALUATING MODEL{tta_label}")
    print("=" * 80)

    for images, labels in tqdm(val_loader, desc=f"Evaluating{tta_label}", file=sys.stdout):
        images = images.to(device, non_blocking=True)
        with torch.inference_mode():
            if use_tta:
                probs = predict_with_tta(model, images)
            else:
                probs = torch.softmax(model(images), dim=1)
            preds = probs.argmax(dim=1)

        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # AUC
    try:
        if num_classes == 2:
            auc_macro = roc_auc_score(all_labels, all_probs[:, 1])
            auc_per_class = [auc_macro]
        else:
            auc_macro = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(all_labels, classes=list(range(num_classes)))
            auc_per_class = []
            for c in range(num_classes):
                try:
                    auc_per_class.append(roc_auc_score(y_bin[:, c], all_probs[:, c]))
                except ValueError:
                    auc_per_class.append(float('nan'))
    except ValueError:
        auc_macro = 0.5
        auc_per_class = [0.5] * num_classes

    # Precision, Sensitivity, F1
    precision_macro = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall_macro = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    precision_per = precision_score(all_labels, all_preds, average=None, zero_division=0)
    recall_per = recall_score(all_labels, all_preds, average=None, zero_division=0)
    f1_per = f1_score(all_labels, all_preds, average=None, zero_division=0)

    # Specificity
    specificities, cm = compute_specificity_per_class(all_labels, all_preds, num_classes)
    specificity_macro = np.mean(specificities)

    # Overall Accuracy
    overall_accuracy = accuracy_score(all_labels, all_preds)

    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]

    # Print results
    print(f"\n{'='*80}")
    print(f"{'EVALUATION RESULTS' + tta_label:^80}")
    print(f"{'='*80}")
    print(f"\n{'Metric':<20} {'Macro Average':>15}")
    print("-" * 40)
    print(f"{'AUC':<20} {auc_macro:>15.4f}")
    print(f"{'P (Precision) %':<20} {precision_macro*100:>14.2f}%")
    print(f"{'Se (Sensitivity) %':<20} {recall_macro*100:>14.2f}%")
    print(f"{'Sp (Specificity) %':<20} {specificity_macro*100:>14.2f}%")
    print(f"{'F1 %':<20} {f1_macro*100:>14.2f}%")
    print(f"{'OA (Accuracy) %':<20} {overall_accuracy*100:>14.2f}%")

    print(f"\n{'Per-Class Metrics':^80}")
    print(f"{'Class':<15} {'AUC':>8} {'P(%)':>8} {'Se(%)':>8} {'Sp(%)':>8} {'F1(%)':>8}")
    print("-" * 60)
    for i in range(num_classes):
        auc_val = auc_per_class[i] if i < len(auc_per_class) else float('nan')
        print(f"{class_names[i]:<15} {auc_val:>8.4f} {precision_per[i]*100:>7.2f}% "
              f"{recall_per[i]*100:>7.2f}% {specificities[i]*100:>7.2f}% {f1_per[i]*100:>7.2f}%")

    print(f"\nConfusion Matrix:")
    print(f"{'':>15}", end="")
    for name in class_names:
        print(f"{name:>12}", end="")
    print()
    for i in range(num_classes):
        print(f"{class_names[i]:>15}", end="")
        for j in range(num_classes):
            print(f"{cm[i, j]:>12d}", end="")
        print()
    print("=" * 80)

    return {
        'auc_macro': auc_macro, 'auc_per_class': auc_per_class,
        'precision_macro': precision_macro, 'sensitivity_macro': recall_macro,
        'specificity_macro': specificity_macro, 'f1_macro': f1_macro,
        'overall_accuracy': overall_accuracy, 'confusion_matrix': cm,
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate model with optional TTA')
    parser.add_argument('--checkpoint', type=str, default='best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--data_path', type=str,
                        default=r'd:\PMedMamba\data\dataset_split\dataset_split',
                        help='Path to dataset')
    parser.add_argument('--use_tta', action='store_true', default=False,
                        help='Enable TTA (Test Time Augmentation)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load checkpoint
    print(f"\nLoading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    saved_args = checkpoint.get('args', {})

    model_type = saved_args.get('model', 'tiny')
    num_classes = saved_args.get('num_classes', 3)
    architecture = saved_args.get('architecture', 'three_way')

    print(f"  Model: {model_type} | Arch: {architecture} | Classes: {num_classes}")

    model_dict = {'tiny': hybrid_vssm_t, 'small': hybrid_vssm_s, 'base': hybrid_vssm_b}
    model = model_dict[model_type](
        num_classes=num_classes,
        architecture=architecture,
        num_segments=saved_args.get('num_segments', 4),
        segment_overlap=saved_args.get('segment_overlap', 0.4),
        d_state=saved_args.get('d_state', 16),
        drop_path_rate=saved_args.get('drop_path_rate', 0.1),
        gated_kernel_size=saved_args.get('gated_kernel_size', 7),
        gated_expansion=saved_args.get('gated_expansion', 2.0),
    )

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()
    print("  Model loaded!")

    # Params & FLOPs
    total_params, trainable_params = count_parameters(model)
    flops, _ = compute_flops(model, input_size=(1, 3, args.img_size, args.img_size), device=device)

    print(f"\n{'='*80}")
    print(f"MODEL COMPLEXITY")
    print(f"{'='*80}")
    print(f"  Params:  {total_params:,d} ({total_params/1e6:.2f}M)")
    print(f"  FLOPs:   {flops:,.0f} ({flops/1e9:.2f}G)")
    print(f"{'='*80}")

    # Data
    val_dir = os.path.join(args.data_path, "val")
    class_names = sorted([d for d in os.listdir(val_dir)
                          if os.path.isdir(os.path.join(val_dir, d))])

    val_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_dataset = MedicalImageDataset(root_dir=val_dir, transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    print(f"\nClasses: {class_names} | Val samples: {len(val_dataset)}")

    # Evaluate
    results = evaluate_model(model, val_loader, device, num_classes,
                             class_names, use_tta=args.use_tta)

    # Final summary
    tta_str = " (TTA)" if args.use_tta else ""
    print(f"\n{'='*80}")
    print(f"FINAL SUMMARY{tta_str}")
    print(f"{'='*80}")
    print(f"  Model:          {model_type} ({architecture})")
    print(f"  Params:         {total_params/1e6:.2f}M")
    print(f"  FLOPs:          {flops/1e9:.2f}G")
    print(f"  AUC:            {results['auc_macro']:.4f}")
    print(f"  P (Precision):  {results['precision_macro']*100:.2f}%")
    print(f"  Se (Sensitivity):{results['sensitivity_macro']*100:.2f}%")
    print(f"  Sp (Specificity):{results['specificity_macro']*100:.2f}%")
    print(f"  F1:             {results['f1_macro']*100:.2f}%")
    print(f"  OA (Accuracy):  {results['overall_accuracy']*100:.2f}%")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
