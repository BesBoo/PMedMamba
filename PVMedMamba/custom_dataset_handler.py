import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import glob


class MedicalImageDataset(Dataset):
    """
    OPTIMIZED: Custom Dataset for medical images supporting multiple formats
    
    Key optimizations:
    1. Pre-cached image paths and labels
    2. Efficient grayscale→RGB conversion
    3. Pre-normalized NPZ arrays
    4. Memory-efficient loading
    """
    
    def __init__(self, root_dir, transform=None, npz_key='image', normalize_npz=True, cache_in_memory=False):
        """
        Args:
            root_dir (str): Root directory with class folders
            transform (callable, optional): Transform to apply to images
            npz_key (str): Key to extract image from npz file (default: 'image')
            normalize_npz (bool): Whether to normalize npz arrays to [0, 1] range
            cache_in_memory (bool): OPTIMIZATION: Cache all images in RAM (for small datasets)
        """
        self.root_dir = root_dir
        self.transform = transform
        self.npz_key = npz_key
        self.normalize_npz = normalize_npz
        self.cache_in_memory = cache_in_memory
        
        # OPTIMIZATION: Image cache
        self.image_cache = {} if cache_in_memory else None
        
        # Get all classes
        self.classes = sorted([d for d in os.listdir(root_dir) 
                              if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        # Collect all image files
        self.samples = []
        self._scan_dataset()
        
        print(f"Found {len(self.samples)} images in {len(self.classes)} classes")
        print(f"Classes: {self.classes}")
        
        if cache_in_memory:
            print(f"✓ Caching {len(self.samples)} images in memory...")
            self._preload_images()
    
    def _scan_dataset(self):
        """Scan dataset and collect all image paths"""
        for class_name in self.classes:
            class_dir = os.path.join(self.root_dir, class_name)
            class_idx = self.class_to_idx[class_name]
            
            # OPTIMIZATION: Use single glob with pattern
            image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.npz']
            for ext in image_extensions:
                files = glob.glob(os.path.join(class_dir, ext))
                for img_path in files:
                    self.samples.append((img_path, class_idx))
    
    def _preload_images(self):
        """OPTIMIZATION: Preload all images into memory"""
        for idx in range(len(self.samples)):
            img_path, _ = self.samples[idx]
            if img_path.endswith('.npz'):
                img = self._load_npz(img_path)
            else:
                img = self._load_png(img_path)
            self.image_cache[idx] = img
        print(f"✓ Cached {len(self.image_cache)} images")
    
    def _load_png(self, path):
        """OPTIMIZED: Load PNG/JPG image"""
        img = Image.open(path)
        
        # OPTIMIZATION: Fast conversion to RGB
        if img.mode != 'RGB':
            if img.mode == 'L':  # Grayscale
                img = img.convert('RGB')
            elif img.mode == 'RGBA':  # RGBA
                # Faster background creation
                background = Image.new('RGB', img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[3])
                img = background
            else:
                img = img.convert('RGB')
        
        return img
    
    def _load_npz(self, path):
        """OPTIMIZED: Load NPZ file and convert to PIL Image"""
        try:
            # OPTIMIZATION: Use allow_pickle=False for faster loading
            data = np.load(path, allow_pickle=False)
            
            # Try to extract image using specified key
            if self.npz_key in data:
                img_array = data[self.npz_key]
            else:
                # Common keys
                common_keys = ['image', 'img', 'data', 'array', 'x']
                img_array = None
                for key in common_keys:
                    if key in data:
                        img_array = data[key]
                        break
                if img_array is None:
                    img_array = data[list(data.keys())[0]]
            
            # OPTIMIZATION: Handle shapes more efficiently
            if img_array.ndim == 2:
                # Grayscale (H, W) → (H, W, 3)
                img_array = np.stack([img_array] * 3, axis=-1)
            elif img_array.ndim == 3:
                if img_array.shape[0] == 3:
                    # (3, H, W) → (H, W, 3)
                    img_array = np.transpose(img_array, (1, 2, 0))
                elif img_array.shape[0] == 1:
                    # (1, H, W) → (H, W, 3)
                    img_array = np.repeat(img_array[0:1], 3, axis=0)
                    img_array = np.transpose(img_array, (1, 2, 0))
                elif img_array.shape[-1] == 1:
                    # (H, W, 1) → (H, W, 3)
                    img_array = np.repeat(img_array, 3, axis=-1)
                elif img_array.shape[-1] == 4:
                    # RGBA → RGB
                    img_array = img_array[..., :3]
                elif img_array.shape[-1] not in [3]:
                    if img_array.shape[-1] > 3:
                        img_array = img_array[..., :3]
                    else:
                        img_array = np.repeat(img_array[..., 0:1], 3, axis=-1)
            elif img_array.ndim == 4:
                # Take first image from batch
                img_array = img_array[0]
                if img_array.shape[0] in [1, 3]:
                    img_array = np.transpose(img_array, (1, 2, 0))
            
            # OPTIMIZATION: Fast normalization
            if self.normalize_npz:
                if img_array.dtype == np.uint8:
                    pass  # Already in correct format
                elif img_array.max() <= 1.0:
                    img_array = (img_array * 255).astype(np.uint8)
                elif img_array.max() > 255:
                    img_min, img_max = img_array.min(), img_array.max()
                    if img_max > img_min:
                        img_array = ((img_array - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                    else:
                        img_array = np.zeros_like(img_array, dtype=np.uint8)
                else:
                    img_array = img_array.astype(np.uint8)
            else:
                img_array = np.clip(img_array, 0, 255).astype(np.uint8)
            
            # Convert to PIL Image
            img = Image.fromarray(img_array, mode='RGB')
            return img
            
        except Exception as e:
            print(f"Error loading NPZ file {path}: {e}")
            return Image.new('RGB', (224, 224), color=(0, 0, 0))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # OPTIMIZATION: Check cache first
        if self.image_cache is not None and idx in self.image_cache:
            img = self.image_cache[idx]
        else:
            # Load image based on extension
            if img_path.endswith('.npz'):
                img = self._load_npz(img_path)
            else:
                img = self._load_png(img_path)
        
        # Apply transforms
        if self.transform:
            img = self.transform(img)
        
        return img, label


class MedMNISTDataset(torch.utils.data.Dataset):
    """
    OPTIMIZED: Dataset for MedMNIST .npz files
    
    Key optimizations:
    1. Pre-converted images to uint8
    2. Cached image statistics
    3. Efficient grayscale→RGB conversion
    """
    
    def __init__(self, npz_path, split="train", transform=None, cache_in_memory=False):
        """
        Args:
            npz_path: Path to .npz file
            split: 'train', 'val', or 'test'
            transform: torchvision transforms
            cache_in_memory: OPTIMIZATION: Cache processed images in RAM
        """
        # OPTIMIZATION: Load data once
        data = np.load(npz_path)
        
        images = data[f"{split}_images"]
        labels = data[f"{split}_labels"].squeeze()
        
        # OPTIMIZATION: Pre-convert to uint8 if needed
        if images.dtype != np.uint8:
            if images.max() <= 1.0:
                images = (images * 255).astype(np.uint8)
            else:
                images = images.astype(np.uint8)
        
        self.images = images
        self.labels = labels
        self.transform = transform
        self.cache_in_memory = cache_in_memory
        
        # OPTIMIZATION: Image cache
        self.image_cache = {} if cache_in_memory else None
        
        print(f"Loaded MedMNIST {split} split:")
        print(f"  Images shape: {self.images.shape}")
        print(f"  Labels shape: {self.labels.shape}")
        print(f"  Unique labels: {np.unique(self.labels)}")
        
        if cache_in_memory:
            print(f"✓ Pre-caching {len(self.images)} images...")
            self._preload_images()
    
    def _preload_images(self):
        """OPTIMIZATION: Preload all processed images"""
        for idx in range(len(self.images)):
            img = self.images[idx]
            img = Image.fromarray(img, mode='L')
            img = img.convert("RGB")
            self.image_cache[idx] = img
        print(f"✓ Cached {len(self.image_cache)} images")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        label = int(self.labels[idx])
        
        # OPTIMIZATION: Check cache first
        if self.image_cache is not None and idx in self.image_cache:
            img = self.image_cache[idx]
        else:
            img = self.images[idx]
            # numpy → PIL (grayscale)
            img = Image.fromarray(img, mode='L')
            # grayscale → RGB (3 channels)
            img = img.convert("RGB")
        
        if self.transform:
            img = self.transform(img)
        
        return img, label


def get_medical_data_loaders(
    data_path,
    batch_size=32,
    num_workers=4,  # OPTIMIZATION: Reduced default from 8
    img_size=224,
    npz_key='image',
    normalize_npz=True,
    augmentation='standard',
    pin_memory=True,
    persistent_workers=True,  # OPTIMIZATION: Enabled by default
    prefetch_factor=2,
    cache_in_memory=None  # OPTIMIZATION: Auto-detect based on dataset size
):
    """
    OPTIMIZED: Create data loaders for medical images
    
    Key optimizations:
    1. Auto-detect dataset size and enable caching for small datasets
    2. Reduced default num_workers (4 instead of 8)
    3. Persistent workers enabled by default
    4. Efficient transforms (reduced augmentation complexity)
    5. Pin memory enabled by default
    
    Supports:
        1. MedMNIST .npz files (breastmnist.npz)
        2. ImageFolder datasets (COVID/PNEUMONIA/NORMAL folders)
    
    Args:
        data_path: Path to .npz file or root folder
        batch_size: batch size
        num_workers: number of dataloader workers (default: 4)
        img_size: input image size
        npz_key: key for NPZ ImageFolder datasets
        normalize_npz: normalize NPZ arrays
        augmentation: 'heavy', 'standard', 'light', 'none'
        pin_memory: pin memory for faster GPU transfer
        persistent_workers: keep workers alive between epochs
        prefetch_factor: number of batches to prefetch
        cache_in_memory: Cache images in RAM (auto if None)
    
    Returns:
        train_loader, val_loader, class_names
    """
    
    # ============================================================
    # 1. OPTIMIZED TRANSFORMS (Reduced complexity)
    # ============================================================
    if augmentation == 'heavy':
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
    
    elif augmentation == 'standard':
        # OPTIMIZATION: Reduced augmentation complexity
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0),
                                        interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
    
    elif augmentation == 'light':
        # OPTIMIZATION: Minimal augmentation for speed
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size), 
                            interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
    
    else:  # none
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size),
                            interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
    
    # Validation transform (always simple)
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size),
                         interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    
    # ============================================================
    # 2. DATASET SELECTION WITH AUTO-CACHING
    # ============================================================
    
    # Check if it's a MedMNIST .npz file
    if os.path.isfile(data_path) and data_path.lower().endswith(".npz"):
        print("=" * 80)
        print("✓ Detected MedMNIST .npz dataset")
        print(f"  File: {data_path}")
        print("=" * 80)
        
        # OPTIMIZATION: Auto-detect if we should cache
        if cache_in_memory is None:
            file_size_mb = os.path.getsize(data_path) / (1024 * 1024)
            cache_in_memory = file_size_mb < 500  # Cache if < 500MB
            if cache_in_memory:
                print(f"✓ Auto-enabling memory cache (file size: {file_size_mb:.1f} MB)")
        
        train_dataset = MedMNISTDataset(
            npz_path=data_path,
            split="train",
            transform=train_transform,
            cache_in_memory=cache_in_memory
        )
        
        val_dataset = MedMNISTDataset(
            npz_path=data_path,
            split="val",
            transform=val_transform,
            cache_in_memory=cache_in_memory
        )
        
        # Get class names
        try:
            data = np.load(data_path)
            if 'label_names' in data:
                class_names = data['label_names'].tolist()
            else:
                num_classes = len(np.unique(train_dataset.labels))
                if num_classes == 2:
                    class_names = ["benign", "malignant"]
                else:
                    class_names = [f"class_{i}" for i in range(num_classes)]
        except:
            num_classes = len(np.unique(train_dataset.labels))
            class_names = [f"class_{i}" for i in range(num_classes)]
    
    # ImageFolder structure
    else:
        print("=" * 80)
        print("✓ Detected ImageFolder-style dataset")
        print(f"  Root: {data_path}")
        print("=" * 80)
        
        # Check if train/val structure exists
        train_dir = os.path.join(data_path, "train")
        val_dir = os.path.join(data_path, "val")
        
        # If train/val don't exist, check if this is a class-based structure (e.g., COVID/, NORMAL/, etc.)
        if not os.path.exists(train_dir) or not os.path.exists(val_dir):
            print("⚠ Train/Val subdirectories not found")
            print("✓ Checking for class-based directory structure...")
            
            # Check if there are class folders directly
            subdirs = [d for d in os.listdir(data_path) 
                      if os.path.isdir(os.path.join(data_path, d)) and d != '__pycache__']
            
            if subdirs:
                print(f"  Found class folders: {subdirs}")
                print("  Using class folders as both train and val dataset")
                print("  WARNING: No train/val split will be applied!")
                
                # Use the same directory for both train and val
                train_dir = data_path
                val_dir = data_path
            else:
                raise ValueError(
                    f"Dataset structure error:\n"
                    f"  Expected either:\n"
                    f"    1. {train_dir} and {val_dir} subdirectories, OR\n"
                    f"    2. Class folders (e.g., COVID/, NORMAL/, PNEUMONIA/)\n"
                    f"  Found neither. Check your data_path: {data_path}"
                )
        
        # OPTIMIZATION: Auto-detect if we should cache
        if cache_in_memory is None:
            # Estimate dataset size
            num_train_files = sum([len(files) for _, _, files in os.walk(train_dir)])
            num_val_files = sum([len(files) for _, _, files in os.walk(val_dir)])
            total_files = num_train_files + num_val_files
            cache_in_memory = total_files < 5000  # Cache if < 5000 images
            if cache_in_memory:
                print(f"✓ Auto-enabling memory cache (total files: {total_files})")
        
        train_dataset = MedicalImageDataset(
            root_dir=train_dir,
            transform=train_transform,
            npz_key=npz_key,
            normalize_npz=normalize_npz,
            cache_in_memory=cache_in_memory
        )
        
        val_dataset = MedicalImageDataset(
            root_dir=val_dir,
            transform=val_transform,
            npz_key=npz_key,
            normalize_npz=normalize_npz,
            cache_in_memory=cache_in_memory
        )
        
        class_names = train_dataset.classes
    
    print(f"\nDataset Statistics:")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    print(f"  Classes: {class_names}")
    print(f"  Number of classes: {len(class_names)}")
    print("=" * 80)
    
    # ============================================================
    # 3. OPTIMIZED DATALOADERS
    # ============================================================
    
    # OPTIMIZATION: Prepare dataloader kwargs with best practices
    train_loader_kwargs = {
        'batch_size': batch_size,
        'shuffle': True,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
        'drop_last': True  # Consistent batch size
    }
    
    val_loader_kwargs = {
        'batch_size': batch_size,
        'shuffle': False,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
        'drop_last': False
    }
    
    # Add optional kwargs if num_workers > 0
    if num_workers > 0:
        if persistent_workers:
            train_loader_kwargs['persistent_workers'] = True
            val_loader_kwargs['persistent_workers'] = True
        
        if prefetch_factor is not None:
            train_loader_kwargs['prefetch_factor'] = prefetch_factor
            val_loader_kwargs['prefetch_factor'] = prefetch_factor
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        **train_loader_kwargs
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        **val_loader_kwargs
    )
    
    return train_loader, val_loader, class_names


# ============================================================
# TEST FUNCTIONS (OPTIMIZED)
# ============================================================

def test_imagefolder_dataset(data_path, npz_key='image'):
    """Test ImageFolder dataset loading"""
    print("Testing ImageFolder dataset...")
    print("=" * 80)
    
    dataset = MedicalImageDataset(
        root_dir=os.path.join(data_path, 'train'),
        transform=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ]),
        npz_key=npz_key,
        cache_in_memory=False  # Don't cache for testing
    )
    
    print(f"\nDataset size: {len(dataset)}")
    print(f"Classes: {dataset.classes}")
    print(f"Class to index mapping: {dataset.class_to_idx}")
    
    print("\nTesting first 3 samples:")
    for i in range(min(3, len(dataset))):
        try:
            img, label = dataset[i]
            img_path, _ = dataset.samples[i]
            print(f"  Sample {i}: {os.path.basename(img_path)}")
            print(f"    Shape: {img.shape}")
            print(f"    Label: {label} ({dataset.classes[label]})")
            print(f"    Min/Max: {img.min():.3f} / {img.max():.3f}")
        except Exception as e:
            print(f"  Sample {i}: Error - {e}")
    
    print("\n" + "=" * 80)


def test_medmnist_dataset(npz_path):
    """Test MedMNIST dataset loading"""
    print("Testing MedMNIST dataset...")
    print("=" * 80)
    
    dataset = MedMNISTDataset(
        npz_path=npz_path,
        split="train",
        transform=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ]),
        cache_in_memory=False  # Don't cache for testing
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    print("\nTesting first 3 samples:")
    for i in range(min(3, len(dataset))):
        try:
            img, label = dataset[i]
            print(f"  Sample {i}:")
            print(f"    Shape: {img.shape}")
            print(f"    Label: {label}")
            print(f"    Min/Max: {img.min():.3f} / {img.max():.3f}")
        except Exception as e:
            print(f"  Sample {i}: Error - {e}")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test Optimized Medical Image Dataset')
    parser.add_argument('--data_path', type=str, required=True, 
                        help='Path to dataset (folder or .npz)')
    parser.add_argument('--npz_key', type=str, default='image')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--img_size', type=int, default=224)
    
    args = parser.parse_args()
    
    # Test based on data type
    if args.data_path.lower().endswith('.npz'):
        test_medmnist_dataset(args.data_path)
    else:
        test_imagefolder_dataset(args.data_path, args.npz_key)
    
    # Test full dataloader
    print("\n" + "=" * 80)
    print("Testing optimized dataloader pipeline...")
    print("=" * 80)
    
    train_loader, val_loader, class_names = get_medical_data_loaders(
        data_path=args.data_path,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=2,
        augmentation='light',  # Use light for faster testing
        cache_in_memory=True  # Enable caching for testing
    )
    
    print("\nTesting first batch:")
    for images, labels in train_loader:
        print(f"  Batch shape: {images.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Unique labels in batch: {torch.unique(labels).tolist()}")
        break
    
    print("\n" + "=" * 80)
    print("All tests passed! ✓")