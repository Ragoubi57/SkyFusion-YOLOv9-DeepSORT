"""
Dataset utilities for SkyFusion aerial object detection dataset.
Handles loading, preprocessing, and augmentation for YOLOv9 training.
Compatible with both Kaggle and local environments.
"""

import os
import cv2
import numpy as np
import yaml
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import random
from typing import Dict, List, Tuple, Optional


class SkyFusionDataset(Dataset):
    """
    Custom Dataset class for SkyFusion aerial object detection.
    Supports YOLO format annotations with advanced augmentation.
    """
    
    def __init__(
        self,
        data_path: str,
        split: str = 'train',
        img_size: int = 640,
        augment: bool = True,
        config: Optional[Dict] = None,
        cache_images: bool = False
    ):
        """
        Initialize SkyFusion dataset.
        
        Args:
            data_path: Path to dataset root (skyfusion folder)
            split: 'train', 'valid', or 'test'
            img_size: Target image size for resizing
            augment: Whether to apply data augmentation
            config: Configuration dictionary
            cache_images: Cache images in memory for faster loading
        """
        self.data_path = Path(data_path)
        self.split = split
        self.img_size = img_size
        self.augment = augment and split == 'train'
        self.config = config or {}
        self.cache_images = cache_images
        
        # Set paths
        self.img_dir = self.data_path / split / 'images'
        self.label_dir = self.data_path / split / 'labels'
        
        # Load image and label files
        self.img_files = sorted([str(f) for f in self.img_dir.glob('*.jpg')])
        self.label_files = [
            str(self.label_dir / Path(f).stem) + '.txt' 
            for f in self.img_files
        ]
        
        print(f"Found {len(self.img_files)} images in {split} set")
        
        # Cache images if requested
        self.img_cache = {}
        if cache_images:
            print(f"Caching {split} images...")
            for i, img_file in enumerate(self.img_files):
                self.img_cache[i] = cv2.imread(img_file)
                if (i + 1) % 100 == 0:
                    print(f"Cached {i + 1}/{len(self.img_files)} images")
        
        # Initialize augmentation pipeline
        self.transforms = self._get_transforms()
        
    def _get_transforms(self):
        """Get augmentation transforms based on config."""
        if self.augment:
            aug_config = self.config.get('training', {}).get('augmentation', {})
            return A.Compose([
                A.LongestMaxSize(max_size=self.img_size),
                A.PadIfNeeded(
                    min_height=self.img_size,
                    min_width=self.img_size,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=(114, 114, 114)
                ),
                A.HorizontalFlip(p=aug_config.get('fliplr', 0.5)),
                A.VerticalFlip(p=aug_config.get('flipud', 0.0)),
                A.Rotate(
                    limit=aug_config.get('degrees', 10),
                    border_mode=cv2.BORDER_CONSTANT,
                    value=(114, 114, 114),
                    p=0.5
                ),
                A.ShiftScaleRotate(
                    shift_limit=aug_config.get('translate', 0.1),
                    scale_limit=aug_config.get('scale', 0.5),
                    rotate_limit=0,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=(114, 114, 114),
                    p=0.5
                ),
                A.ColorJitter(
                    brightness=aug_config.get('hsv_v', 0.4),
                    contrast=0.3,
                    saturation=aug_config.get('hsv_s', 0.7),
                    hue=aug_config.get('hsv_h', 0.015),
                    p=0.5
                ),
                A.GaussianBlur(blur_limit=(3, 7), p=0.2),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
                A.RandomBrightnessContrast(p=0.3),
                A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),
                ToTensorV2()
            ], bbox_params=A.BboxParams(
                format='yolo',
                label_fields=['class_labels'],
                min_visibility=0.3
            ))
        else:
            return A.Compose([
                A.LongestMaxSize(max_size=self.img_size),
                A.PadIfNeeded(
                    min_height=self.img_size,
                    min_width=self.img_size,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=(114, 114, 114)
                ),
                A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),
                ToTensorV2()
            ], bbox_params=A.BboxParams(
                format='yolo',
                label_fields=['class_labels'],
                min_visibility=0.3
            ))
    
    def __len__(self) -> int:
        return len(self.img_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """
        Get a sample from the dataset.
        
        Returns:
            image: Transformed image tensor (C, H, W)
            labels: Label tensor (N, 5) - [class, x, y, w, h]
            img_path: Path to original image
        """
        # Load image
        if self.cache_images and idx in self.img_cache:
            img = self.img_cache[idx].copy()
        else:
            img = cv2.imread(self.img_files[idx])
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_path = self.img_files[idx]
        
        # Load labels (YOLO format: class x_center y_center width height)
        label_path = self.label_files[idx]
        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    data = line.strip().split()
                    if len(data) == 5:
                        labels.append([float(x) for x in data])
        
        labels = np.array(labels) if len(labels) > 0 else np.zeros((0, 5))
        
        # Separate bboxes and classes
        if len(labels) > 0:
            bboxes = labels[:, 1:5].tolist()  # [x, y, w, h] in YOLO format
            class_labels = labels[:, 0].astype(int).tolist()
        else:
            bboxes = []
            class_labels = []
        
        # Apply transforms
        try:
            transformed = self.transforms(
                image=img,
                bboxes=bboxes,
                class_labels=class_labels
            )
            img = transformed['image']
            bboxes = transformed['bboxes']
            class_labels = transformed['class_labels']
        except Exception as e:
            print(f"Error transforming {img_path}: {e}")
            # Return empty on error
            img = torch.zeros((3, self.img_size, self.img_size))
            bboxes = []
            class_labels = []
        
        # Convert back to tensor format
        if len(bboxes) > 0:
            labels = torch.zeros((len(bboxes), 5))
            labels[:, 0] = torch.tensor(class_labels)
            labels[:, 1:5] = torch.tensor(bboxes)
        else:
            labels = torch.zeros((0, 5))
        
        return img, labels, img_path


def mosaic_augmentation(
    dataset: SkyFusionDataset,
    indices: List[int],
    img_size: int = 640
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply mosaic augmentation by combining 4 images.
    
    Args:
        dataset: SkyFusionDataset instance
        indices: List of 4 image indices
        img_size: Output image size
    
    Returns:
        mosaic_img: Combined mosaic image
        mosaic_labels: Combined labels adjusted for mosaic
    """
    assert len(indices) == 4, "Mosaic requires exactly 4 images"
    
    mosaic_img = np.full((img_size, img_size, 3), 114, dtype=np.uint8)
    mosaic_labels = []
    
    # Define positions for 4 images
    positions = [
        (0, 0, img_size // 2, img_size // 2),  # Top-left
        (img_size // 2, 0, img_size, img_size // 2),  # Top-right
        (0, img_size // 2, img_size // 2, img_size),  # Bottom-left
        (img_size // 2, img_size // 2, img_size, img_size)  # Bottom-right
    ]
    
    for i, idx in enumerate(indices):
        # Load image without augmentation
        img = cv2.imread(dataset.img_files[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Load labels
        label_path = dataset.label_files[idx]
        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    data = line.strip().split()
                    if len(data) == 5:
                        labels.append([float(x) for x in data])
        
        if len(labels) == 0:
            continue
        
        labels = np.array(labels)
        
        # Resize image to quarter size
        h, w = img.shape[:2]
        target_h, target_w = img_size // 2, img_size // 2
        img_resized = cv2.resize(img, (target_w, target_h))
        
        # Place in mosaic
        x1, y1, x2, y2 = positions[i]
        mosaic_img[y1:y2, x1:x2] = img_resized
        
        # Adjust labels for mosaic position
        for label in labels:
            cls, x, y, w_box, h_box = label
            
            # Convert to absolute coordinates
            x_abs = x * target_w
            y_abs = y * target_h
            w_abs = w_box * target_w
            h_abs = h_box * target_h
            
            # Offset to mosaic position
            x_abs += x1
            y_abs += y1
            
            # Convert back to relative coordinates
            x_new = x_abs / img_size
            y_new = y_abs / img_size
            w_new = w_abs / img_size
            h_new = h_abs / img_size
            
            # Only keep if center is within bounds
            if 0 < x_new < 1 and 0 < y_new < 1:
                mosaic_labels.append([cls, x_new, y_new, w_new, h_new])
    
    mosaic_labels = np.array(mosaic_labels) if len(mosaic_labels) > 0 else np.zeros((0, 5))
    
    return mosaic_img, mosaic_labels


def create_dataloader(
    data_path: str,
    split: str,
    batch_size: int,
    img_size: int,
    config: Dict,
    workers: int = 4,
    shuffle: bool = True,
    augment: bool = True,
    cache_images: bool = False
) -> DataLoader:
    """
    Create a DataLoader for training or validation.
    
    Args:
        data_path: Path to dataset
        split: 'train', 'valid', or 'test'
        batch_size: Batch size
        img_size: Image size
        config: Configuration dictionary
        workers: Number of workers
        shuffle: Whether to shuffle
        augment: Whether to apply augmentation
        cache_images: Cache images in memory
    
    Returns:
        DataLoader instance
    """
    dataset = SkyFusionDataset(
        data_path=data_path,
        split=split,
        img_size=img_size,
        augment=augment,
        config=config,
        cache_images=cache_images
    )
    
    def collate_fn(batch):
        """Custom collate function to handle variable number of labels."""
        imgs, labels, paths = zip(*batch)
        
        # Stack images
        imgs = torch.stack(imgs, 0)
        
        # Add batch index to labels
        for i, label in enumerate(labels):
            if label.shape[0] > 0:
                batch_idx = torch.full((label.shape[0], 1), i)
                labels = list(labels)
                labels[i] = torch.cat([batch_idx, label], 1)
        
        # Concatenate all labels
        labels = [l for l in labels if l.shape[0] > 0]
        if len(labels) > 0:
            labels = torch.cat(labels, 0)
        else:
            labels = torch.zeros((0, 6))
        
        return imgs, labels, paths
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=split == 'train'
    )
    
    return dataloader


def load_data_yaml(data_path: str) -> Dict:
    """Load and parse data.yaml file."""
    yaml_path = Path(data_path) / 'data.yaml'
    with open(yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)
    return data_config


if __name__ == "__main__":
    # Test dataset loading
    print("Testing SkyFusion dataset loading...")
    
    config = {
        'training': {
            'augmentation': {
                'fliplr': 0.5,
                'flipud': 0.0,
                'degrees': 10,
                'translate': 0.1,
                'scale': 0.5,
                'hsv_h': 0.015,
                'hsv_s': 0.7,
                'hsv_v': 0.4
            }
        }
    }
    
    # Create dataset
    dataset = SkyFusionDataset(
        data_path='./skyfusion',
        split='train',
        img_size=640,
        augment=True,
        config=config
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Test loading a sample
    img, labels, path = dataset[0]
    print(f"Image shape: {img.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Image path: {path}")
    print(f"First few labels:\n{labels[:5]}")
    
    # Test dataloader
    dataloader = create_dataloader(
        data_path='./skyfusion',
        split='train',
        batch_size=4,
        img_size=640,
        config=config,
        workers=2,
        shuffle=True
    )
    
    print(f"\nDataLoader created with {len(dataloader)} batches")
    
    # Test one batch
    for imgs, labels, paths in dataloader:
        print(f"Batch images shape: {imgs.shape}")
        print(f"Batch labels shape: {labels.shape}")
        print(f"Number of paths: {len(paths)}")
        break
    
    print("\nDataset testing completed successfully!")
