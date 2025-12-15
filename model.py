"""
YOLOv9 model configuration and setup for SkyFusion aerial object detection.
Optimized for Kaggle T4/P100 GPUs with memory-efficient training.
"""

import os
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Optional, Tuple
import yaml


def setup_yolov9_model(
    config: Dict,
    num_classes: int = 3,
    pretrained: bool = True,
    device: str = 'cuda'
) -> Tuple:
    """
    Set up YOLOv9 model for fine-tuning.
    
    Args:
        config: Configuration dictionary
        num_classes: Number of classes in dataset
        pretrained: Whether to use pretrained weights
        device: Device to use ('cuda' or 'cpu')
    
    Returns:
        Tuple of (model, model_config)
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError(
            "ultralytics package not found. Install with: pip install ultralytics"
        )
    
    model_config = config.get('model', {})
    model_name = model_config.get('name', 'yolov9c')
    weights_path = model_config.get('weights', f'{model_name}.pt')
    
    print(f"Loading YOLOv9 model: {model_name}")
    print(f"Pretrained: {pretrained}")
    print(f"Number of classes: {num_classes}")
    print(f"Device: {device}")
    
    # Initialize model
    if pretrained and os.path.exists(weights_path):
        print(f"Loading pretrained weights from {weights_path}")
        model = YOLO(weights_path)
    else:
        print(f"Downloading pretrained weights for {model_name}")
        model = YOLO(f'{model_name}.pt')
    
    # Move to device
    if device == 'cuda' and torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("Using CPU")
        device = 'cpu'
    
    return model, model_config


def get_training_args(config: Dict, data_yaml: str) -> Dict:
    """
    Get training arguments for YOLOv9 from config.
    
    Args:
        config: Configuration dictionary
        data_yaml: Path to data.yaml file
    
    Returns:
        Dictionary of training arguments
    """
    train_config = config.get('training', {})
    model_config = config.get('model', {})
    aug_config = train_config.get('augmentation', {})
    val_config = config.get('validation', {})
    paths_config = config.get('paths', {})
    kaggle_config = config.get('kaggle', {})
    opt_config = config.get('optimization', {})
    
    # Determine project directory
    if kaggle_config.get('enabled', False):
        project_dir = kaggle_config.get('output_path', '/kaggle/working')
    else:
        project_dir = paths_config.get('project_dir', './runs')
    
    # Build training arguments
    args = {
        # Data
        'data': data_yaml,
        
        # Model
        'imgsz': model_config.get('input_size', 640),
        
        # Training
        'epochs': train_config.get('epochs', 100),
        'batch': train_config.get('batch_size', 8),
        'workers': train_config.get('workers', 2),
        'device': train_config.get('device', '0'),
        
        # Optimizer
        'optimizer': train_config.get('optimizer', 'AdamW'),
        'lr0': train_config.get('learning_rate', 0.001),
        'lrf': 0.01,  # Final learning rate (lr0 * lrf)
        'momentum': train_config.get('momentum', 0.937),
        'weight_decay': train_config.get('weight_decay', 0.0005),
        
        # Scheduler
        'warmup_epochs': train_config.get('warmup_epochs', 3),
        'warmup_momentum': train_config.get('warmup_momentum', 0.8),
        'warmup_bias_lr': train_config.get('warmup_bias_lr', 0.1),
        
        # Loss
        'box': train_config.get('box_loss', 7.5),
        'cls': train_config.get('cls_loss', 0.5),
        'dfl': train_config.get('dfl_loss', 1.5),
        
        # Augmentation
        'hsv_h': aug_config.get('hsv_h', 0.015),
        'hsv_s': aug_config.get('hsv_s', 0.7),
        'hsv_v': aug_config.get('hsv_v', 0.4),
        'degrees': aug_config.get('degrees', 10.0),
        'translate': aug_config.get('translate', 0.1),
        'scale': aug_config.get('scale', 0.5),
        'shear': aug_config.get('shear', 0.0),
        'perspective': aug_config.get('perspective', 0.0),
        'flipud': aug_config.get('flipud', 0.0),
        'fliplr': aug_config.get('fliplr', 0.5),
        'mosaic': aug_config.get('mosaic', 1.0),
        'mixup': aug_config.get('mixup', 0.1),
        'copy_paste': aug_config.get('copy_paste', 0.0),
        
        # Validation
        'val': True,
        'conf': val_config.get('conf_threshold', 0.001),
        'iou': val_config.get('iou_threshold', 0.7),
        'max_det': val_config.get('max_det', 300),
        
        # Checkpointing
        'save': True,
        'save_period': train_config.get('save_period', 10),
        'project': project_dir,
        'name': 'yolov9_skyfusion',
        'exist_ok': True,
        
        # Optimization
        'amp': train_config.get('amp', True),
        'cache': opt_config.get('cache_images', False),
        'rect': opt_config.get('rect_training', False),
        'multi_scale': train_config.get('multi_scale', True),
        
        # Early stopping
        'patience': train_config.get('patience', 50),
        
        # Regularization
        'dropout': train_config.get('dropout', 0.0),
        'label_smoothing': train_config.get('label_smoothing', 0.0),
        
        # Logging
        'verbose': True,
        'plots': True,
    }
    
    return args


def prepare_data_yaml(config: Dict, kaggle: bool = False) -> str:
    """
    Prepare data.yaml file with correct paths.
    
    Args:
        config: Configuration dictionary
        kaggle: Whether running on Kaggle
    
    Returns:
        Path to data.yaml file
    """
    dataset_config = config.get('dataset', {})
    
    if kaggle:
        data_path = config.get('kaggle', {}).get('dataset_path', '/kaggle/input/skyfusion')
    else:
        data_path = dataset_config.get('path', './skyfusion')
    
    data_yaml_path = Path(data_path) / 'data.yaml'
    
    # Create custom data.yaml if needed
    if not data_yaml_path.exists():
        data_yaml_content = {
            'path': str(data_path),
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',
            'nc': dataset_config.get('nc', 3),
            'names': dataset_config.get('names', ['Aircraft', 'ship', 'vehicle'])
        }
        
        os.makedirs(data_yaml_path.parent, exist_ok=True)
        with open(data_yaml_path, 'w') as f:
            yaml.dump(data_yaml_content, f)
        
        print(f"Created data.yaml at {data_yaml_path}")
    
    return str(data_yaml_path)


def calculate_optimal_batch_size(
    model_name: str = 'yolov9c',
    img_size: int = 640,
    gpu_memory_gb: float = 16.0
) -> int:
    """
    Calculate optimal batch size based on GPU memory.
    
    Args:
        model_name: YOLOv9 model variant
        img_size: Input image size
        gpu_memory_gb: Available GPU memory in GB
    
    Returns:
        Recommended batch size
    """
    # Approximate memory usage per image (in GB)
    memory_per_image = {
        'yolov9t': 0.3,
        'yolov9s': 0.4,
        'yolov9m': 0.6,
        'yolov9c': 0.8,
        'yolov9e': 1.2
    }
    
    base_memory = memory_per_image.get(model_name, 0.8)
    
    # Adjust for image size
    size_factor = (img_size / 640) ** 2
    memory_per_img = base_memory * size_factor
    
    # Reserve memory for model and overhead (30%)
    available_memory = gpu_memory_gb * 0.7
    
    # Calculate batch size
    batch_size = int(available_memory / memory_per_img)
    batch_size = max(1, min(batch_size, 32))  # Clamp between 1 and 32
    
    print(f"Recommended batch size for {model_name} with {img_size}px images: {batch_size}")
    print(f"Estimated memory per image: {memory_per_img:.2f} GB")
    print(f"Available memory: {available_memory:.2f} GB")
    
    return batch_size


def get_model_info(model) -> Dict:
    """
    Get information about the model.
    
    Args:
        model: YOLO model
    
    Returns:
        Dictionary with model information
    """
    try:
        info = {
            'model_name': model.model_name if hasattr(model, 'model_name') else 'yolov9',
            'num_parameters': sum(p.numel() for p in model.model.parameters()),
            'num_trainable': sum(p.numel() for p in model.model.parameters() if p.requires_grad),
        }
        
        if torch.cuda.is_available():
            info['device'] = torch.cuda.get_device_name(0)
            info['gpu_memory_gb'] = torch.cuda.get_device_properties(0).total_memory / 1e9
        else:
            info['device'] = 'CPU'
            info['gpu_memory_gb'] = 0
        
        return info
    except Exception as e:
        print(f"Error getting model info: {e}")
        return {}


def print_model_summary(model, config: Dict):
    """
    Print model summary and configuration.
    
    Args:
        model: YOLO model
        config: Configuration dictionary
    """
    print("\n" + "="*70)
    print(" " * 20 + "YOLOv9 MODEL SUMMARY")
    print("="*70)
    
    info = get_model_info(model)
    
    print(f"\nModel Configuration:")
    print(f"  Model Name: {config.get('model', {}).get('name', 'yolov9c')}")
    print(f"  Input Size: {config.get('model', {}).get('input_size', 640)}px")
    print(f"  Number of Classes: {config.get('dataset', {}).get('nc', 3)}")
    print(f"  Class Names: {config.get('dataset', {}).get('names', [])}")
    
    if info:
        print(f"\nModel Parameters:")
        print(f"  Total Parameters: {info.get('num_parameters', 0):,}")
        print(f"  Trainable Parameters: {info.get('num_trainable', 0):,}")
        
        print(f"\nDevice Information:")
        print(f"  Device: {info.get('device', 'Unknown')}")
        if 'gpu_memory_gb' in info and info['gpu_memory_gb'] > 0:
            print(f"  GPU Memory: {info['gpu_memory_gb']:.2f} GB")
    
    train_config = config.get('training', {})
    print(f"\nTraining Configuration:")
    print(f"  Epochs: {train_config.get('epochs', 100)}")
    print(f"  Batch Size: {train_config.get('batch_size', 8)}")
    print(f"  Learning Rate: {train_config.get('learning_rate', 0.001)}")
    print(f"  Optimizer: {train_config.get('optimizer', 'AdamW')}")
    print(f"  Mixed Precision: {train_config.get('amp', True)}")
    print(f"  Multi-Scale Training: {train_config.get('multi_scale', True)}")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    print("Testing YOLOv9 model setup...")
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Calculate optimal batch size
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        batch_size = calculate_optimal_batch_size('yolov9c', 640, gpu_memory)
    
    # Test data.yaml preparation
    data_yaml = prepare_data_yaml(config, kaggle=False)
    print(f"Data YAML path: {data_yaml}")
    
    # Test training args generation
    train_args = get_training_args(config, data_yaml)
    print("\nTraining Arguments:")
    for key, value in list(train_args.items())[:10]:
        print(f"  {key}: {value}")
    print(f"  ... and {len(train_args) - 10} more arguments")
    
    print("\nModel setup testing completed!")
