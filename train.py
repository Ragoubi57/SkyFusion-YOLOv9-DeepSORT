"""
Training module for YOLOv9 on SkyFusion aerial object detection dataset.
Includes training loop, validation, metrics logging, and checkpointing.
Optimized for Kaggle GPUs with memory-efficient training.
"""

import os
import sys
import yaml
import torch
import time
import json
from pathlib import Path
from typing import Dict, Optional
from tqdm import tqdm
import numpy as np

# Import custom modules
from model import setup_yolov9_model, get_training_args, prepare_data_yaml, print_model_summary
from utils import plot_training_curves, save_metrics_json, print_metrics_table


class YOLOv9Trainer:
    """Trainer class for YOLOv9 model on SkyFusion dataset."""
    
    def __init__(self, config_path: str = 'config.yaml', kaggle: bool = False):
        """
        Initialize trainer.
        
        Args:
            config_path: Path to configuration YAML file
            kaggle: Whether running on Kaggle
        """
        self.kaggle = kaggle
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Update config for Kaggle if needed
        if kaggle:
            self._setup_kaggle_paths()
        
        # Prepare data.yaml
        self.data_yaml = prepare_data_yaml(self.config, kaggle=kaggle)
        
        # Setup model
        self.model, self.model_config = setup_yolov9_model(
            self.config,
            num_classes=self.config['dataset']['nc'],
            pretrained=self.config['model'].get('pretrained', True),
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        # Print model summary
        print_model_summary(self.model, self.config)
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'mAP50': [],
            'mAP50-95': [],
            'precision': [],
            'recall': [],
            'epoch_time': []
        }
        
        # Paths
        self.project_dir = self._get_project_dir()
        self.weights_dir = Path(self.project_dir) / 'weights'
        self.logs_dir = Path(self.project_dir) / 'logs'
        
        # Create directories
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nProject directory: {self.project_dir}")
        print(f"Weights directory: {self.weights_dir}")
        print(f"Logs directory: {self.logs_dir}")
    
    def _setup_kaggle_paths(self):
        """Setup paths for Kaggle environment."""
        kaggle_config = self.config.get('kaggle', {})
        
        # Update dataset path
        dataset_path = kaggle_config.get('dataset_path', '/kaggle/input/skyfusion')
        self.config['dataset']['path'] = dataset_path
        
        # Update output path
        output_path = kaggle_config.get('output_path', '/kaggle/working')
        self.config['paths']['project_dir'] = output_path
        
        print(f"Kaggle mode enabled")
        print(f"Dataset path: {dataset_path}")
        print(f"Output path: {output_path}")
    
    def _get_project_dir(self) -> str:
        """Get project directory path."""
        if self.kaggle:
            return self.config['kaggle'].get('output_path', '/kaggle/working')
        else:
            return self.config['paths'].get('project_dir', './runs')
    
    def train(self):
        """
        Train the YOLOv9 model.
        
        This method uses the ultralytics YOLO train method which handles:
        - Data loading
        - Training loop
        - Validation
        - Metric computation
        - Checkpointing
        """
        print("\n" + "="*70)
        print(" " * 20 + "STARTING TRAINING")
        print("="*70 + "\n")
        
        # Get training arguments
        train_args = get_training_args(self.config, self.data_yaml)
        
        print("Training Arguments:")
        for key, value in train_args.items():
            print(f"  {key}: {value}")
        print()
        
        # Start training
        start_time = time.time()
        
        try:
            results = self.model.train(**train_args)
            
            training_time = time.time() - start_time
            print(f"\nTraining completed in {training_time / 3600:.2f} hours")
            
            # Save final model
            self._save_final_model(results)
            
            # Extract and save metrics
            self._extract_metrics(results)
            
            # Plot training curves
            self._plot_training_results()
            
            return results
            
        except Exception as e:
            print(f"\nError during training: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def _save_final_model(self, results):
        """Save the final trained model."""
        try:
            # The best model is automatically saved by ultralytics
            best_weights = Path(results.save_dir) / 'weights' / 'best.pt'
            last_weights = Path(results.save_dir) / 'weights' / 'last.pt'
            
            # Copy to project weights directory
            import shutil
            if best_weights.exists():
                shutil.copy(best_weights, self.weights_dir / 'best.pt')
                print(f"Best model saved to {self.weights_dir / 'best.pt'}")
            
            if last_weights.exists():
                shutil.copy(last_weights, self.weights_dir / 'last.pt')
                print(f"Last model saved to {self.weights_dir / 'last.pt'}")
            
        except Exception as e:
            print(f"Error saving final model: {e}")
    
    def _extract_metrics(self, results):
        """Extract metrics from training results."""
        try:
            # Ultralytics saves metrics in results.save_dir
            results_csv = Path(results.save_dir) / 'results.csv'
            
            if results_csv.exists():
                import pandas as pd
                df = pd.read_csv(results_csv)
                
                # Extract metrics (column names may vary)
                metrics = {}
                
                # Common column mappings
                col_mapping = {
                    'train/box_loss': 'train_loss',
                    'val/box_loss': 'val_loss',
                    'metrics/mAP50(B)': 'mAP50',
                    'metrics/mAP50-95(B)': 'mAP50-95',
                    'metrics/precision(B)': 'precision',
                    'metrics/recall(B)': 'recall',
                }
                
                for csv_col, metric_name in col_mapping.items():
                    if csv_col in df.columns:
                        metrics[metric_name] = df[csv_col].dropna().tolist()
                
                # Save metrics
                metrics_file = self.logs_dir / 'training_metrics.json'
                save_metrics_json(metrics, str(metrics_file))
                
                # Update history
                self.history.update(metrics)
                
                # Print final metrics
                print("\nFinal Training Metrics:")
                print_metrics_table({
                    'Final Train Loss': metrics.get('train_loss', [0])[-1],
                    'Final Val Loss': metrics.get('val_loss', [0])[-1],
                    'Final mAP@0.5': metrics.get('mAP50', [0])[-1],
                    'Final mAP@0.5:0.95': metrics.get('mAP50-95', [0])[-1],
                    'Final Precision': metrics.get('precision', [0])[-1],
                    'Final Recall': metrics.get('recall', [0])[-1],
                })
            
        except Exception as e:
            print(f"Error extracting metrics: {e}")
    
    def _plot_training_results(self):
        """Plot training curves."""
        try:
            if len(self.history.get('train_loss', [])) > 0:
                plot_path = self.logs_dir / 'training_curves.png'
                plot_training_curves(
                    self.history,
                    save_path=str(plot_path),
                    show=False
                )
                print(f"Training curves saved to {plot_path}")
        except Exception as e:
            print(f"Error plotting training results: {e}")
    
    def validate(self, weights_path: Optional[str] = None):
        """
        Validate the model on validation set.
        
        Args:
            weights_path: Path to model weights (default: use current model)
        """
        print("\n" + "="*70)
        print(" " * 20 + "VALIDATION")
        print("="*70 + "\n")
        
        val_config = self.config.get('validation', {})
        
        # Load weights if provided
        if weights_path and os.path.exists(weights_path):
            from ultralytics import YOLO
            model = YOLO(weights_path)
            print(f"Loaded weights from {weights_path}")
        else:
            model = self.model
        
        # Validate
        val_args = {
            'data': self.data_yaml,
            'imgsz': self.config['model'].get('input_size', 640),
            'conf': val_config.get('conf_threshold', 0.001),
            'iou': val_config.get('iou_threshold', 0.7),
            'max_det': val_config.get('max_det', 300),
            'batch': self.config['training'].get('batch_size', 8),
            'device': self.config['training'].get('device', '0'),
            'plots': True,
            'save_json': True,
        }
        
        results = model.val(**val_args)
        
        print("\nValidation Results:")
        print_metrics_table({
            'mAP@0.5': results.box.map50,
            'mAP@0.5:0.95': results.box.map,
            'Precision': results.box.mp,
            'Recall': results.box.mr,
        })
        
        return results
    
    def resume_training(self, weights_path: str):
        """
        Resume training from checkpoint.
        
        Args:
            weights_path: Path to checkpoint weights
        """
        print(f"\nResuming training from {weights_path}")
        
        from ultralytics import YOLO
        self.model = YOLO(weights_path)
        
        # Train with resume=True
        train_args = get_training_args(self.config, self.data_yaml)
        train_args['resume'] = True
        
        results = self.model.train(**train_args)
        
        return results


def train_yolov9(
    config_path: str = 'config.yaml',
    kaggle: bool = False,
    resume: Optional[str] = None
):
    """
    Main training function.
    
    Args:
        config_path: Path to configuration file
        kaggle: Whether running on Kaggle
        resume: Path to checkpoint to resume from
    """
    # Initialize trainer
    trainer = YOLOv9Trainer(config_path=config_path, kaggle=kaggle)
    
    # Train or resume
    if resume and os.path.exists(resume):
        results = trainer.resume_training(resume)
    else:
        results = trainer.train()
    
    # Validate final model
    best_weights = trainer.weights_dir / 'best.pt'
    if best_weights.exists():
        trainer.validate(str(best_weights))
    
    return trainer, results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train YOLOv9 on SkyFusion dataset')
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--kaggle',
        action='store_true',
        help='Run in Kaggle mode'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume training'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print(" " * 15 + "YOLOv9 SKYFUSION TRAINING")
    print("="*70)
    print(f"Configuration: {args.config}")
    print(f"Kaggle Mode: {args.kaggle}")
    print(f"Resume: {args.resume if args.resume else 'False'}")
    print("="*70 + "\n")
    
    # Check CUDA availability
    if torch.cuda.is_available():
        print(f"CUDA Available: Yes")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB\n")
    else:
        print("CUDA Available: No (training on CPU will be slow)\n")
    
    # Train
    trainer, results = train_yolov9(
        config_path=args.config,
        kaggle=args.kaggle,
        resume=args.resume
    )
    
    print("\n" + "="*70)
    print(" " * 20 + "TRAINING COMPLETE!")
    print("="*70)
