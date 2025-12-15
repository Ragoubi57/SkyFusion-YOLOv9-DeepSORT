"""
Evaluation module for YOLOv9 on SkyFusion test set.
Includes metrics computation, visualization, and analysis.
"""

import os
import yaml
import torch
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import json

from utils import (
    plot_confusion_matrix,
    plot_pr_curve,
    draw_bounding_boxes,
    visualize_predictions,
    save_metrics_json,
    print_metrics_table,
    xywh_to_xyxy
)


class YOLOv9Evaluator:
    """Evaluator class for YOLOv9 model on SkyFusion dataset."""
    
    def __init__(
        self,
        weights_path: str,
        config_path: str = 'config.yaml',
        kaggle: bool = False
    ):
        """
        Initialize evaluator.
        
        Args:
            weights_path: Path to trained model weights
            config_path: Path to configuration file
            kaggle: Whether running on Kaggle
        """
        self.weights_path = weights_path
        self.kaggle = kaggle
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load model
        from ultralytics import YOLO
        self.model = YOLO(weights_path)
        print(f"Loaded model from {weights_path}")
        
        # Get dataset info
        self.dataset_config = self.config['dataset']
        self.class_names = self.dataset_config['names']
        self.num_classes = self.dataset_config['nc']
        
        # Setup paths
        if kaggle:
            self.data_path = self.config['kaggle'].get('dataset_path', '/kaggle/input/skyfusion')
            self.output_dir = Path(self.config['kaggle'].get('output_path', '/kaggle/working')) / 'evaluation'
        else:
            self.data_path = self.dataset_config.get('path', './skyfusion')
            self.output_dir = Path(self.config['paths'].get('test_dir', './runs/test'))
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {self.output_dir}")
        
        # Evaluation config
        self.eval_config = self.config.get('evaluation', {})
    
    def evaluate(self, split: str = 'test') -> Dict:
        """
        Evaluate model on test/validation set.
        
        Args:
            split: Dataset split ('test' or 'valid')
        
        Returns:
            Dictionary of evaluation metrics
        """
        print("\n" + "="*70)
        print(f" " * 20 + f"EVALUATING ON {split.upper()} SET")
        print("="*70 + "\n")
        
        # Prepare data path
        data_yaml = Path(self.data_path) / 'data.yaml'
        
        if not data_yaml.exists():
            raise FileNotFoundError(f"data.yaml not found at {data_yaml}")
        
        # Run validation (works for both test and valid)
        val_args = {
            'data': str(data_yaml),
            'split': split,
            'imgsz': self.config['model'].get('input_size', 640),
            'conf': self.eval_config.get('conf_threshold', 0.25),
            'iou': self.eval_config.get('iou_threshold', 0.45),
            'max_det': self.eval_config.get('max_det', 300),
            'batch': self.config['training'].get('batch_size', 8),
            'device': self.config['training'].get('device', '0'),
            'plots': self.eval_config.get('plots', True),
            'save_json': self.eval_config.get('save_json', True),
            'save_txt': self.eval_config.get('save_txt', True),
        }
        
        print("Evaluation parameters:")
        for key, value in val_args.items():
            print(f"  {key}: {value}")
        print()
        
        # Run evaluation
        results = self.model.val(**val_args)
        
        # Extract metrics
        metrics = self._extract_metrics(results)
        
        # Save metrics
        metrics_file = self.output_dir / f'{split}_metrics.json'
        save_metrics_json(metrics, str(metrics_file))
        
        # Print metrics
        print_metrics_table(metrics)
        
        return metrics, results
    
    def _extract_metrics(self, results) -> Dict:
        """Extract metrics from validation results."""
        metrics = {
            'mAP@0.5': float(results.box.map50),
            'mAP@0.5:0.95': float(results.box.map),
            'mAP@0.75': float(results.box.map75),
            'precision': float(results.box.mp),
            'recall': float(results.box.mr),
        }
        
        # Per-class metrics
        if hasattr(results.box, 'ap_class_index'):
            per_class_metrics = {}
            for i, class_idx in enumerate(results.box.ap_class_index):
                class_name = self.class_names[int(class_idx)]
                per_class_metrics[class_name] = {
                    'mAP@0.5': float(results.box.ap50[i]) if i < len(results.box.ap50) else 0.0,
                    'mAP@0.5:0.95': float(results.box.ap[i]) if i < len(results.box.ap) else 0.0,
                }
            metrics['per_class'] = per_class_metrics
        
        return metrics
    
    def visualize_predictions(
        self,
        split: str = 'test',
        num_samples: int = 10,
        save: bool = True
    ):
        """
        Visualize predictions on sample images.
        
        Args:
            split: Dataset split
            num_samples: Number of samples to visualize
            save: Whether to save visualizations
        """
        print(f"\nVisualizing predictions on {num_samples} {split} images...")
        
        # Get image paths
        img_dir = Path(self.data_path) / split / 'images'
        img_files = sorted(list(img_dir.glob('*.jpg')))[:num_samples]
        
        # Create output directory
        vis_dir = self.output_dir / 'visualizations'
        vis_dir.mkdir(exist_ok=True)
        
        # Process each image
        for i, img_path in enumerate(tqdm(img_files, desc="Visualizing")):
            # Run inference
            results = self.model.predict(
                source=str(img_path),
                conf=self.eval_config.get('conf_threshold', 0.25),
                iou=self.eval_config.get('iou_threshold', 0.45),
                max_det=self.eval_config.get('max_det', 300),
                verbose=False
            )[0]
            
            # Load image
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Extract predictions
            if len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()
                scores = results.boxes.conf.cpu().numpy()
                class_ids = results.boxes.cls.cpu().numpy()
            else:
                boxes = np.array([])
                scores = np.array([])
                class_ids = np.array([])
            
            # Draw predictions
            img_with_boxes = draw_bounding_boxes(
                img,
                boxes,
                scores,
                class_ids,
                self.class_names,
                line_thickness=2
            )
            
            # Save
            if save:
                save_path = vis_dir / f'{img_path.stem}_pred.jpg'
                img_bgr = cv2.cvtColor(img_with_boxes, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(save_path), img_bgr)
        
        print(f"Visualizations saved to {vis_dir}")
    
    def analyze_errors(self, split: str = 'test'):
        """
        Analyze model errors and failure cases.
        
        Args:
            split: Dataset split
        """
        print(f"\nAnalyzing errors on {split} set...")
        
        # Get predictions
        img_dir = Path(self.data_path) / split / 'images'
        label_dir = Path(self.data_path) / split / 'labels'
        
        img_files = sorted(list(img_dir.glob('*.jpg')))
        
        error_analysis = {
            'false_positives': [],
            'false_negatives': [],
            'misclassifications': [],
            'low_confidence': []
        }
        
        conf_threshold = self.eval_config.get('conf_threshold', 0.25)
        
        print(f"Analyzing {len(img_files)} images...")
        
        for img_path in tqdm(img_files[:100], desc="Analyzing"):  # Limit to 100 for speed
            # Load ground truth
            label_path = label_dir / f'{img_path.stem}.txt'
            gt_boxes = []
            if label_path.exists():
                with open(label_path, 'r') as f:
                    for line in f.readlines():
                        data = [float(x) for x in line.strip().split()]
                        if len(data) == 5:
                            gt_boxes.append(data)
            
            # Run inference
            results = self.model.predict(
                source=str(img_path),
                conf=conf_threshold,
                verbose=False
            )[0]
            
            # Extract predictions
            pred_boxes = []
            if len(results.boxes) > 0:
                for box, score, cls in zip(
                    results.boxes.xyxy.cpu().numpy(),
                    results.boxes.conf.cpu().numpy(),
                    results.boxes.cls.cpu().numpy()
                ):
                    pred_boxes.append({
                        'box': box,
                        'score': score,
                        'class': int(cls)
                    })
            
            # Analyze
            if len(pred_boxes) > len(gt_boxes):
                error_analysis['false_positives'].append(str(img_path))
            elif len(pred_boxes) < len(gt_boxes):
                error_analysis['false_negatives'].append(str(img_path))
            
            # Check low confidence
            for pred in pred_boxes:
                if pred['score'] < 0.5:
                    error_analysis['low_confidence'].append({
                        'image': str(img_path),
                        'score': float(pred['score']),
                        'class': self.class_names[pred['class']]
                    })
        
        # Print summary
        print("\nError Analysis Summary:")
        print(f"  False Positives: {len(error_analysis['false_positives'])} images")
        print(f"  False Negatives: {len(error_analysis['false_negatives'])} images")
        print(f"  Low Confidence Detections: {len(error_analysis['low_confidence'])}")
        
        # Save analysis
        analysis_file = self.output_dir / 'error_analysis.json'
        with open(analysis_file, 'w') as f:
            json.dump(error_analysis, f, indent=4)
        print(f"\nError analysis saved to {analysis_file}")
        
        return error_analysis
    
    def benchmark_speed(self, num_iterations: int = 100):
        """
        Benchmark inference speed.
        
        Args:
            num_iterations: Number of iterations to benchmark
        """
        print(f"\nBenchmarking inference speed ({num_iterations} iterations)...")
        
        # Create dummy input
        img_size = self.config['model'].get('input_size', 640)
        dummy_img = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
        
        # Warmup
        for _ in range(10):
            _ = self.model.predict(source=dummy_img, verbose=False)
        
        # Benchmark
        import time
        times = []
        
        for _ in tqdm(range(num_iterations), desc="Benchmarking"):
            start = time.time()
            _ = self.model.predict(source=dummy_img, verbose=False)
            times.append(time.time() - start)
        
        # Compute statistics
        times = np.array(times) * 1000  # Convert to ms
        
        speed_metrics = {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'fps': float(1000 / np.mean(times))
        }
        
        print("\nSpeed Benchmark Results:")
        print_metrics_table(speed_metrics)
        
        # Save
        speed_file = self.output_dir / 'speed_benchmark.json'
        save_metrics_json(speed_metrics, str(speed_file))
        
        return speed_metrics


def evaluate_model(
    weights_path: str,
    config_path: str = 'config.yaml',
    kaggle: bool = False,
    split: str = 'test',
    visualize: bool = True,
    analyze_errors: bool = True,
    benchmark: bool = True
):
    """
    Complete evaluation pipeline.
    
    Args:
        weights_path: Path to model weights
        config_path: Path to configuration file
        kaggle: Whether running on Kaggle
        split: Dataset split to evaluate
        visualize: Whether to visualize predictions
        analyze_errors: Whether to analyze errors
        benchmark: Whether to benchmark speed
    """
    # Initialize evaluator
    evaluator = YOLOv9Evaluator(
        weights_path=weights_path,
        config_path=config_path,
        kaggle=kaggle
    )
    
    # Evaluate
    metrics, results = evaluator.evaluate(split=split)
    
    # Visualize
    if visualize:
        evaluator.visualize_predictions(split=split, num_samples=10)
    
    # Analyze errors
    if analyze_errors:
        error_analysis = evaluator.analyze_errors(split=split)
    
    # Benchmark
    if benchmark:
        speed_metrics = evaluator.benchmark_speed(num_iterations=100)
    
    return evaluator, metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate YOLOv9 on SkyFusion dataset')
    parser.add_argument(
        '--weights',
        type=str,
        required=True,
        help='Path to model weights'
    )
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
        '--split',
        type=str,
        default='test',
        choices=['test', 'valid'],
        help='Dataset split to evaluate'
    )
    parser.add_argument(
        '--no-visualize',
        action='store_true',
        help='Skip visualization'
    )
    parser.add_argument(
        '--no-errors',
        action='store_true',
        help='Skip error analysis'
    )
    parser.add_argument(
        '--no-benchmark',
        action='store_true',
        help='Skip speed benchmark'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print(" " * 15 + "YOLOv9 SKYFUSION EVALUATION")
    print("="*70)
    print(f"Weights: {args.weights}")
    print(f"Configuration: {args.config}")
    print(f"Split: {args.split}")
    print(f"Kaggle Mode: {args.kaggle}")
    print("="*70 + "\n")
    
    # Evaluate
    evaluator, metrics = evaluate_model(
        weights_path=args.weights,
        config_path=args.config,
        kaggle=args.kaggle,
        split=args.split,
        visualize=not args.no_visualize,
        analyze_errors=not args.no_errors,
        benchmark=not args.no_benchmark
    )
    
    print("\n" + "="*70)
    print(" " * 20 + "EVALUATION COMPLETE!")
    print("="*70)
