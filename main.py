"""
Main script for orchestrating the complete YOLOv9 SkyFusion pipeline.
Can run training, evaluation, and inference in sequence or separately.
"""

import os
import sys
import yaml
import argparse
from pathlib import Path

# Import pipeline modules
from train import train_yolov9
from evaluate import evaluate_model
from inference import run_inference


def setup_environment():
    """Setup environment and check dependencies."""
    print("Checking environment...")
    
    # Check Python version
    import sys
    print(f"Python version: {sys.version}")
    
    # Check PyTorch
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("WARNING: PyTorch not installed")
    
    # Check ultralytics
    try:
        import ultralytics
        print(f"Ultralytics version: {ultralytics.__version__}")
    except ImportError:
        print("WARNING: Ultralytics not installed")
        print("Install with: pip install ultralytics")
    
    print()


def run_full_pipeline(
    config_path: str = 'config.yaml',
    kaggle: bool = False,
    skip_training: bool = False,
    skip_evaluation: bool = False,
    weights_path: str = None
):
    """
    Run the complete pipeline: training, evaluation, and inference.
    
    Args:
        config_path: Path to configuration file
        kaggle: Whether running on Kaggle
        skip_training: Skip training step
        skip_evaluation: Skip evaluation step
        weights_path: Path to pretrained weights (if skipping training)
    """
    print("="*70)
    print(" " * 10 + "YOLOV9 SKYFUSION COMPLETE PIPELINE")
    print("="*70)
    print(f"Configuration: {config_path}")
    print(f"Kaggle Mode: {kaggle}")
    print("="*70 + "\n")
    
    # Setup environment
    setup_environment()
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Determine output directory
    if kaggle:
        output_dir = config['kaggle'].get('output_path', '/kaggle/working')
    else:
        output_dir = config['paths'].get('project_dir', './runs')
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # STEP 1: Training
    if not skip_training:
        print("\n" + "="*70)
        print(" " * 25 + "STEP 1: TRAINING")
        print("="*70 + "\n")
        
        trainer, results = train_yolov9(
            config_path=config_path,
            kaggle=kaggle
        )
        
        # Get best weights
        weights_path = str(trainer.weights_dir / 'best.pt')
        
        print(f"\nTraining complete! Best weights: {weights_path}")
    
    else:
        print("\n" + "="*70)
        print(" " * 20 + "SKIPPING TRAINING")
        print("="*70)
        
        if weights_path is None or not os.path.exists(weights_path):
            print(f"ERROR: Weights path not provided or doesn't exist: {weights_path}")
            return
        
        print(f"Using weights: {weights_path}\n")
    
    # STEP 2: Evaluation
    if not skip_evaluation:
        print("\n" + "="*70)
        print(" " * 25 + "STEP 2: EVALUATION")
        print("="*70 + "\n")
        
        evaluator, metrics = evaluate_model(
            weights_path=weights_path,
            config_path=config_path,
            kaggle=kaggle,
            split='test',
            visualize=True,
            analyze_errors=True,
            benchmark=True
        )
        
        print("\nEvaluation complete!")
    
    else:
        print("\n" + "="*70)
        print(" " * 20 + "SKIPPING EVALUATION")
        print("="*70 + "\n")
    
    # STEP 3: Sample Inference
    print("\n" + "="*70)
    print(" " * 20 + "STEP 3: SAMPLE INFERENCE")
    print("="*70 + "\n")
    
    # Run inference on a few test images
    if kaggle:
        test_img_dir = config['kaggle'].get('dataset_path', '/kaggle/input/skyfusion') + '/test/images'
    else:
        test_img_dir = config['dataset'].get('path', './skyfusion') + '/test/images'
    
    if os.path.exists(test_img_dir):
        output_inf_dir = output_dir / 'sample_inference'
        
        print(f"Running inference on test images...")
        print(f"Input: {test_img_dir}")
        print(f"Output: {output_inf_dir}")
        
        # Get first 5 images
        from inference import YOLOv9Inference
        inference = YOLOv9Inference(
            weights_path=weights_path,
            config_path=config_path,
            use_tracking=False
        )
        
        test_images = sorted(list(Path(test_img_dir).glob('*.jpg')))[:5]
        output_inf_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path in test_images:
            output_path = output_inf_dir / f"{img_path.stem}_pred.jpg"
            inference.predict_image(str(img_path), str(output_path), show=False)
        
        print(f"\nSample inference complete! Results saved to {output_inf_dir}")
    else:
        print(f"Test image directory not found: {test_img_dir}")
    
    # Pipeline complete
    print("\n" + "="*70)
    print(" " * 15 + "PIPELINE COMPLETE!")
    print("="*70)
    print(f"\nAll outputs saved to: {output_dir}")
    print(f"Model weights: {weights_path}")
    
    return weights_path


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='YOLOv9 SkyFusion Complete Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline (training + evaluation)
  python main.py --mode full
  
  # Train only
  python main.py --mode train
  
  # Evaluate only (requires weights)
  python main.py --mode evaluate --weights runs/weights/best.pt
  
  # Inference only
  python main.py --mode inference --weights runs/weights/best.pt --source test_image.jpg
  
  # Run in Kaggle mode
  python main.py --mode full --kaggle
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['full', 'train', 'evaluate', 'inference'],
        help='Pipeline mode'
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
        '--weights',
        type=str,
        default=None,
        help='Path to model weights (for evaluate/inference modes)'
    )
    parser.add_argument(
        '--source',
        type=str,
        default=None,
        help='Input source for inference (image/video/directory)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for inference'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Resume training from checkpoint'
    )
    
    args = parser.parse_args()
    
    # Run based on mode
    if args.mode == 'full':
        run_full_pipeline(
            config_path=args.config,
            kaggle=args.kaggle
        )
    
    elif args.mode == 'train':
        trainer, results = train_yolov9(
            config_path=args.config,
            kaggle=args.kaggle,
            resume=args.resume
        )
        print(f"\nTraining complete! Best weights: {trainer.weights_dir / 'best.pt'}")
    
    elif args.mode == 'evaluate':
        if args.weights is None:
            print("ERROR: --weights required for evaluate mode")
            return
        
        evaluator, metrics = evaluate_model(
            weights_path=args.weights,
            config_path=args.config,
            kaggle=args.kaggle,
            split='test',
            visualize=True,
            analyze_errors=True,
            benchmark=True
        )
    
    elif args.mode == 'inference':
        if args.weights is None:
            print("ERROR: --weights required for inference mode")
            return
        if args.source is None:
            print("ERROR: --source required for inference mode")
            return
        
        run_inference(
            weights_path=args.weights,
            source=args.source,
            output=args.output,
            config_path=args.config,
            use_tracking=True,
            show=False
        )


if __name__ == "__main__":
    main()
