"""
Inference module for YOLOv9 with DeepSORT tracking.
Supports image and video inference with real-time tracking visualization.
"""

import os
import cv2
import yaml
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Optional, List, Tuple
from tqdm import tqdm

from tracker import create_tracker, DeepSORTTracker
from utils import draw_bounding_boxes, draw_tracking_paths


class YOLOv9Inference:
    """Inference class for YOLOv9 with tracking."""
    
    def __init__(
        self,
        weights_path: str,
        config_path: str = 'config.yaml',
        use_tracking: bool = True
    ):
        """
        Initialize inference engine.
        
        Args:
            weights_path: Path to trained model weights
            config_path: Path to configuration file
            use_tracking: Whether to use tracking
        """
        self.weights_path = weights_path
        self.use_tracking = use_tracking
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load model
        from ultralytics import YOLO
        self.model = YOLO(weights_path)
        print(f"Loaded model from {weights_path}")
        
        # Initialize tracker
        if use_tracking:
            self.tracker = create_tracker(self.config)
            print("Tracking enabled")
        else:
            self.tracker = None
        
        # Get inference config
        self.inf_config = self.config.get('inference', {})
        self.class_names = self.config['dataset']['names']
        
        # Device
        self.device = self.inf_config.get('device', '0')
        if self.device != 'cpu' and not torch.cuda.is_available():
            self.device = 'cpu'
            print("CUDA not available, using CPU")
    
    def predict_image(
        self,
        image_path: str,
        save_path: Optional[str] = None,
        show: bool = False
    ) -> Dict:
        """
        Run inference on single image.
        
        Args:
            image_path: Path to input image
            save_path: Path to save output image
            show: Whether to display result
        
        Returns:
            Dictionary with predictions
        """
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Run inference
        results = self.model.predict(
            source=image_path,
            conf=self.inf_config.get('conf_threshold', 0.25),
            iou=self.inf_config.get('iou_threshold', 0.45),
            max_det=self.inf_config.get('max_det', 300),
            device=self.device,
            verbose=False
        )[0]
        
        # Extract predictions
        predictions = self._extract_predictions(results)
        
        # Visualize
        if save_path or show:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            vis_img = draw_bounding_boxes(
                img_rgb,
                predictions['boxes'],
                predictions['scores'],
                predictions['class_ids'],
                self.class_names,
                line_thickness=self.inf_config.get('line_thickness', 2)
            )
            
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                vis_img_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(save_path, vis_img_bgr)
                print(f"Saved result to {save_path}")
            
            if show:
                cv2.imshow('Prediction', cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        
        return predictions
    
    def predict_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        show: bool = False,
        skip_frames: int = 0
    ) -> Dict:
        """
        Run inference on video with tracking.
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video
            show: Whether to display results
            skip_frames: Number of frames to skip between processing
        
        Returns:
            Dictionary with tracking statistics
        """
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\nVideo: {video_path}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total frames: {total_frames}")
        
        # Create video writer
        writer = None
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Reset tracker
        if self.tracker:
            self.tracker.reset()
        
        # Process video
        frame_idx = 0
        track_history = {}
        detection_counts = []
        
        pbar = tqdm(total=total_frames, desc="Processing video")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames if requested
            if skip_frames > 0 and frame_idx % (skip_frames + 1) != 0:
                frame_idx += 1
                pbar.update(1)
                continue
            
            # Run inference
            results = self.model.predict(
                source=frame,
                conf=self.inf_config.get('conf_threshold', 0.25),
                iou=self.inf_config.get('iou_threshold', 0.45),
                max_det=self.inf_config.get('max_det', 300),
                device=self.device,
                verbose=False
            )[0]
            
            # Extract detections
            detections = self._extract_detections(results)
            detection_counts.append(len(detections))
            
            # Update tracker
            track_ids = None
            if self.tracker and len(detections) > 0:
                tracks = self.tracker.update(detections)
                
                # Extract track info
                track_ids = []
                tracked_boxes = []
                tracked_scores = []
                tracked_classes = []
                
                for track in tracks:
                    track_ids.append(track.track_id)
                    tracked_boxes.append(track.box)
                    tracked_scores.append(track.score)
                    tracked_classes.append(track.class_id)
                
                if len(track_ids) > 0:
                    boxes = np.array(tracked_boxes)
                    scores = np.array(tracked_scores)
                    class_ids = np.array(tracked_classes)
                    track_ids = np.array(track_ids)
                    
                    # Update track history
                    track_history = self.tracker.get_track_history()
                else:
                    boxes = np.array([])
                    scores = np.array([])
                    class_ids = np.array([])
                    track_ids = np.array([])
            else:
                boxes = detections[:, :4] if len(detections) > 0 else np.array([])
                scores = detections[:, 4] if len(detections) > 0 else np.array([])
                class_ids = detections[:, 5] if len(detections) > 0 else np.array([])
            
            # Visualize
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Draw bounding boxes
            if len(boxes) > 0:
                frame_rgb = draw_bounding_boxes(
                    frame_rgb,
                    boxes,
                    scores,
                    class_ids,
                    self.class_names,
                    track_ids=track_ids,
                    line_thickness=self.inf_config.get('line_thickness', 2)
                )
            
            # Draw tracking paths
            if self.tracker and track_history:
                frame_rgb = draw_tracking_paths(frame_rgb, track_history, max_points=30)
            
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            
            # Write frame
            if writer:
                writer.write(frame_bgr)
            
            # Show frame
            if show:
                cv2.imshow('Tracking', frame_bgr)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_idx += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        
        # Compute statistics
        stats = {
            'total_frames': frame_idx,
            'avg_detections': np.mean(detection_counts) if detection_counts else 0,
            'max_detections': np.max(detection_counts) if detection_counts else 0,
            'unique_tracks': len(track_history) if track_history else 0
        }
        
        print("\nProcessing complete!")
        print(f"  Processed frames: {stats['total_frames']}")
        print(f"  Avg detections/frame: {stats['avg_detections']:.2f}")
        print(f"  Max detections/frame: {stats['max_detections']}")
        if self.tracker:
            print(f"  Unique tracks: {stats['unique_tracks']}")
        
        if output_path:
            print(f"  Output saved to: {output_path}")
        
        return stats
    
    def _extract_predictions(self, results) -> Dict:
        """Extract predictions from YOLO results."""
        predictions = {
            'boxes': np.array([]),
            'scores': np.array([]),
            'class_ids': np.array([])
        }
        
        if len(results.boxes) > 0:
            predictions['boxes'] = results.boxes.xyxy.cpu().numpy()
            predictions['scores'] = results.boxes.conf.cpu().numpy()
            predictions['class_ids'] = results.boxes.cls.cpu().numpy().astype(int)
        
        return predictions
    
    def _extract_detections(self, results) -> np.ndarray:
        """Extract detections in format for tracker."""
        if len(results.boxes) == 0:
            return np.array([])
        
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy()
        
        # Combine into single array
        detections = np.column_stack([boxes, scores, class_ids])
        
        return detections
    
    def predict_batch(
        self,
        image_dir: str,
        output_dir: str,
        image_ext: str = '.jpg'
    ):
        """
        Run inference on batch of images.
        
        Args:
            image_dir: Directory containing input images
            output_dir: Directory to save output images
            image_ext: Image file extension
        """
        # Get image files
        image_files = sorted(list(Path(image_dir).glob(f'*{image_ext}')))
        
        if len(image_files) == 0:
            print(f"No images found in {image_dir}")
            return
        
        print(f"Processing {len(image_files)} images...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        for img_path in tqdm(image_files, desc="Processing images"):
            output_path = Path(output_dir) / f"{img_path.stem}_pred{image_ext}"
            self.predict_image(str(img_path), str(output_path), show=False)
        
        print(f"\nResults saved to {output_dir}")


def run_inference(
    weights_path: str,
    source: str,
    output: Optional[str] = None,
    config_path: str = 'config.yaml',
    use_tracking: bool = True,
    show: bool = False
):
    """
    Run inference on image or video.
    
    Args:
        weights_path: Path to model weights
        source: Path to input (image, video, or directory)
        output: Path to output
        config_path: Path to configuration file
        use_tracking: Whether to use tracking (for videos)
        show: Whether to display results
    """
    # Initialize inference engine
    inference = YOLOv9Inference(
        weights_path=weights_path,
        config_path=config_path,
        use_tracking=use_tracking
    )
    
    source_path = Path(source)
    
    # Determine source type
    if source_path.is_file():
        # Check if video or image
        video_exts = ['.mp4', '.avi', '.mov', '.mkv']
        image_exts = ['.jpg', '.jpeg', '.png', '.bmp']
        
        if source_path.suffix.lower() in video_exts:
            # Video
            inference.predict_video(source, output, show)
        elif source_path.suffix.lower() in image_exts:
            # Image
            inference.predict_image(source, output, show)
        else:
            print(f"Unsupported file type: {source_path.suffix}")
    
    elif source_path.is_dir():
        # Directory of images
        if output is None:
            output = str(source_path.parent / f"{source_path.name}_results")
        inference.predict_batch(source, output)
    
    else:
        print(f"Source not found: {source}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='YOLOv9 Inference with Tracking')
    parser.add_argument(
        '--weights',
        type=str,
        required=True,
        help='Path to model weights'
    )
    parser.add_argument(
        '--source',
        type=str,
        required=True,
        help='Path to input (image, video, or directory)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to output'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--no-tracking',
        action='store_true',
        help='Disable tracking'
    )
    parser.add_argument(
        '--show',
        action='store_true',
        help='Display results'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print(" " * 15 + "YOLOv9 INFERENCE WITH TRACKING")
    print("="*70)
    print(f"Weights: {args.weights}")
    print(f"Source: {args.source}")
    print(f"Output: {args.output if args.output else 'None'}")
    print(f"Tracking: {not args.no_tracking}")
    print("="*70 + "\n")
    
    run_inference(
        weights_path=args.weights,
        source=args.source,
        output=args.output,
        config_path=args.config,
        use_tracking=not args.no_tracking,
        show=args.show
    )
    
    print("\n" + "="*70)
    print(" " * 20 + "INFERENCE COMPLETE!")
    print("="*70)
