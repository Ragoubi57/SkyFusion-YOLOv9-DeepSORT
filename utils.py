"""
Utility functions for visualization, metrics computation, and helpers.
Compatible with Kaggle notebooks and local environments.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import torch
from PIL import Image, ImageDraw, ImageFont
import json


# Color palette for different classes
COLORS = [
    (255, 0, 0),      # Red - Aircraft
    (0, 255, 0),      # Green - Ship
    (0, 0, 255),      # Blue - Vehicle
]

CLASS_NAMES = ['Aircraft', 'Ship', 'Vehicle']


def plot_training_curves(
    metrics: Dict[str, List[float]],
    save_path: str = None,
    show: bool = True
):
    """
    Plot training curves (loss, mAP, precision, recall).
    
    Args:
        metrics: Dictionary with metric names as keys and lists of values
        save_path: Path to save the plot
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Training Metrics', fontsize=16, fontweight='bold')
    
    # Plot loss curves
    if 'train_loss' in metrics:
        axes[0, 0].plot(metrics['train_loss'], label='Train Loss', linewidth=2)
    if 'val_loss' in metrics:
        axes[0, 0].plot(metrics['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot mAP
    if 'mAP50' in metrics:
        axes[0, 1].plot(metrics['mAP50'], label='mAP@0.5', linewidth=2, color='green')
    if 'mAP50-95' in metrics:
        axes[0, 1].plot(metrics['mAP50-95'], label='mAP@0.5:0.95', linewidth=2, color='blue')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('mAP')
    axes[0, 1].set_title('Mean Average Precision')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot precision
    if 'precision' in metrics:
        axes[1, 0].plot(metrics['precision'], label='Precision', linewidth=2, color='orange')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_title('Precision')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot recall
    if 'recall' in metrics:
        axes[1, 1].plot(metrics['recall'], label='Recall', linewidth=2, color='purple')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].set_title('Recall')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: List[str],
    save_path: str = None,
    show: bool = True
):
    """
    Plot confusion matrix.
    
    Args:
        confusion_matrix: Confusion matrix array
        class_names: List of class names
        save_path: Path to save the plot
        show: Whether to display the plot
    """
    plt.figure(figsize=(10, 8))
    
    # Normalize confusion matrix
    cm_normalized = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Proportion'}
    )
    
    plt.title('Normalized Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_pr_curve(
    precision: np.ndarray,
    recall: np.ndarray,
    class_names: List[str],
    save_path: str = None,
    show: bool = True
):
    """
    Plot Precision-Recall curve.
    
    Args:
        precision: Precision values for each class
        recall: Recall values for each class
        class_names: List of class names
        save_path: Path to save the plot
        show: Whether to display the plot
    """
    plt.figure(figsize=(10, 8))
    
    for i, class_name in enumerate(class_names):
        if i < len(precision):
            plt.plot(recall[i], precision[i], label=class_name, linewidth=2)
    
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curves', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"PR curve saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def draw_bounding_boxes(
    image: np.ndarray,
    boxes: np.ndarray,
    scores: Optional[np.ndarray] = None,
    class_ids: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    track_ids: Optional[np.ndarray] = None,
    line_thickness: int = 2,
    font_scale: float = 0.5
) -> np.ndarray:
    """
    Draw bounding boxes on image.
    
    Args:
        image: Input image (H, W, 3)
        boxes: Bounding boxes in xyxy format (N, 4)
        scores: Confidence scores (N,)
        class_ids: Class IDs (N,)
        class_names: List of class names
        track_ids: Tracking IDs (N,)
        line_thickness: Thickness of bounding box lines
        font_scale: Font scale for text
    
    Returns:
        Image with bounding boxes drawn
    """
    img = image.copy()
    
    if len(boxes) == 0:
        return img
    
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.astype(int)
        
        # Get color
        if class_ids is not None and i < len(class_ids):
            color = COLORS[int(class_ids[i]) % len(COLORS)]
        else:
            color = COLORS[0]
        
        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_thickness)
        
        # Prepare label
        label_parts = []
        
        if track_ids is not None and i < len(track_ids):
            label_parts.append(f"ID:{int(track_ids[i])}")
        
        if class_names is not None and class_ids is not None and i < len(class_ids):
            label_parts.append(class_names[int(class_ids[i])])
        
        if scores is not None and i < len(scores):
            label_parts.append(f"{scores[i]:.2f}")
        
        label = " ".join(label_parts)
        
        # Draw label background
        if label:
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, line_thickness
            )
            cv2.rectangle(
                img,
                (x1, y1 - label_h - baseline - 5),
                (x1 + label_w, y1),
                color,
                -1
            )
            cv2.putText(
                img,
                label,
                (x1, y1 - baseline - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                line_thickness
            )
    
    return img


def draw_tracking_paths(
    image: np.ndarray,
    track_history: Dict[int, List[Tuple[int, int]]],
    max_points: int = 30
) -> np.ndarray:
    """
    Draw tracking paths on image.
    
    Args:
        image: Input image
        track_history: Dictionary mapping track_id to list of (x, y) centers
        max_points: Maximum number of points to draw per track
    
    Returns:
        Image with tracking paths drawn
    """
    img = image.copy()
    
    for track_id, points in track_history.items():
        if len(points) < 2:
            continue
        
        # Get last N points
        recent_points = points[-max_points:]
        
        # Get color based on track_id
        color = COLORS[track_id % len(COLORS)]
        
        # Draw lines connecting points
        for j in range(len(recent_points) - 1):
            pt1 = tuple(map(int, recent_points[j]))
            pt2 = tuple(map(int, recent_points[j + 1]))
            
            # Vary thickness based on recency (thicker = more recent)
            thickness = int(2 + (j / len(recent_points)) * 3)
            cv2.line(img, pt1, pt2, color, thickness)
    
    return img


def visualize_predictions(
    image_path: str,
    predictions: Dict,
    save_path: str = None,
    show: bool = True,
    class_names: Optional[List[str]] = None
):
    """
    Visualize predictions on an image.
    
    Args:
        image_path: Path to input image
        predictions: Dictionary with 'boxes', 'scores', 'class_ids'
        save_path: Path to save visualization
        show: Whether to display the image
        class_names: List of class names
    """
    # Load image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Draw predictions
    img_with_boxes = draw_bounding_boxes(
        img,
        predictions.get('boxes', np.array([])),
        predictions.get('scores', None),
        predictions.get('class_ids', None),
        class_names or CLASS_NAMES
    )
    
    # Display
    plt.figure(figsize=(12, 8))
    plt.imshow(img_with_boxes)
    plt.axis('off')
    plt.title('Predictions', fontsize=14, fontweight='bold')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute IoU between two boxes.
    
    Args:
        box1: First box in xyxy format
        box2: Second box in xyxy format
    
    Returns:
        IoU value
    """
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Intersection area
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # Union area
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """
    Convert boxes from xywh to xyxy format.
    
    Args:
        boxes: Boxes in xywh format (N, 4)
    
    Returns:
        Boxes in xyxy format (N, 4)
    """
    xyxy_boxes = boxes.copy()
    xyxy_boxes[:, 2] = boxes[:, 0] + boxes[:, 2]  # x2 = x1 + w
    xyxy_boxes[:, 3] = boxes[:, 1] + boxes[:, 3]  # y2 = y1 + h
    return xyxy_boxes


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """
    Convert boxes from xyxy to xywh format.
    
    Args:
        boxes: Boxes in xyxy format (N, 4)
    
    Returns:
        Boxes in xywh format (N, 4)
    """
    xywh_boxes = boxes.copy()
    xywh_boxes[:, 2] = boxes[:, 2] - boxes[:, 0]  # w = x2 - x1
    xywh_boxes[:, 3] = boxes[:, 3] - boxes[:, 1]  # h = y2 - y1
    return xywh_boxes


def save_metrics_json(metrics: Dict, save_path: str):
    """
    Save metrics to JSON file.
    
    Args:
        metrics: Dictionary of metrics
        save_path: Path to save JSON
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {save_path}")


def load_metrics_json(json_path: str) -> Dict:
    """
    Load metrics from JSON file.
    
    Args:
        json_path: Path to JSON file
    
    Returns:
        Dictionary of metrics
    """
    with open(json_path, 'r') as f:
        metrics = json.load(f)
    return metrics


def create_video_from_frames(
    frame_dir: str,
    output_path: str,
    fps: int = 30,
    codec: str = 'mp4v'
):
    """
    Create video from frames directory.
    
    Args:
        frame_dir: Directory containing frames
        output_path: Output video path
        fps: Frames per second
        codec: Video codec
    """
    frame_files = sorted([f for f in os.listdir(frame_dir) if f.endswith(('.jpg', '.png'))])
    
    if not frame_files:
        print(f"No frames found in {frame_dir}")
        return
    
    # Read first frame to get dimensions
    first_frame = cv2.imread(os.path.join(frame_dir, frame_files[0]))
    h, w = first_frame.shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    print(f"Creating video from {len(frame_files)} frames...")
    for frame_file in frame_files:
        frame_path = os.path.join(frame_dir, frame_file)
        frame = cv2.imread(frame_path)
        out.write(frame)
    
    out.release()
    print(f"Video saved to {output_path}")


def print_metrics_table(metrics: Dict):
    """
    Print metrics in a formatted table.
    
    Args:
        metrics: Dictionary of metrics
    """
    print("\n" + "="*50)
    print("EVALUATION METRICS")
    print("="*50)
    
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:.<40} {value:.4f}")
        elif isinstance(value, (list, np.ndarray)):
            if len(value) <= 5:
                print(f"{key:.<40} {value}")
        else:
            print(f"{key:.<40} {value}")
    
    print("="*50 + "\n")


if __name__ == "__main__":
    print("Testing utility functions...")
    
    # Test metric plotting
    metrics = {
        'train_loss': [0.5, 0.4, 0.3, 0.25, 0.2],
        'val_loss': [0.6, 0.5, 0.4, 0.35, 0.3],
        'mAP50': [0.5, 0.6, 0.7, 0.75, 0.8],
        'mAP50-95': [0.3, 0.4, 0.5, 0.55, 0.6],
        'precision': [0.7, 0.75, 0.8, 0.82, 0.85],
        'recall': [0.6, 0.65, 0.7, 0.75, 0.8]
    }
    
    plot_training_curves(metrics, save_path='./test_curves.png', show=False)
    print("Training curves plotted successfully!")
    
    # Test IoU computation
    box1 = np.array([10, 10, 50, 50])
    box2 = np.array([30, 30, 70, 70])
    iou = compute_iou(box1, box2)
    print(f"IoU between boxes: {iou:.4f}")
    
    # Test box format conversion
    xywh_boxes = np.array([[10, 10, 40, 40], [20, 20, 30, 30]])
    xyxy_boxes = xywh_to_xyxy(xywh_boxes)
    print(f"XYWH boxes: {xywh_boxes}")
    print(f"XYXY boxes: {xyxy_boxes}")
    
    print("\nUtility functions testing completed!")
