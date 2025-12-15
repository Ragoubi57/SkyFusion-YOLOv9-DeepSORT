"""
DeepSORT tracking module for real-time multi-object tracking.
Integrates with YOLOv9 detections for aerial object tracking.
"""

import numpy as np
import cv2
from typing import List, Tuple, Dict, Optional
from collections import deque
import torch


class KalmanFilter:
    """
    Simple Kalman filter for tracking object positions.
    State: [x, y, vx, vy] (position and velocity)
    """
    
    def __init__(self):
        # State transition matrix
        self.dt = 1.0
        self.F = np.array([
            [1, 0, self.dt, 0],
            [0, 1, 0, self.dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # Measurement matrix
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        # Process noise covariance
        self.Q = np.eye(4) * 0.01
        
        # Measurement noise covariance
        self.R = np.eye(2) * 1.0
        
        # State covariance
        self.P = np.eye(4) * 100
        
        # Initial state
        self.x = np.zeros(4)
    
    def predict(self):
        """Predict next state."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2]
    
    def update(self, measurement):
        """Update state with measurement."""
        y = measurement - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        
        return self.x[:2]


class Track:
    """Single object track."""
    
    def __init__(self, detection, track_id, max_age=30):
        """
        Initialize track.
        
        Args:
            detection: Initial detection [x1, y1, x2, y2, score, class_id]
            track_id: Unique track ID
            max_age: Maximum frames without detection before deletion
        """
        self.track_id = track_id
        self.max_age = max_age
        self.age = 0
        self.hits = 1
        self.hit_streak = 1
        self.time_since_update = 0
        
        # Extract box and info
        self.box = detection[:4]
        self.score = detection[4] if len(detection) > 4 else 1.0
        self.class_id = int(detection[5]) if len(detection) > 5 else 0
        
        # Kalman filter for position tracking
        self.kf = KalmanFilter()
        center = self._get_center(self.box)
        self.kf.x[:2] = center
        
        # History
        self.history = deque(maxlen=30)
        self.history.append(center)
    
    def _get_center(self, box):
        """Get center of bounding box."""
        x1, y1, x2, y2 = box
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    
    def predict(self):
        """Predict next position."""
        self.time_since_update += 1
        self.age += 1
        
        predicted_center = self.kf.predict()
        
        # Update box based on prediction
        w = self.box[2] - self.box[0]
        h = self.box[3] - self.box[1]
        self.box = np.array([
            predicted_center[0] - w/2,
            predicted_center[1] - h/2,
            predicted_center[0] + w/2,
            predicted_center[1] + h/2
        ])
        
        return self.box
    
    def update(self, detection):
        """Update track with new detection."""
        self.box = detection[:4]
        self.score = detection[4] if len(detection) > 4 else self.score
        self.class_id = int(detection[5]) if len(detection) > 5 else self.class_id
        
        # Update Kalman filter
        center = self._get_center(self.box)
        self.kf.update(center)
        
        # Update counters
        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0
        
        # Add to history
        self.history.append(center)
    
    def is_alive(self):
        """Check if track is still alive."""
        return self.time_since_update < self.max_age
    
    def is_confirmed(self, min_hits=3):
        """Check if track is confirmed."""
        return self.hits >= min_hits


class DeepSORTTracker:
    """
    DeepSORT tracker for multi-object tracking.
    Simplified version without deep appearance features.
    """
    
    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        max_dist: float = 0.2
    ):
        """
        Initialize DeepSORT tracker.
        
        Args:
            max_age: Maximum frames to keep track alive without detection
            min_hits: Minimum hits to confirm a track
            iou_threshold: IoU threshold for matching
            max_dist: Maximum distance for matching
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.max_dist = max_dist
        
        self.tracks = []
        self.next_id = 1
        self.frame_count = 0
    
    def update(self, detections: np.ndarray) -> List[Track]:
        """
        Update tracks with new detections.
        
        Args:
            detections: Array of detections [x1, y1, x2, y2, score, class_id]
        
        Returns:
            List of active confirmed tracks
        """
        self.frame_count += 1
        
        # Predict new locations for existing tracks
        for track in self.tracks:
            track.predict()
        
        # Match detections to tracks
        if len(detections) > 0:
            matched, unmatched_dets, unmatched_tracks = self._match(detections)
            
            # Update matched tracks
            for track_idx, det_idx in matched:
                self.tracks[track_idx].update(detections[det_idx])
            
            # Create new tracks for unmatched detections
            for det_idx in unmatched_dets:
                self._create_track(detections[det_idx])
            
            # Mark unmatched tracks
            for track_idx in unmatched_tracks:
                self.tracks[track_idx].time_since_update += 1
        else:
            # No detections, all tracks are unmatched
            for track in self.tracks:
                track.time_since_update += 1
        
        # Remove dead tracks
        self.tracks = [t for t in self.tracks if t.is_alive()]
        
        # Return confirmed tracks
        return [t for t in self.tracks if t.is_confirmed(self.min_hits)]
    
    def _match(self, detections: np.ndarray) -> Tuple[List, List, List]:
        """
        Match detections to tracks using IoU.
        
        Returns:
            matched: List of (track_idx, detection_idx) pairs
            unmatched_dets: List of unmatched detection indices
            unmatched_tracks: List of unmatched track indices
        """
        if len(self.tracks) == 0:
            return [], list(range(len(detections))), []
        
        # Compute IoU matrix
        iou_matrix = np.zeros((len(self.tracks), len(detections)))
        
        for t, track in enumerate(self.tracks):
            for d, det in enumerate(detections):
                iou_matrix[t, d] = self._compute_iou(track.box, det[:4])
        
        # Hungarian algorithm for optimal matching
        matched_indices = []
        
        # Simple greedy matching (can replace with scipy.optimize.linear_sum_assignment)
        while iou_matrix.size > 0 and iou_matrix.max() > self.iou_threshold:
            # Find best match
            best_match = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            matched_indices.append(best_match)
            
            # Remove matched track and detection
            iou_matrix[best_match[0], :] = -1
            iou_matrix[:, best_match[1]] = -1
        
        # Find unmatched
        matched_tracks = [m[0] for m in matched_indices]
        matched_dets = [m[1] for m in matched_indices]
        
        unmatched_tracks = [i for i in range(len(self.tracks)) if i not in matched_tracks]
        unmatched_dets = [i for i in range(len(detections)) if i not in matched_dets]
        
        return matched_indices, unmatched_dets, unmatched_tracks
    
    def _compute_iou(self, box1, box2):
        """Compute IoU between two boxes."""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        # Union
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def _create_track(self, detection):
        """Create new track from detection."""
        track = Track(detection, self.next_id, self.max_age)
        self.tracks.append(track)
        self.next_id += 1
    
    def get_track_history(self) -> Dict[int, List[Tuple[float, float]]]:
        """
        Get tracking history for all confirmed tracks.
        
        Returns:
            Dictionary mapping track_id to list of (x, y) centers
        """
        history = {}
        for track in self.tracks:
            if track.is_confirmed(self.min_hits):
                history[track.track_id] = list(track.history)
        return history
    
    def reset(self):
        """Reset tracker."""
        self.tracks = []
        self.next_id = 1
        self.frame_count = 0


def create_tracker(config: Dict) -> DeepSORTTracker:
    """
    Create tracker from configuration.
    
    Args:
        config: Configuration dictionary
    
    Returns:
        DeepSORTTracker instance
    """
    tracking_config = config.get('tracking', {})
    
    tracker = DeepSORTTracker(
        max_age=tracking_config.get('max_age', 30),
        min_hits=tracking_config.get('min_hits', 3),
        iou_threshold=tracking_config.get('iou_threshold', 0.3),
        max_dist=tracking_config.get('max_dist', 0.2)
    )
    
    return tracker


if __name__ == "__main__":
    print("Testing DeepSORT tracker...")
    
    # Create tracker
    tracker = DeepSORTTracker(max_age=30, min_hits=3, iou_threshold=0.3)
    
    # Simulate detections over multiple frames
    print("\nSimulating tracking over 10 frames...")
    
    for frame in range(10):
        # Simulate moving objects
        detections = np.array([
            [100 + frame*10, 100, 150 + frame*10, 150, 0.9, 0],  # Moving right
            [300, 200 + frame*5, 350, 250 + frame*5, 0.85, 1],   # Moving down
        ])
        
        # Update tracker
        tracks = tracker.update(detections)
        
        print(f"\nFrame {frame}:")
        print(f"  Detections: {len(detections)}")
        print(f"  Active tracks: {len(tracker.tracks)}")
        print(f"  Confirmed tracks: {len(tracks)}")
        
        for track in tracks:
            print(f"    Track {track.track_id}: class={track.class_id}, "
                  f"hits={track.hits}, box={track.box}")
    
    # Get tracking history
    history = tracker.get_track_history()
    print(f"\nTracking history:")
    for track_id, points in history.items():
        print(f"  Track {track_id}: {len(points)} points")
    
    print("\nTracker testing completed!")
