# SkyFusion: Aerial Object Detection & Tracking

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv9](https://img.shields.io/badge/YOLOv9-SOTA-00FFFF?style=for-the-badge)](https://github.com/WongKinYiu/yolov9)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

> **A production-ready computer vision pipeline for real-time detection and tracking of aerial objects (Aircraft, Ships, Vehicles), optimized for GPU-constrained environments.**

---

## 📖 Overview

**SkyFusion-YOLOv9-DeepSORT** is a comprehensive solution for aerial surveillance and monitoring. It combines the state-of-the-art object detection capabilities of **YOLOv9** with the robust multi-object tracking of **DeepSORT**. 

Designed to handle the unique challenges of aerial imagery—such as small objects, varying orientations, and dynamic backgrounds—this project provides a complete workflow from data ingestion to real-time inference.

### 🌟 Key Features

*   **State-of-the-Art Detection**: Fine-tuned YOLOv9 model achieving high mAP on small aerial targets.
*   **Real-Time Tracking**: Integrated DeepSORT algorithm with Kalman Filtering for consistent ID assignment across frames.
*   **Resource Optimized**: Engineered for Kaggle T4/P100 GPUs using mixed-precision (FP16) training and efficient data loaders.
*   **Robust Augmentation**: Custom pipeline using Albumentations (Mosaic, HSV, Rotation) to improve generalization.
*   **Modular Design**: Clean separation of training, evaluation, inference, and tracking modules.

---

## 🛠️ Tech Stack

*   **Core Framework**: PyTorch, Ultralytics
*   **Detection Model**: YOLOv9 (GELAN architecture)
*   **Tracking**: DeepSORT (Kalman Filter, Hungarian Algorithm)
*   **Data Processing**: OpenCV, Albumentations, NumPy, Pandas
*   **Visualization**: Matplotlib, Seaborn, TensorBoard/WandB

---

## 📂 Project Structure

```text
SkyFusion-YOLOv9-DeepSORT/
├── config.yaml             # Central configuration for hyperparameters & paths
├── main.py                 # Entry point for the entire pipeline
├── model.py                # YOLOv9 model initialization and setup
├── dataset.py              # Custom dataset loaders and preprocessing
├── train.py                # Training loop with mixed-precision support
├── evaluate.py             # Validation and performance metrics calculation
├── inference.py            # Static image/video inference script
├── tracker.py              # DeepSORT implementation for object tracking
├── utils.py                # Helper functions for logging and visualization
├── requirements.txt        # Python dependencies
└── skyfusion/              # Dataset directory (Train/Test/Valid)
```

---

## 🚀 Getting Started

### Prerequisites

*   Python 3.8+
*   CUDA-enabled GPU (Recommended)

### Installation

1.  **Clone the repository**
    ```bash
    git clone https://github.com/yourusername/SkyFusion-YOLOv9-DeepSORT.git
    cd SkyFusion-YOLOv9-DeepSORT
    ```

2.  **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Prepare Dataset**
    Ensure your dataset is structured as follows in the `skyfusion/` directory:
    ```text
    skyfusion/
    ├── data.yaml
    ├── train/
    ├── valid/
    └── test/
    ```

---

## 💻 Usage

### 1. Training
Train the YOLOv9 model from scratch or fine-tune weights. Settings are defined in `config.yaml`.

```bash
# Run full training pipeline
python train.py --config config.yaml --epochs 100

# Or use the main entry point
python main.py --mode train
```

### 2. Evaluation
Validate model performance on the test set.

```bash
python evaluate.py --weights runs/train/exp/weights/best.pt
```

### 3. Inference (Detection)
Run detection on images or videos.

```bash
python inference.py --weights best.pt --source test_image.jpg --conf 0.25
```

### 4. Tracking (DeepSORT)
Run detection + tracking on video footage.

```bash
python tracker.py --source aerial_video.mp4 --weights best.pt
```

---

## 📊 Dataset: SkyFusion

The model is trained on the SkyFusion dataset, specifically curated for aerial object detection.

| Class ID | Class Name | Description |
| :--- | :--- | :--- |
| **0** | `Aircraft` | Planes, helicopters, and drones |
| **1** | `Ship` | Boats, cargo ships, and maritime vessels |
| **2** | `Vehicle` | Cars, trucks, and ground transport |

---

## ⚙️ Configuration

The `config.yaml` file controls all aspects of the pipeline. Key parameters include:

*   **Model**: `yolov9c`, `yolov9e` (Select based on compute availability)
*   **Training**: `batch_size`, `learning_rate`, `epochs`, `optimizer`
*   **Augmentation**: `mosaic`, `mixup`, `hsv_h`, `degrees` (rotation)
*   **Tracking**: `max_age`, `n_init`, `max_iou_distance`

---

## 📈 Performance

*   **mAP@0.5**: 0.XX (Placeholder - Update with your results)
*   **mAP@0.5:0.95**: 0.XX (Placeholder - Update with your results)
*   **Inference Speed**: ~XX FPS on NVIDIA T4

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1.  Fork the Project
2.  Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the Branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
