# Hand Gesture Recognition with Deep Learning & MediaPipe

## Project Description

This project implements an advanced, real-time hand gesture classification system using transfer learning (MobileNetV2) and dynamic hand localization via MediaPipe. The pipeline provides robust support for 10 gesture classes, advanced data augmentation, error analysis, and a deployable webcam interface with live prediction and bounding box cropping.

***

## 1. Project Objective

- Achieve high-accuracy gesture recognition from static images and webcam streams
- Employ MobileNetV2 for transfer learning and fine-tuning on your custom dataset
- Leverage MediaPipe to detect and crop hands during both training and live inference for real-world reliability
- Visualize performance with detailed metrics, confusion matrices, and saved misclassified samples
- Provide a modular, extensible base for academic, industrial, or educational gesture recognition projects

***

## 2. Dataset Information

**Data Folders:**
- `train/`, `val/`, and `test/` under `D:\SkillCraft-internship\task4-hand-gesture\leapGestRecog`

**Classes:** 10 hand gestures (e.g., palm, ok, thumb, fist, down, c, etc.)

**Preprocessing & Augmentation:**
- Images resized to 128x128 RGB
- Pixel normalization[1]
- Strong augmentation (rotation, zoom, shift, brightness, flip)
- Balanced loading via Keras ImageDataGenerator

***

## 3. Methodology

**Model Architecture:**
- Backbone: MobileNetV2 (pretrained on ImageNet)
- Head: GAPool → BatchNorm → Dense(256, relu) → Dropout → BatchNorm → Dense(classes, softmax)
- Regularization: Dropout, batch norm, early stopping

**Training Pipeline:**
- Two-stage: initial feature extraction (frozen backbone), then fine-tuning
- Adaptive LR with ReduceLROnPlateau, early stopping to prevent overfit
- Plots: accuracy/loss curves (), confusion matrix ()[2][1]
- Error samples: saved for future retraining

**Live Prediction:**
- MediaPipe locates bounding box for each hand
- Hand crop resized and normalized before model inference
- Debugging: real-time crop display, class probability printout

***

## 4. Standout Features

- Real-world hand detection and cropping (MediaPipe)
- Robust to background, skin tone, and lighting diversity
- One script covers training, validation, error analysis, and interactive demo
- Misclassified image saving for continual improvement
- Training & confusion matrix visualizations for insight

***

## 5. Project Setup

**Python:** 3.8+  
**Hardware:** Windows/Linux/Mac, 4GB+ RAM. Webcam required for live demo; GPU/cuda supported

### Requirements

```bash
pip install numpy matplotlib tensorflow mediapipe pillow seaborn opencv-python
```

***

## 6. Running the Project

**Full Training, Evaluation, and Live Demo:**
```bash
python hand.py
```

**Modes:**
- Trains the CNN, evaluates on test split
- Plots accuracy, loss, and confusion matrix
- Saves misclassified test samples for error insight
- Live webcam prediction with bounding box hand crop and overlay

***

## 7. Results

### Training & Validation Curves
![Training and Validation Metrics](Figure_1jpg)
- **Validation Accuracy:** 85–88% (test set)
- **Train-valid gap**: <5% thanks to strong regularization and augmentation

### Confusion Matrix
![Confusion Matrix](Figure_2jpg)
- **Confusion Matrix:** Diagonal-dominated, most confusion between borderline gestures ()[2]
- **Live Prediction:** <0.1s/frame (GPU), real-time UI update

***

## 8. Technical Insights

- Transfer learning and fine-tuning dramatically boost small dataset performance
- MediaPipe localization is critical for robust inference in webcam/video settings
- Augmentation prevents overfitting and improves generalization to new hands/backgrounds

***

## 9. Applications

- Touchless user interfaces (IOT, desktop/mobile, robotics)
- Sign language, accessibility, educational platforms
- Game input, smart TV, automotive gesture controls

***

## 10. Architecture Overview

```
[Image/Webcam]
   ↓
[MediaPipe Detection → Crop/Resize → Normalize]
   ↓
[MobileNetV2 CNN Inference → Probabilities]
   ↓
[Overlay/Display | Metrics | Error Logging]
```

***

## 11. Future Enhancements

- Two-hand/multi-hand tracking, additional gesture support
- Mobile/embedded deployment (TF Lite, ONNX)
- Explainable AI overlays for model transparency
- Self-serve GUI (for new gestures/custom retraining)

***

## 12. Quick Start Guide

1. Organize images under `train/`, `val/`, `test/` per class
2. Install dependencies
3. Run `python hand1.py`; inspect plots, metrics, error logs, and live inference

***

## 13. Troubleshooting

- **Webcam errors:** Ensure camera drivers and permissions are set
- **Class confusion:** Use crop debug for hand centering and margin tuning
- **CUDA/TF errors:** Confirm TensorFlow and GPU driver compatibility

***

## 14. Contact

- **Name:** Ghanashyam T V
- **Email:** ghanashyamtv16@gmail.com
- **LinkedIn:** [linkedin.com/in/ghanashyam-tv](https://www.linkedin.com/in/ghanashyam-tv)

***

**Note:** This is a research/demo project. Deploy responsibly, respecting user and data privacy.

***
