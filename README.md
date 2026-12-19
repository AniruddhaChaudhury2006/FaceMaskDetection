# Face Mask Detection using Convolutional Neural Networks (CNN)

This repository contains a Deep Learning solution to detect whether a person is wearing a face mask or not. Built using TensorFlow, Keras, OpenCV, and Python, the model classifies images with high accuracy.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Performance & Evaluation](#performance--evaluation)
- [Installation & Usage](#installation--usage)
- [Dependencies](#dependencies)

---

## Project Overview
With public health regulations necessitating the monitoring of face mask compliance, automated computer vision systems offer a scalable, reliable solution. This project implements a binary image classification system using a Custom Convolutional Neural Network (CNN) that processes input face images and returns:
- **With Mask** (Label: `1`)
- **Without Mask** (Label: `0`)

## Dataset
We utilized the **Face Mask Dataset** containing **7,553 images**:
- **With Mask Images:** 3,725
- **Without Mask Images:** 3,828

All images are resized to `128x128` pixels and normalized to `[0, 1]` before being split into training (80%) and testing (20%) subsets.

## Model Architecture
The neural network architecture is built using the Keras Sequential API:

1. **Conv2D**: 32 filters, $3\times3$ kernel, ReLU activation
2. **MaxPooling2D**: pool size $2\times2$
3. **Conv2D**: 64 filters, $3\times3$ kernel, ReLU activation
4. **MaxPooling2D**: pool size $2\times2$
5. **Flatten**: converts the 2D feature maps into a 1D vector
6. **Dense**: 128 units, ReLU activation
7. **Dropout**: 0.5 rate (regularization)
8. **Dense**: 64 units, ReLU activation
9. **Dropout**: 0.5 rate (regularization)
10. **Dense (Output)**: 2 units, Sigmoid activation

- **Optimizer**: Adam
- **Loss Function**: Sparse Categorical Crossentropy

## Performance & Evaluation
The model achieved excellent convergence metrics over 5 epochs:
- **Validation Accuracy**: ~92.5%
- **Test Accuracy**: ~92.8%
- **Test Loss**: ~0.18

## Installation & Usage

To predict an image using the trained model, run the following script:

```python
import cv2
import numpy as np

# Path to the test image
img_path = 'path_to_image.jpg'
image = cv2.imread(img_path)

# Preprocessing
image_resized = cv2.resize(image, (128, 128))
image_scaled = image_resized / 255.0
image_reshaped = np.reshape(image_scaled, [1, 128, 128, 3])

# Inference
predictions = model.predict(image_reshaped)
label = np.argmax(predictions)

if label == 1:
    print("Prediction: Wearing a Mask")
else:
    print("Prediction: Not Wearing a Mask")
```

## Dependencies
- Python 3.10+
- TensorFlow / Keras
- OpenCV-Python
- NumPy
- Matplotlib
- Pillow
- Scikit-Learn
