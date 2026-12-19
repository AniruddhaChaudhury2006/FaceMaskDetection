# FaceMaskDetection

```markdown
# Face Mask Detection using Convolutional Neural Networks (CNN)

This repository contains a Deep Learning project built with TensorFlow/Keras to detect whether a person in an image is wearing a face mask or not. 

## Table of Contents
- [About the Project](#about-the-project)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Performance and Evaluation](#performance-and-evaluation)
- [How to Use](#how-to-use)
- [Dependencies](#dependencies)

---

## About the Project
With the outbreak of respiratory epidemics, monitoring face mask usage has become highly critical. This project implements a binary image classification system using a Convolutional Neural Network (CNN) that automatically classifies images into two categories:
1. **With Mask** (Label: `1`)
2. **Without Mask** (Label: `0`)

## Dataset
The model is trained on the [Face Mask Dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset) from Kaggle. It consists of:
- **With Mask Images:** 3,725
- **Without Mask Images:** 3,828
- **Total Images:** 7,553

All images are resized to `128x128` pixels and normalized prior to feeding them into the neural network.

## Model Architecture
The neural network architecture is built using Keras Sequential API:

| Layer (type) | Output Shape | Param # | Activation |
| :--- | :--- | :--- | :--- |
| **Conv2D** (32 filters, 3x3) | (None, 126, 126, 32) | 896 | ReLU |
| **MaxPooling2D** (2x2) | (None, 63, 63, 32) | 0 | - |
| **Conv2D** (64 filters, 3x3) | (None, 61, 61, 64) | 18,496 | ReLU |
| **MaxPooling2D** (2x2) | (None, 30, 30, 64) | 0 | - |
| **Flatten** | (None, 57600) | 0 | - |
| **Dense** (128 units) | (None, 128) | 7,372,928 | ReLU |
| **Dropout** (0.5 rate) | (None, 128) | 0 | - |
| **Dense** (64 units) | (None, 64) | 8,256 | ReLU |
| **Dropout** (0.5 rate) | (None, 64) | 0 | - |
| **Dense** (Output layer, 2 units) | (None, 2) | 130 | Sigmoid |

- **Optimizer:** Adam
- **Loss Function:** Sparse Categorical Crossentropy
- **Metrics:** Accuracy

## Performance and Evaluation
The dataset was split into **80% Training** and **20% Testing** data. A 10% validation split was used during training.

- **Training Epochs:** 5
- **Test Accuracy:** ~92.8%
- **Test Loss:** ~0.18

### Loss & Accuracy Curves
During training, validation loss decreased reliably alongside training loss, showcasing stable convergence with minimal overfitting.

## How to Use
To predict an image using the trained model, run the following code snippet:

```python
import cv2
import numpy as np

# Provide the path to your image
input_image_path = 'path_to_your_image.jpg'
input_image = cv2.imread(input_image_path)

# Preprocess the image
input_image_resized = cv2.resize(input_image, (128, 128))
input_image_scaled = input_image_resized / 255.0
input_image_reshaped = np.reshape(input_image_scaled, [1, 128, 128, 3])

# Perform prediction
input_prediction = model.predict(input_image_reshaped)
input_pred_label = np.argmax(input_prediction)

if input_pred_label == 1:
    print("The person in the image is wearing a mask")
else:
    print("The person in the image is not wearing a mask")
```

## Dependencies
- Python 3.x
- TensorFlow / Keras
- OpenCV (cv2)
- NumPy
- Matplotlib
- Pillow (PIL)
- Scikit-learn
```
