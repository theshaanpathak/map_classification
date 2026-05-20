# AI-Powered Hyperspectral Image Classification System

## Overview
This project is an end-to-end web-based Artificial Intelligence platform for analyzing and classifying Hyperspectral Images (HSI) using Deep Learning (CNNs). It supports direct ingestion of standard hyperspectral datasets (MAT files) and features a novel mathematical approximation pipeline to convert standard RGB satellite imagery into pseudo-hyperspectral cubes.

## Features
- **Deep Learning Inference**: Run 2D and 3D Convolutional Neural Networks for land-cover classification.
- **RGB to Pseudo-HSI**: Convert standard RGB imagery into pseudo-hyperspectral data via spectral estimation.
- **Interactive UI**: A professional, dark-themed responsive dashboard built with Flask and Bootstrap 5.
- **Rich Analytics**: Visualize confusion matrices, accuracy scores, kappa coefficients, and spectral signatures.
- **Dataset Support**: Native support for Indian Pines and Pavia University benchmarks.

## Installation Guide

### Prerequisites
- Python 3.8+
- pip (Python package installer)

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/hyperspectral-classification.git
cd hyperspectral-classification
```

### Step 2: Install Dependencies
Install all required libraries using the provided `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Step 3: Dataset Setup
To use standard datasets, download them and place them in the `indian_pines/` and `pavia/` directories respectively.
- **Indian Pines**: `Indian_pines_corrected.mat` and `Indian_pines_gt.mat`
- **Pavia University**: `PaviaU.mat` and `PaviaU_gt.mat`

### Step 4: Model Training
To train the model from scratch, run the training pipeline:
```bash
python train_model.py
```
This script will apply PCA, extract spatial patches, build the CNN architectures, and save the best weights to the `saved_models/` directory.

### Step 5: Run the Web Dashboard
Start the Flask backend:
```bash
python app.py
```
Open your browser and navigate to: `http://localhost:5000`

## Project Structure
```
project/
│
├── app.py                   # Main Flask Backend
├── train_model.py           # Model Training Script
├── requirements.txt         # Python Dependencies
├── models/                  # Custom model classes
├── indian_pines/            # Dataset folder
├── pavia/                   # Dataset folder
├── uploads/                 # Temporary user uploads
├── saved_models/            # Trained weights (.keras/.h5)
├── static/                  # CSS, JS, and output images
│   ├── css/
│   ├── js/
│   └── outputs/
├── templates/               # HTML UI Templates
│   ├── base.html
│   ├── index.html
│   ├── upload.html
│   ├── prediction.html
│   ├── analytics.html
│   └── datasets.html
└── utils/                   # Helper Modules
    ├── preprocessing.py
    ├── rgb_to_hsi.py
    ├── visualization.py
    └── metrics.py
```

## Scientific Note on RGB to HSI Conversion
The RGB to Hyperspectral conversion provided in this tool is an educational and artificial simulation. It uses linear combinations of RGB channels with targeted gaussian weights based on standard wavelengths to estimate a continuous spectrum. While useful for pipeline testing and software demonstration, it is **not** a substitute for true physical hyperspectral sensor data.
