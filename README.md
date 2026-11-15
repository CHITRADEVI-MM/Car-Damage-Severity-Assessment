# Car-Damage-Severity-Assessment
End-to-end vehicle damage classification and severity estimation web app built with PyTorch (ResNet-50), Grad-CAM explainability, and Streamlit.
# 🚗 AI Car Damage & Severity Assessment with Grad-CAM

An end-to-end deep learning web application built with **PyTorch**, **ResNet-50**, and **Streamlit** that classifies vehicle damage categories, estimates damage severity levels, and provides visual explainability using **Grad-CAM** heatmaps.

## Features

- **Dual-Model Inference Pipeline:**
  - **Damage Type Classifier:** Categorizes vehicle damage into 8 classes (`bumper_dent`, `bumper_scratch`, `door_dent`, `door_scratch`, `glass_shatter`, `head_lamp`, `tail_lamp`, `unknown`).
  - **Severity Estimator:** Assesses structural impact across 3 severity tiers (`01-minor`, `02-moderate`, `03-severe`).
- **Visual Explainability (Grad-CAM):** Hooks into the final convolutional block (`layer4[2].conv3`) of the ResNet-50 backbone to highlight the exact image regions driving the prediction.
- **Interactive Dashboard:** Displays confidence metrics, side-by-side original vs. heatmap overlays, and class probability distributions.

## Installation & Local Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<CHITRADEVI-MM>/<Car-Damage-Severity-Assessment>.git
   cd <Car-Damage-Severity-Assessment>
