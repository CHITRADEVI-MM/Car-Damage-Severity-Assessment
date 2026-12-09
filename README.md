# 🚗 AI Car Damage & Severity Assessment with Grad-CAM

An end-to-end deep learning web application built with **PyTorch (ResNet-50)**, **OpenCV**, and **Streamlit** that classifies vehicle damage types, estimates severity levels, generates automated triage recommendations, and provides visual explainability via **Grad-CAM** heatmaps.

---

## ✨ Features

- **Dual-Model Inference Pipeline (Transfer Learning with ResNet-50):**
  - **Model 1 — Damage Type Classifier:** Categorizes vehicle damage into 8 classes (`bumper_dent`, `bumper_scratch`, `door_dent`, `door_scratch`, `glass_shatter`, `head_lamp`, `tail_lamp`, `unknown`).
  - **Model 2 — Severity Estimator:** Assesses structural impact across 3 severity tiers (`01-minor`, `02-moderate`, `03-severe`).
- **Auto-Generated Triage Summary:** Combines damage type and severity predictions into an actionable routing recommendation (e.g., express cosmetic repair, body-shop estimate, or senior surveyor inspection).
- **Visual Explainability (Grad-CAM):** Hooks into the final convolutional block (`layer4[2].conv3`) of the ResNet-50 backbone to highlight the exact image regions driving the prediction.
- **Interactive Streamlit Dashboard:** Displays confidence metrics, triage summary banners, side-by-side original vs. Grad-CAM heatmap overlays, and class probability bar charts.

---

## 📊 Model Performance

Both models were trained for 15 epochs using pre-trained ImageNet ResNet-50 backbones with custom classification heads (`Linear(2048, 256) → ReLU → Dropout(0.3) → Linear(256, num_classes)`), `CrossEntropyLoss`, and `Adam(lr=0.001)`.

| Model | Task | Classes | Validation Accuracy | Weighted F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **Model 1** | Damage Type Classification | 8 | 80.88% | 0.8037 |
| **Model 2** | Severity Level Estimation | 3 | 62.50% | 0.6024 |

---

## 🛠️ Tech Stack

- **Deep Learning:** PyTorch, Torchvision (ResNet-50)
- **Computer Vision & Explainability:** OpenCV, Pillow (PIL), Custom Grad-CAM
- **Data Processing & Evaluation:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
- **Web Application:** Streamlit

---

## 📁 Project Structure

```text
Car-Damage-Severity-Assessment/
├── app.py                                # Streamlit web application
├── CarDamageDataset.ipynb                # End-to-end training, evaluation & Grad-CAM notebook
├── models/
│   ├── model1_damage_type_resnet50.pth   # Trained weights for Damage Type model
│   └── model2_severity_resnet50.pth      # Trained weights for Severity model
├── requirements.txt                      # Python dependencies
└── README.md                             # Project documentation
