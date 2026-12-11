# 🚗 AI Car Damage & Severity Assessment with Grad-CAM

An end-to-end deep learning web application built with **PyTorch (ResNet-50)**, **OpenCV**, and **Streamlit** that classifies vehicle damage types, estimates severity levels, generates automated triage recommendations, and provides visual explainability via **Grad-CAM** heatmaps[cite: 21, 22].

---

## ✨ Features

- **Dual-Model Inference Pipeline (Transfer Learning with ResNet-50):**
  - **Model 1 — Damage Type Classifier:** Categorizes vehicle damage into 8 classes (`bumper_dent`, `bumper_scratch`, `door_dent`, `door_scratch`, `glass_shatter`, `head_lamp`, `tail_lamp`, `unknown`)[cite: 21, 22].
  - **Model 2 — Severity Estimator:** Assesses structural impact across 3 severity tiers (`01-minor`, `02-moderate`, `03-severe`)[cite: 21, 22].
- **Auto-Generated Triage Summary:** Combines damage type and severity predictions into an actionable routing recommendation (e.g., express cosmetic repair / PDR desk, body-shop repair & parts replacement estimate, or senior surveyor structural inspection & total-loss review)[cite: 22].
- **Visual Explainability (Grad-CAM):** Hooks into the final convolutional block (`layer4[2].conv3`) of the ResNet-50 backbone to highlight the exact image regions driving the prediction[cite: 21, 22].
- **Interactive Streamlit Dashboard:** Displays confidence metrics, side-by-side original vs. Grad-CAM heatmap overlays, and class probability bar charts[cite: 21].

---

## 📊 Model Performance

Both models were trained for 15 epochs using pre-trained ImageNet ResNet-50 backbones with custom classification heads (`Linear(2048, 256) → ReLU → Dropout(0.3) → Linear(256, num_classes)`), `CrossEntropyLoss`, and `Adam(lr=0.001)`[cite: 22]:

| Model | Task | Classes | Validation Accuracy | Weighted F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **Model 1** | Damage Type Classification | 8 | 80.88% | 0.8037 |
| **Model 2** | Severity Level Estimation | 3 | 62.50% | 0.6024 |[cite: 22]

---

## 🛠️ Tech Stack

- **Deep Learning:** PyTorch, Torchvision (ResNet-50)
- **Computer Vision & Explainability:** OpenCV, Pillow (PIL), Custom Grad-CAM
- **Data Processing & Evaluation:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
- **Web Application:** Streamlit[cite: 21, 22]

---

## 📁 Project Structure

```text
Car-Damage-Severity-Assessment/
├── app_3.py                              # Streamlit web application
├── CarDamageDataset(GradCAM).ipynb       # End-to-end training, evaluation & Grad-CAM notebook
├── models/
│   ├── model1_damage_type_resnet50.pth   # Trained weights for Damage Type model
│   └── model2_severity_resnet50.pth      # Trained weights for Severity model
├── requirements.txt                      # Python dependencies
└── README.md                             # Project documentation
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- PyTorch, Torchvision, OpenCV, Pillow, NumPy, and Streamlit[cite: 21, 22]

### Installation & Local Execution

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd Car-Damage-Severity-Assessment
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app_3.py
   ```
