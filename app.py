import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2

# Page setup
st.set_page_config(page_title="AI Car Damage Assessment", layout="wide")
st.title("🚗 AI Car Damage & Severity Assessment with Grad-CAM")
st.write("Upload a vehicle photo to detect damage category, severity level, and visual explainability.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Define class names
DAMAGE_CLASSES = [
    'bumper_dent', 'bumper_scratch', 'door_dent', 'door_scratch',
    'glass_shatter', 'head_lamp', 'tail_lamp', 'unknown'
]

SEVERITY_CLASSES = ['01-minor', '02-moderate', '03-severe']

# 2. Model Loading Function
@st.cache_resource
def load_models():
    # Damage Type Model
    type_model = models.resnet50(weights=None)
    type_model.fc = nn.Sequential(
        nn.Linear(type_model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, len(DAMAGE_CLASSES))
    )
    type_model.load_state_dict(
        torch.load("models/model1_damage_type_resnet50.pth", map_location=device, weights_only=True)
    )
    type_model = type_model.to(device)
    type_model.eval()

    # Enable layer4 gradients for Grad-CAM
    for param in type_model.layer4.parameters():
        param.requires_grad = True

    # Severity Model
    sev_model = models.resnet50(weights=None)
    sev_model.fc = nn.Sequential(
        nn.Linear(sev_model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, len(SEVERITY_CLASSES))
    )
    sev_model.load_state_dict(
        torch.load("models/model2_severity_resnet50.pth", map_location=device, weights_only=True)
    )
    sev_model = sev_model.to(device)
    sev_model.eval()

    return type_model, sev_model

damage_type_model, severity_model = load_models()

# 3. Grad-CAM Class
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.hook_handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output
        output.retain_grad()

    def generate(self, input_tensor, target_class=None):
        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()

        self.model.zero_grad()
        target_score = output[0, target_class]
        target_score.backward()

        gradients = self.activations.grad
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze().detach().cpu().numpy()

        cam = np.maximum(cam, 0)
        if cam.max() != 0:
            cam = cam / cam.max()

        return cam, target_class, output

    def remove_hook(self):
        self.hook_handle.remove()

def overlay_cam(image_pil, cam, alpha=0.55):
    img_np = np.array(image_pil.convert('RGB'))
    h, w, _ = img_np.shape
    heatmap = cv2.resize(cam, (w, h))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    superimposed = np.uint8(img_np * (1.0 - alpha) + heatmap_colored * alpha)
    return superimposed

# 4. Image Preprocessing Transform
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 5. UI Layout
uploaded_file = st.file_uploader("Choose a vehicle image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    raw_image = Image.open(uploaded_file).convert("RGB")
    input_tensor = inference_transform(raw_image).unsqueeze(0).to(device)

    with st.spinner("Analyzing damage and generating explainability map..."):
        # Grad-CAM & Damage Type Logits (single forward pass)
        cam_generator = GradCAM(damage_type_model, damage_type_model.layer4[2].conv3)
        cam_mask, pred_type_idx, type_logits = cam_generator.generate(input_tensor)
        cam_generator.remove_hook()
        type_probs = torch.softmax(type_logits.detach(), dim=1)[0].cpu().numpy()

        # Severity Prediction (no gradients needed)
        with torch.no_grad():
            sev_logits = severity_model(input_tensor)
            sev_probs = torch.softmax(sev_logits, dim=1)[0].cpu().numpy()
            pred_sev_idx = int(np.argmax(sev_probs))

        predicted_type = DAMAGE_CLASSES[pred_type_idx]
        type_conf = type_probs[pred_type_idx] * 100

        predicted_sev = SEVERITY_CLASSES[pred_sev_idx]
        sev_conf = sev_probs[pred_sev_idx] * 100

        cam_visual = overlay_cam(raw_image, cam_mask)

    # Display Results with Confidence Scores
    st.subheader("Assessment Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            label="Predicted Damage Type",
            value=predicted_type.replace('_', ' ').title(),
            delta=f"{type_conf:.1f}% Confidence"
        )
    with col2:
        st.metric(
            label="Estimated Severity Level",
            value=predicted_sev.title(),
            delta=f"{sev_conf:.1f}% Confidence"
        )

    st.divider()

    # Visual Display
    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.image(raw_image, caption="Uploaded Original Image", use_container_width=True)
    with img_col2:
        st.image(cam_visual, caption="Grad-CAM Damage Localization", use_container_width=True)

    # Class Probability Breakdown
    st.divider()
    st.subheader("Model Confidence Breakdown")
    prob_col1, prob_col2 = st.columns(2)
    with prob_col1:
        st.write("**Damage Type Probabilities**")
        st.bar_chart({cls.replace('_', ' ').title(): float(p) for cls, p in zip(DAMAGE_CLASSES, type_probs)})
    with prob_col2:
        st.write("**Severity Probabilities**")
        st.bar_chart({cls.title(): float(p) for cls, p in zip(SEVERITY_CLASSES, sev_probs)})