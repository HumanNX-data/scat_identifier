import importlib.util
import subprocess
import sys
import os
import glob

required_packages = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "torch": "torch",
    "torchvision": "torchvision",
    "gradio": "gradio",
}

for import_name, package_name in required_packages.items():
    if importlib.util.find_spec(import_name) is None:
        print(f"'{import_name}' not found. Installing '{package_name}'...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, models
from torchvision.transforms import v2
import gradio as gr  
print("All required packages are installed and imported successfully.")

if torch.cuda.is_available():
    device = torch.device("cuda")
    gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(f"Using GPU: {gpu_names}")
else:
    device = torch.device("cpu")
    print("No GPU detected — running on CPU.")

# CNN model architecture
class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        def conv_block(in_channels, out_channels, stride=1):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        self.features = nn.Sequential(
           
            conv_block(3, 16, stride=2),
            conv_block(16, 32),
            conv_block(32, 64),
            conv_block(64, 128),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes), 
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

# import pre-trained models weights from files

# load parent model weights
parent_model_dir = str(input("Enter the checkpoint input path for the parent model:")) # update this path to the directory where your parent model weights are stored
list_of_files = glob.glob(os.path.join(parent_model_dir, "base_model_*.pt"))
latest_parent_model_path = max(list_of_files, key=os.path.getctime) # picks the latest file based on creation time (edit if best model is not the latest)
checkpoint = torch.load(latest_parent_model_path, map_location=device, weights_only=False)
saved_classes = checkpoint["class_names"]
parent_model = CNN(num_classes=len(saved_classes)).to(device)
parent_model.load_state_dict(checkpoint["model_state_dict"])
parent_model.eval()  # set the parent model to evaluation mode

# load student model weights
student_model_dir = str(input("Enter the checkpoint input path for the student model:")) # update this path to the directory where your student model weights are stored
list_of_files = glob.glob(os.path.join(student_model_dir, "student_model_*.pt"))
latest_student_model_path = max(list_of_files, key=os.path.getctime) # picks the latest file based on creation time (edit if best model is not the latest)
checkpoint = torch.load(latest_student_model_path, map_location=device, weights_only=False)
student_model = CNN(num_classes=len(saved_classes)).to(device)
student_model.load_state_dict(checkpoint["model_state_dict"])
student_model.eval()  # set the student model to evaluation mode

print("Parent and student model weights loaded successfully.")

# implement a function to predict the class of an input image using the student model
def predict_image(image,model):
    if image is None:
        return "Please upload an image."

    # to be passed directly when this function is used outside the interface.
    if isinstance(model, str):
        selected_models = {"Parent": parent_model, "Student": student_model}
        model = selected_models.get(model)
        if model is None:
            return "Please select either the parent or student model."

    # convert the input image to RGB, then resize and normalize it.
    transform = v2.Compose([
        v2.Resize((224, 224)),
        v2.ToTensor(),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    # make prediction using the provided model
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted_class = torch.max(outputs, 1)

    return saved_classes[predicted_class.item()]

# create a Gradio interface
iface = gr.Interface(
    fn = predict_image,
    inputs = [gr.Image(type="pil"), gr.Dropdown(choices=["Parent", "Student"], label="Select Model")],
    outputs = gr.Textbox(label="Predicted Phylogenetic Order"),
    title = "Scat Identification",
    description = "Upload an image of a scat and select a model (parent or student) to predict its Phylogenetic Order."
)

# launch the Gradio interface
iface.launch()