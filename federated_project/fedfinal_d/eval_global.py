import argparse
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, recall_score, f1_score
import matplotlib.pyplot as plt

# Import definitions from task.py
from task import (get_model, test, ChestXRayDataset, DEVICE, GPUValidate)

def get_evaluation_metrics(weights_path, test_data_dir):
    """
    Evaluates the model and returns a dictionary of metrics.
    """
    print(f"\n🔍 EVALUATING MODEL: {weights_path}")
    
    # 1. Initialize Model
    model = get_model(DEVICE)
    
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"❌ Weights not found at {weights_path}")

    if not os.path.exists(test_data_dir):
        raise FileNotFoundError(f"❌ Test directory not found: {test_data_dir}")

    # 2. Load Weights
    try:
        # weights_only=False fixes PyTorch 2.6+ OrderedDict loading issues
        state_dict = torch.load(weights_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(state_dict)
        print("✅ Weights loaded into model.")
    except Exception as e:
        raise RuntimeError(f"❌ Failed to load state dict: {e}")

    # 3. Prepare Test Data
    basic_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    
    test_ds = ChestXRayDataset(test_data_dir, transform=basic_transform)
    if len(test_ds) == 0:
        raise ValueError("⚠️ Test set is empty.")

    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    
    # 4. Detailed Evaluation
    model.eval()
    val_aug = GPUValidate().to(DEVICE)
    y_true, y_pred = [], []
    
    # Threshold for High Recall strategy
    THRESHOLD = 0.5

    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs = imgs.to(DEVICE)
            imgs = val_aug(imgs)
            
            outputs = model(imgs)
            preds = (torch.sigmoid(outputs) > THRESHOLD).float().cpu().numpy()
            
            y_pred.extend(preds.flatten())
            y_true.extend(lbls.numpy().flatten())

    # 5. Calculate Metrics
    # Calculate macro/weighted averages or specific class metrics
    acc = accuracy_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred) # Binary recall (Pneumonia)
    f1 = f1_score(y_true, y_pred)
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['NORMAL', 'PNEUMONIA'], digits=4))

    metrics = {
        "accuracy": float(acc),
        "recall": float(rec),
        "f1_score": float(f1)
    }

    return metrics, model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="global_weights/best_model.pth")
    parser.add_argument("--test-dir", type=str, required=True)
    args = parser.parse_args()
    
    try:
        metrics, _ = get_evaluation_metrics(args.weights, args.test_dir)
        print(f"✅ Final Metrics: {metrics}")
    except Exception as e:
        print(e)