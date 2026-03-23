import torch
import os
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import update


def predict_image(image_path, model, device, threshold=0.5, show_plot=False):
    """
    Predicts Pneumonia vs Normal for a single image path.
    """
    
    # 1. Validation Transform 
    transform = transforms.Compose([
        transforms.Resize((224, 224), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # 2. Load and Preprocess
    try:
        image = Image.open(image_path).convert('RGB')
        img_tensor = transform(image)
        img_tensor = img_tensor.unsqueeze(0).to(device) # Add batch dimension (1, 3, 224, 224)
    except Exception as e:
        return {"error": f"Could not load image: {e}"}

    # 3. Inference
    model.eval()
    with torch.no_grad():
        logits = model(img_tensor)
        probability = torch.sigmoid(logits).item()

    # 4. Decision
    # Recall: Class 1 is PNEUMONIA, Class 0 is NORMAL
    is_pneumonia = probability > threshold
    label = "PNEUMONIA" if is_pneumonia else "NORMAL"
    
    # 5. Output Construction
    result = {
        "class": label,
        "probability": probability, # Raw probability of being Pneumonia
        "is_pneumonia": is_pneumonia
    }

    # 6. Visualization
    if show_plot:
        plt.figure(figsize=(4, 4))
        plt.imshow(image)
        plt.axis('off')
        
        # Color code the title: Red for Pneumonia, Green for Normal
        color = 'red' if is_pneumonia else 'green'
        plt.title(f"Pred: {label}\nProb: {probability:.2%}", color=color, fontsize=14)
        plt.show()

    return result

# --- Setup Architecture & Weights ---

def load_best_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    registry = update.DriveModelRegistry(update.DRIVE_FOLDER_ID)

    # --- 1. FIND BEST MODEL ---
    best_id = registry.get_best_model_id("recall")
    if not best_id:
        raise FileNotFoundError("Could not find any models in Drive.")

    model = update.get_model(device=device)
    
    # registry.load_model ALREADY loads the weights into 'model'
    # It also returns metrics (stats), which we can ignore here
    model, _ = registry.load_model(model, best_id)
    
    # No need to manually load state_dict here, it's already done above.
    
    model.to(device)
    model.eval()
    return model, device

# ==========================================
# USAGE
# ==========================================
if __name__ == "__main__":
    # 1. Load Model
    try:
        model, device = load_best_model()
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        exit()

    # 2. Define the path to an image
    # Ensure this path is correct on your local machine
    test_img_path = r'png_to_jpeg_converted\NORMAL\NORMAL_6.jpg'

    # 3. Run Prediction
    if os.path.exists(test_img_path):
        result = predict_image(test_img_path, model, device, threshold=0.5)
        print(f"📄 Detailed Result: {result}")
    else:
        print(f"⚠️ Test image not found at: {test_img_path}")