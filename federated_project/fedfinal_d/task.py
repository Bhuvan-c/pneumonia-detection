import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms, models
from torch.amp import autocast, GradScaler
from PIL import Image
import numpy as np
import os
from typing import List, OrderedDict

# Define Device (Automatic switching)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. Custom Dataset ---
class ChestXRayDataset(Dataset):
    def __init__(self, directory, transform=None):
        self.directory = directory
        self.image_paths = []
        self.labels = []
        self.transform = transform

        if not os.path.exists(directory):
            print(f"Warning: {directory} not found.")

        for class_name in ['NORMAL', 'PNEUMONIA']:
            class_dir = os.path.join(self.directory, class_name)
            if os.path.exists(class_dir):
                label = 0 if class_name == 'NORMAL' else 1
                files = [os.path.join(class_dir, f) for f in os.listdir(class_dir)
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                self.image_paths.extend(files)
                self.labels.extend([label] * len(files))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            image = Image.open(self.image_paths[idx]).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, torch.tensor(self.labels[idx], dtype=torch.float32)
        except Exception:
            return torch.zeros((3, 224, 224)), torch.tensor(0.0)

# --- 2. GPU Augmentations ---
class GPUAugment(nn.Module):
    def __init__(self, img_size=224):
        super().__init__()
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        self.aug = nn.Sequential(
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.05, contrast=0.05),
            transforms.Normalize(mean, std)
        )

    def forward(self, x):
        return self.aug(x)

class GPUValidate(nn.Module):
    def __init__(self, img_size=224):
        super().__init__()
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        self.val_aug = nn.Sequential(
            transforms.Resize((img_size, img_size), antialias=True),
            transforms.Normalize(mean, std)
        )
    def forward(self, x):
        return self.val_aug(x)

# --- 3. Focal Loss (Imbalance Handling) ---
class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.80, gamma=2.0, logits=True):
        super().__init__()
        # RECALL CHANGE: alpha increased to 0.80 to prioritize the Positive Class (Pneumonia)
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits

    def forward(self, inputs, targets):
        if self.logits:
            bce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        else:
            bce_loss = nn.functional.binary_cross_entropy(inputs, targets, reduction='none')

        pt = torch.exp(-bce_loss)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_t * (1-pt)**self.gamma * bce_loss
        return focal_loss.mean()

# --- 4. Model Definition ---
def get_model(device=DEVICE):
    model = models.convnext_tiny(weights='DEFAULT')
    for param in model.features[:-2].parameters():
        param.requires_grad = False
        
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(model.classifier[2].in_features, 1)
    )
    model.to(device)
    return model

# --- 5. Data Loading ---
def load_data(data_dir: str, batch_size: int = 32):
    basic_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    
    full_dataset = ChestXRayDataset(data_dir, transform=basic_transform)
    if len(full_dataset) == 0:
        raise ValueError(f"No images found in {data_dir}")

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size], 
                                    generator=torch.Generator().manual_seed(42))

    loader_kwargs = {"batch_size": batch_size, "num_workers": 0, "pin_memory": False, "drop_last": True}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    return train_loader, val_loader

# --- 6. Helper Functions for Weights ---
def get_weights(model: nn.Module) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

def set_weights(model: nn.Module, weights: List[np.ndarray]) -> None:
    params_dict = zip(model.state_dict().keys(), weights)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)

# --- 7. Train & Evaluate Functions ---
def train(model, train_loader, epochs, lr, device=DEVICE):
    # RECALL CHANGE: Ensure high alpha is passed here
    criterion = BinaryFocalLoss(alpha=0.80, gamma=2.0).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    
    # WARNING FIX: Conditional GradScaler
    use_amp = (device.type == 'cuda')
    scaler = GradScaler('cuda', enabled=use_amp)
    gpu_aug = GPUAugment().to(device)
    model.train()
    
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        for imgs, lbls in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True).unsqueeze(1)
            
            with torch.no_grad(): 
                imgs = gpu_aug(imgs)
            
            smooth_lbls = lbls * 0.95 + 0.025 

            optimizer.zero_grad()
            
            # WARNING FIX: Pass device type explicitly
            with autocast(device.type, enabled=use_amp):
                outputs = model(imgs)
                loss = criterion(outputs, smooth_lbls)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            # RECALL CHANGE: Lower training threshold slightly to 0.4
            preds = (torch.sigmoid(outputs) > 0.4).float()
            correct += (preds == lbls).sum().item()
            total += lbls.size(0)

    avg_loss = running_loss / len(train_loader)
    avg_acc = correct / total if total > 0 else 0
    return avg_loss, avg_acc

def test(model, test_loader, device=DEVICE):
    # RECALL CHANGE: Match alpha in validation
    criterion = BinaryFocalLoss(alpha=0.80, gamma=2.0).to(device)
    gpu_val = GPUValidate().to(device)
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    use_amp = (device.type == 'cuda')
    
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True).unsqueeze(1)
            
            imgs = gpu_val(imgs)
            
            with autocast(device.type, enabled=use_amp):
                outputs = model(imgs)
                loss = criterion(outputs, lbls)
                
            running_loss += loss.item()
            # RECALL CHANGE: Validation metric threshold set lower
            preds = (torch.sigmoid(outputs) > 0.35).float()
            correct += (preds == lbls).sum().item()
            total += lbls.size(0)

    avg_loss = running_loss / len(test_loader)
    avg_acc = correct / total if total > 0 else 0
    return avg_loss, avg_acc