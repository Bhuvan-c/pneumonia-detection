import torch
import os

# Just the filename, no folder path needed if it's in the same directory
ckpt_path = 'best_convnext_focal (1).pth'

# Check if it exists before loading to avoid the crash
if os.path.exists(ckpt_path):
    print(f"✅ Found file at: {os.path.abspath(ckpt_path)}")
    sd = torch.load(ckpt_path, map_location="cpu")
    
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
        
    for k, v in sd.items():
        try:
            print(k, tuple(v.shape))
        except Exception:
            print(k, type(v))
else:
    print(f"❌ File not found. Current working directory is: {os.getcwd()}")
    print("Files in this directory:", os.listdir())