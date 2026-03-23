import os
import io
import json
import shutil
import torch
import torch.nn as nn
from torchvision import models
from datetime import datetime
from typing import Dict, Any, Union, Tuple, Optional
from dotenv import load_dotenv

# ==========================================
# IMPORTS
# ==========================================
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload
from google.oauth2 import service_account

# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

DRIVE_FOLDER_ID = os.environ.get("GOOGLE_DRIVE_FOLDER_ID")
if not DRIVE_FOLDER_ID:
    raise RuntimeError("GOOGLE_DRIVE_FOLDER_ID is not set")

SCOPES = ['https://www.googleapis.com/auth/drive']

def get_model(device):
        print(f"🏭 Building ConvNeXt-Tiny...")
        model = models.convnext_tiny(weights='DEFAULT')

        for param in model.features[:-2].parameters():
            param.requires_grad = False

        # Modifying the classifier for Binary Classification
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(model.classifier[2].in_features, 1)
        )
        
        model = model.to(device)

        # Wrap in DataParallel if multiple GPUs are available
        if torch.cuda.device_count() > 1:
            print(f"⚡ Using {torch.cuda.device_count()} GPUs!")
            model = nn.DataParallel(model)
            
        return model

class DriveModelRegistry:
    def __init__(self, folder_id):
        self.folder_id = folder_id
        self.creds = None
        
        # AUTHENTICATION
        self.creds = service_account.Credentials.from_service_account_file(
                        os.environ["GOOGLE_APPLICATION_CREDENTIALS"],
                        scopes=SCOPES
                    )      

        self.service = build('drive', 'v3', credentials=self.creds)

    # ==========================================
    # HELPER METHODS (Upload/Download/Folders)
    # ==========================================

    def _create_remote_folder(self, folder_name, parent_id):
        """Creates a folder if it doesn't exist, returns ID."""
        # Check if exists first to avoid duplicates
        query = f"name = '{folder_name}' and '{parent_id}' in parents and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        results = self.service.files().list(q=query, fields="files(id)").execute()
        files = results.get('files', [])
        
        if files:
            return files[0]['id']
        
        # Create if not found
        file_metadata = {
            'name': folder_name,
            'parents': [parent_id],
            'mimeType': 'application/vnd.google-apps.folder'
        }
        file = self.service.files().create(body=file_metadata, fields='id').execute()
        return file.get('id')

    def _upload_resumable(self, local_path, file_name, folder_id, mime_type):
        """Uploads large files in chunks."""
        print(f"   ⬆️ Starting upload: {file_name}...")
        file_metadata = {'name': file_name, 'parents': [folder_id]}
        media = MediaFileUpload(local_path, mimetype=mime_type, resumable=True)
        request = self.service.files().create(body=file_metadata, media_body=media)
        
        response = None
        while response is None:
            status, response = request.next_chunk()
            if status:
                print(f"      ⏳ Uploaded {int(status.progress() * 100)}%")
        print(f"      ✅ Upload Complete: {file_name}")

    def _download_resumable(self, file_id, local_destination):
        """Downloads large files in chunks."""
        print(f"   ⬇️ Starting download to: {local_destination}...")
        request = self.service.files().get_media(fileId=file_id)
        fh = io.FileIO(local_destination, 'wb')
        downloader = MediaIoBaseDownload(fh, request)
        
        done = False
        while done is False:
            status, done = downloader.next_chunk()
            if status:
                 print(f"      ⏳ Downloaded {int(status.progress() * 100)}%")
        print(f"      ✅ Download Complete.")

    def _find_file_id(self, parent_id, file_name):
        """Finds a file ID inside a specific folder."""
        query = f"name = '{file_name}' and '{parent_id}' in parents and trashed = false"
        results = self.service.files().list(q=query, fields="files(id)").execute()
        files = results.get('files', [])
        return files[0]['id'] if files else None

    # ==========================================
    # CORE METHODS (Save/Load/Search)
    # ==========================================

    def save_model(self, model: Union[nn.Module, str], metrics: Dict[str, Any], identifier: str = "weights"):
        """Saves model weights and metrics to Drive."""
        print(f"🔄 Processing Upload: '{identifier}'...")

        os.makedirs("temp_io", exist_ok=True)
        local_weights = f"temp_io/{identifier}_weights.pth"
        local_metrics = f"temp_io/{identifier}_metrics.json"

        # 1. Prepare Weights
        if isinstance(model, str):
            if not os.path.exists(model):
                raise FileNotFoundError(f"❌ File not found: {model}")
            shutil.copy(model, local_weights)
        else:
            if hasattr(model, 'module'):
                torch.save(model.module.state_dict(), local_weights)
            else:
                torch.save(model.state_dict(), local_weights)

        # 2. Prepare Metrics
        metrics['saved_at'] = datetime.now().isoformat()
        metrics['model_id'] = identifier
        with open(local_metrics, 'w') as f:
            json.dump(metrics, f, indent=4)

        # 3. Upload
        version_folder_id = self._create_remote_folder(identifier, self.folder_id)
        
        self._upload_resumable(local_weights, 'weights.pth', version_folder_id, 'application/octet-stream')
        self._upload_resumable(local_metrics, 'metrics.json', version_folder_id, 'application/json')

        # 4. Cleanup
        shutil.rmtree("temp_io")
        print(f"🎉 SUCCESS! Saved '{identifier}' to Drive.")

    def load_model(self, model_architecture: nn.Module, identifier: str) -> Tuple[nn.Module, Dict]:
        """
        Downloads weights from Drive and loads them into the provided architecture.
        Returns (loaded_model, metrics_dict).
        """
        print(f"🔄 Processing Download: '{identifier}'...")
        os.makedirs("temp_io", exist_ok=True)
        
        # 1. Find the version folder
        folder_id = self._find_file_id(self.folder_id, identifier)
        if not folder_id:
             raise FileNotFoundError(f"❌ Version '{identifier}' not found in Drive.")

        # 2. Find files inside that folder
        weights_id = self._find_file_id(folder_id, 'weights.pth')
        metrics_id = self._find_file_id(folder_id, 'metrics.json')

        if not weights_id or not metrics_id:
            raise FileNotFoundError("❌ Corrupted version: Missing weights.pth or metrics.json")

        # 3. Download Files
        local_weights_path = f"temp_io/{identifier}_weights.pth"
        local_metrics_path = f"temp_io/{identifier}_metrics.json"

        self._download_resumable(weights_id, local_weights_path)
        self._download_resumable(metrics_id, local_metrics_path)

        # 4. Load into Python
        # Load metrics
        with open(local_metrics_path, 'r') as f:
            metrics = json.load(f)

        # Load weights
        # map_location='cpu' ensures it loads even if you don't have a GPU right now
        state_dict = torch.load(local_weights_path, map_location='cpu', weights_only=True)
        
        if hasattr(model_architecture, 'module'):
            model_architecture.module.load_state_dict(state_dict)
        else:
            model_architecture.load_state_dict(state_dict)

        # 5. Cleanup
        shutil.rmtree("temp_io")
        print(f"✅ Model '{identifier}' loaded successfully!")
        return model_architecture, metrics

    def get_best_model_id(self, metric_key="f1_score") -> Optional[str]:
        """
        Scans all folders in the project directory, reads metrics.json, 
        and returns the ID of the best model.
        """
        print(f"🔎 Scanning Drive for best model based on '{metric_key}'...")
        
        # List all subfolders (versions)
        query = f"'{self.folder_id}' in parents and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        results = self.service.files().list(q=query, fields="files(id, name)").execute()
        folders = results.get('files', [])

        best_val = -1.0
        best_id = None

        for folder in folders:
            # Look for metrics.json inside this folder
            metrics_id = self._find_file_id(folder['id'], 'metrics.json')
            
            if metrics_id:
                # Download JSON content directly into memory (no file save needed)
                request = self.service.files().get_media(fileId=metrics_id)
                content = request.execute()
                data = json.loads(content)
                
                val = data.get(metric_key, 0)
                print(f"   📄 Checked {data.get('model_id', 'Unknown')}: {metric_key} = {val}")
                
                if val > best_val:
                    best_val = val
                    best_id = data.get('model_id')

        print(f"⭐ Best Model Found: {best_id} ({metric_key}: {best_val})")
        return best_id

# ==========================================
# USAGE EXAMPLE
# ==========================================
if __name__ == "__main__":
    registry = DriveModelRegistry(DRIVE_FOLDER_ID)

    # --- 1. FIND BEST MODEL ---
    best_id = registry.get_best_model_id("recall")

    # model = get_model(device='cpu')  # or 'cuda' if GPU is available
    metrics = {
        "accuracy": 0.95,
        "f1_score": 0.93,
        "recall": 0.92
    }

    # model = r'best_convnext_focal (1).pth'
    model = get_model(device='cpu')  # or 'cuda' if GPU is available

    # registry.save_model(model, metrics)

    if best_id:
        # --- 2. LOAD IT ---
        # Define empty architecture (must match what was saved)
        model = get_model(device='cpu')  # or 'cuda' if GPU is available
        
        model, stats = registry.load_model(model, best_id)
        
        print(f"\n🎯 Ready for Inference using {best_id}")
        print(f"   Stats: {stats}")
    else:
        print("No models found.")