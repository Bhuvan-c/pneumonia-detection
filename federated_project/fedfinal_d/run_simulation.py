import subprocess
import sys
import os
import time
import torch
import glob

# Try imports, but don't crash if missing (for debugging)
try:
    from update import DriveModelRegistry, CLIENT_SECRETS_FILE, DRIVE_FOLDER_ID, get_model
except ImportError:
    DriveModelRegistry = None
try:
    from eval_global import get_evaluation_metrics
except ImportError:
    get_evaluation_metrics = None

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
SERVER_ADDRESS = "127.0.0.1:8080"
NUM_ROUNDS = 1 
METRIC_TO_OPTIMIZE = "recall"

# Directories (Using Absolute Paths)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 👇 NEW: Define the Project Root (Go up one level from 'fedfinal_d')
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

# 👇 UPDATE: Point to the data in the Project Root
BASE_DATA_DIR = os.path.join(PROJECT_ROOT, "uploaded_dir_training")
GLOBAL_WEIGHTS_DIR = os.path.join(BASE_DIR, "global_weights")
INITIAL_WEIGHTS_PATH = os.path.join(GLOBAL_WEIGHTS_DIR, "initial_start.pth")
BEST_LOCAL_MODEL_PATH = os.path.join(GLOBAL_WEIGHTS_DIR, "best_model.pth")


# Test Set Configuration
TEST_SET_ID = "client5"
GLOBAL_TEST_SET_PATH = os.path.join(BASE_DATA_DIR, TEST_SET_ID)

def get_client_paths():
    """Dynamically finds all valid client folders."""
    print(f"🔎 Scanning for data in: {BASE_DATA_DIR}")
    
    if not os.path.exists(BASE_DATA_DIR):
        print(f"❌ Error: Data directory not found.")
        return []

    all_folders = [f.path for f in os.scandir(BASE_DATA_DIR) if f.is_dir()]
    client_paths = []
    
    for p in all_folders:
        folder_name = os.path.basename(p)
        # Check if folder actually has images inside (simple check)
        if folder_name != TEST_SET_ID:
            # Check for subfolders or images
            has_data = len(glob.glob(os.path.join(p, "*", "*"))) > 0 or len(glob.glob(os.path.join(p, "*"))) > 0
            if has_data:
                client_paths.append(p)
            else:
                print(f"⚠️ Skipping empty client folder: {folder_name}")

    print(f"✅ Found {len(client_paths)} active clients: {[os.path.basename(p) for p in client_paths]}")
    return client_paths

def run_server(num_clients, initial_weights=None):
    cmd = [
        sys.executable, "server_app.py",
        "--server-address", SERVER_ADDRESS,
        "--num-rounds", str(NUM_ROUNDS),
        "--min-clients", str(num_clients)
    ]
    if initial_weights and os.path.exists(initial_weights):
        cmd.extend(["--initial-weights", initial_weights])
    
    return subprocess.Popen(cmd)

def run_client(cid, data_path):
    cmd = [
        sys.executable, "client_app.py",
        "--server-address", SERVER_ADDRESS,
        "--data-dir", data_path,
        "--cid", str(cid)
    ]
    return subprocess.Popen(cmd)

def main():
    print(f"🚀 STARTING TRAINING")
    os.makedirs(GLOBAL_WEIGHTS_DIR, exist_ok=True)

    client_paths = get_client_paths()
    num_clients = len(client_paths)
    
    if num_clients == 0:
        print("❌ ABORTING: No client data found. Upload data via Frontend first.")
        sys.exit(1)

    # 1. Start Server
    print(f"🛠 Starting Server (Expecting {num_clients} clients)...")
    server_process = run_server(num_clients, INITIAL_WEIGHTS_PATH if os.path.exists(INITIAL_WEIGHTS_PATH) else None)
    time.sleep(5) 

    # 2. Start Clients
    client_processes = []
    for i, path in enumerate(client_paths):
        print(f"   -> Starting Client {i} ({os.path.basename(path)})")
        p = run_client(i, path)
        client_processes.append(p)

    # 3. Wait
    server_process.wait()
    print("✅ Server finished.")
    
    for p in client_processes:
        p.terminate()

    # 4. Mock Evaluate (if missing) or Real Evaluate
    if os.path.exists(BEST_LOCAL_MODEL_PATH) and get_evaluation_metrics:
        print("📊 Evaluating...")
        try:
            metrics, _ = get_evaluation_metrics(BEST_LOCAL_MODEL_PATH, GLOBAL_TEST_SET_PATH)
            print(f"   Recall: {metrics.get('recall', 0):.4f}")
        except Exception as e:
            print(f"⚠️ Evaluation error: {e}")
    else:
        print("ℹ️ Skipping Evaluation (Model file or Eval script missing)")

if __name__ == "__main__":
    main()