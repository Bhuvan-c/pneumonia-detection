import os
import sys
import shutil
import zipfile
import threading
import subprocess
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
load_dotenv()
# --- Import Prediction Logic ---
try:
    from predict import load_best_model, predict_image
except ImportError:
    print("❌ Error: Could not import 'predict.py'.")
    sys.exit(1)

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'temp_uploads'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.config['CLIENT_DATA_BASE'] = os.path.join(BASE_DIR, 'uploaded_dir_training')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'zip'}

# Simulation Script Path
SIMULATION_SCRIPT = os.path.join(BASE_DIR, "fedfinal_d", "run_simulation.py")

print(f"Checking Simulation Script Path: {SIMULATION_SCRIPT}")
if not os.path.exists(SIMULATION_SCRIPT):
    print("⚠️ WARNING: run_simulation.py not found at the specified path!")

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['CLIENT_DATA_BASE'], exist_ok=True)

GLOBAL_MODEL = None
DEVICE = None

# 👇 NEW: Global variable to track training status
TRAINING_STATE = {
    'status': 'idle',  # options: idle, training, completed, error
    'message': ''
}

# ==========================================
# 🛠️ HELPER FUNCTIONS
# ==========================================

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

from threading import Lock
MODEL_LOCK = Lock()

def load_model_into_memory():
    global GLOBAL_MODEL, DEVICE
    with MODEL_LOCK:
        if GLOBAL_MODEL is not None:
            return
        print("⏳ Backend: Loading model weights...")
        try:
            GLOBAL_MODEL, DEVICE = load_best_model()
            print("✅ Backend: Model loaded successfully.")
        except Exception as e:
            print(f"⚠️ Backend: Failed to load model: {e}")
            GLOBAL_MODEL = None

        
def cleanup_training_data():
    """Deletes all extracted client folders except the persistent Test Set."""
    folder = app.config['CLIENT_DATA_BASE']
    test_set_id = "client5"  # ⚠️ IMPORTANT: Do not delete the test set!
    
    print(f"🧹 Cleaning up training data in: {folder}")
    
    if not os.path.exists(folder):
        return

    for item in os.listdir(folder):
        item_path = os.path.join(folder, item)
        
        # Skip the test set and any hidden files
        if item == test_set_id or item.startswith('.'):
            continue

        try:
            if os.path.isdir(item_path):
                shutil.rmtree(item_path)  # Deletes the folder and all images inside
                print(f"   - Deleted: {item}")
            else:
                os.remove(item_path) # Deletes loose files
        except Exception as e:
            print(f"   ⚠️ Could not delete {item}: {e}")

def run_simulation_subprocess():
    """Runs the Federated Learning simulation and captures errors."""
    global TRAINING_STATE
    
    # Update Status: TRAINING STARTED
    TRAINING_STATE = {'status': 'training', 'message': 'Simulation in progress...'}
    
    print("\n" + "="*40)
    print("🚀 BACKEND: STARTING TRAINING")
    print("="*40)

    if not os.path.exists(SIMULATION_SCRIPT):
        print(f"❌ CRITICAL ERROR: Could not find {SIMULATION_SCRIPT}")
        TRAINING_STATE = {'status': 'error', 'message': 'Simulation script missing.'}
        return

    try:
        # 1. Force Python to use UTF-8 for the subprocess environment
        my_env = os.environ.copy()
        my_env["PYTHONIOENCODING"] = "utf-8"

        # 2. Run with explicit encoding arguments
        result = subprocess.run(
            [sys.executable, SIMULATION_SCRIPT], 
            capture_output=True, 
            text=True,
            encoding='utf-8',  # READ as UTF-8
            env=my_env         # WRITE as UTF-8
        )
        
        print("--- TRAINING OUTPUT ---")
        print(result.stdout)
        
        if result.returncode != 0:
            print("--- TRAINING ERRORS ---")
            print(result.stderr)
            print(f"❌ Training exited with code {result.returncode}")
            TRAINING_STATE = {'status': 'error', 'message': 'Training script failed.'}
        else:
            print("✅ Training finished successfully.")
            
            # Cleanup Data
            cleanup_training_data()
            
            # Update Status: COMPLETED
            TRAINING_STATE = {'status': 'completed', 'message': 'Training Successful!'}

    except Exception as e:
        print(f"❌ Backend: Exception while running training: {e}")
        TRAINING_STATE = {'status': 'error', 'message': str(e)}

# ==========================================
# 🌐 ROUTES
# ==========================================

@app.route('/')
def home():
    return render_template('index.html')

# 👇 NEW: Endpoint for Frontend to check status
@app.route('/api/training_status', methods=['GET'])
def get_training_status():
    return jsonify(TRAINING_STATE)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    return handle_prediction_request("Local Model Inference")

@app.route('/api/predict_fed', methods=['POST'])
def api_predict_fed():
    load_model_into_memory()
    return handle_prediction_request("Federated Global Model")

def handle_prediction_request(note_text):
    if 'image' not in request.files:
        return jsonify({'error': 'No image part'}), 400
    file = request.files['image']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    if GLOBAL_MODEL is None:
        load_model_into_memory()

    try:
        result = predict_image(filepath, GLOBAL_MODEL, DEVICE, threshold=0.5)
        os.remove(filepath)
        return jsonify({
            'label': result['class'],
            'confidence': result['probability'],
            'note': note_text,
            'is_pneumonia': result['is_pneumonia']
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/train_hospital', methods=['POST'])
def api_train_hospital():
    global TRAINING_STATE
    hospital_id = request.form.get('hospital_id', 'unknown_client')
    start_training = 1
    
    print(f"📥 Received upload for {hospital_id}. Trigger Training: {start_training}")

    client_path = os.path.join(app.config['CLIENT_DATA_BASE'], hospital_id)
    os.makedirs(client_path, exist_ok=True)

    msg = ""

    if 'archive' in request.files:
        file = request.files['archive']
        if file and file.filename.endswith('.zip'):
            filename = secure_filename(file.filename)
            zip_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(zip_path)
            try:
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(client_path)
                os.remove(zip_path)
                msg = f"Extracted ZIP for {hospital_id}"
            except Exception as e:
                print(f"❌ Zip Error: {e}")
                return jsonify({'error': f"Failed to unzip: {e}"}), 500
    elif 'image' in request.files:
        file = request.files['image']
        label = request.form.get('label', '').upper()
        if label in ['NORMAL', 'PNEUMONIA']:
            class_dir = os.path.join(client_path, label)
            os.makedirs(class_dir, exist_ok=True)
            filename = secure_filename(file.filename)
            file.save(os.path.join(class_dir, filename))
            msg = f"Image saved for {hospital_id}"

    if start_training:
        # Reset state before starting
        TRAINING_STATE = {'status': 'training', 'message': 'Starting...'}
        
        # Start simulation in background thread
        thread = threading.Thread(target=run_simulation_subprocess)
        thread.start()
        print("🧵 Simulation thread started.")

    return jsonify({'status': 'success', 'message': msg, 'training_job': start_training})

if __name__ == '__main__':
    # load_model_into_memory()
    print("🖥️  Backend Server Ready at http://localhost:5000")
    app.run(debug=True, port=5000, use_reloader=True)