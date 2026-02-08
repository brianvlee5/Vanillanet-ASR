import os

# ==========================================
# Path Configuration
# ==========================================

# 1. Get the absolute path of the current file (config.py)
_CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. Resolve the project root directory (parent directory of config.py)
_PROJECT_ROOT = os.path.dirname(_CONFIG_DIR)

# 3. Set the default dataset path (defaults to data/LibriSpeech under project root)
# Users can override this setting via the 'DATA_ROOT' environment variable
DATA_ROOT = os.getenv(
    "DATA_ROOT", 
    os.path.join(_PROJECT_ROOT, "data", "LibriSpeech", "train-clean-100")
)

# ==========================================
# Training Hyperparameters
# ==========================================
NUM_EPOCHS = 1          # Total number of training epochs
BATCH_SIZE = 16         # Batch size
LEARNING_RATE = 0.001   # Initial learning rate
NUM_WORKERS = 4         # Number of worker threads for DataLoader

# ==========================================
# Helper Functions
# ==========================================

def check_paths():
    """
    Check paths and print a warning if missing.
    Does not raise an error, as the user might not have downloaded the data yet.
    """
    if os.path.exists(DATA_ROOT):
        print(f"✅ [Config] Dataset path confirmed: {DATA_ROOT}")
    else:
        print(f"⚠️ [Config] Warning: Dataset path not found at {DATA_ROOT}")
        print("    Please verify if the data is downloaded or placed in the 'data/' folder.")