import os
import sys
import torch

# ---------------------------------------------------------
# Ensure the script can read modules from the project root directory
# ---------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from models.vanillanet import VanillaNetASR
from utils.tokenizer import CTCTokenizer

def convert_to_deploy(input_model_path, output_model_path, vocab_path="vocab.json"):
    """
    Load the trained VanillaNet ASR model, perform layer fusion, 
    and save it in the deployment-optimized format.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Device used: {device}")

    # 1. Ensure vocabulary file exists
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Vocabulary file not found at {vocab_path}. Please check the path.")
    
    tokenizer = CTCTokenizer.load(vocab_path)
    print(f"📖 Vocabulary loaded (Vocab Size: {len(tokenizer)})")

    # 2. Ensure input weights exist
    if not os.path.exists(input_model_path):
        raise FileNotFoundError(f"Model weights not found at {input_model_path}. Please verify training completion.")

    # 3. Initialize model (Training Mode Structure)
    print("🏗️ Initializing original VanillaNetASR...")
    model = VanillaNetASR(vocab_size=len(tokenizer), deploy=False).to(device)
    
    # Load weights
    print(f"📥 Loading training weights: {input_model_path}")
    model.load_state_dict(torch.load(input_model_path, map_location=device))

    # 4. 🌟 Key Step: Execute Layer Fusion (Merge) 🌟
    model.eval() # Must switch to eval mode first (Fix BN statistics)
    model.switch_to_deploy() 
    
    # 5. Save deployment model (Smaller size, simpler structure)
    torch.save(model.state_dict(), output_model_path)
    
    print(f"✅ Model conversion successful!")
    print(f"💾 Deployment model saved to: {output_model_path}")
    print("🚀 It is now a pure single-layer convolution structure!")

if __name__ == "__main__":
    # You can modify the filenames here as needed
    INPUT_WEIGHTS = "vanillanet_asr_best_val.pth"  # or "vanillanet_asr_best_val.pth"
    OUTPUT_WEIGHTS = "vanillanet_asr_deploy.pth"
    
    # If weight files are in the parent directory (project root)
    input_path = os.path.join(project_root, INPUT_WEIGHTS)
    output_path = os.path.join(project_root, OUTPUT_WEIGHTS)
    vocab_path = os.path.join(project_root, "vocab.json")
    
    convert_to_deploy(input_path, output_path, vocab_path)