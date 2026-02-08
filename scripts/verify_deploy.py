import os
import sys
import torch
import time
import copy
import numpy as np

# ---------------------------------------------------------
# Ensure the script can read modules from the project root directory
# ---------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from models.vanillanet import VanillaNetASR, AdvancedVanillaBlock
from utils.tokenizer import CTCTokenizer

# ==========================================
# Helper Functions
# ==========================================

def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_difference(output1, output2):
    """Check maximum absolute difference between two tensors"""
    # Ensure comparison happens on CPU
    diff = (output1 - output2).abs().max().item()
    return diff

def benchmark_model(model, input_tensor, device="cuda", n_warmup=50, n_runs=1000):
    """
    Professional benchmarking function (Latency & FPS)
    """
    model.eval()
    model.to(device)
    input_tensor = input_tensor.to(device)

    # 1. Warm-up
    # GPU needs time to reach high-performance state; run a few dummy passes first.
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(input_tensor)
    
    # Ensure warm-up is complete
    if device == "cuda":
        torch.cuda.synchronize() 
        
    # 2. Start timing
    start_time = time.perf_counter()
    
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(input_tensor)
            
    if device == "cuda":
        torch.cuda.synchronize() # Wait for all GPU operations to finish
        
    end_time = time.perf_counter()
    
    avg_time_ms = ((end_time - start_time) / n_runs) * 1000
    fps = 1000 / avg_time_ms
    
    return avg_time_ms, fps

# ==========================================
# Main Verification Process
# ==========================================

def verify_deployment_full(train_ckpt, deploy_ckpt, vocab_path="vocab.json"):
    # 1. Setup Environment
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔥 Testing Device: {device}")

    # 2. Load Tokenizer
    if not os.path.exists(vocab_path):
        print(f"⚠️ {vocab_path} not found, cannot initialize model.")
        return
    tokenizer = CTCTokenizer.load(vocab_path)
    vocab_size = len(tokenizer)

    # ------------------------------------------------
    # A. Load Training Model (Training Mode)
    # ------------------------------------------------
    print(f"\n📥 Loading Original Model (Training Mode): {os.path.basename(train_ckpt)}")
    train_model = VanillaNetASR(vocab_size=vocab_size, deploy=False)
    train_model.load_state_dict(torch.load(train_ckpt, map_location=device))
    train_model.to(device)
    train_model.eval()
    
    # ⚠️ IMPORTANT: For fair comparison, force lambda=1.0 on the original model (Simulate Linearity)
    # Otherwise, the non-linear layers would still be active, causing numerical mismatch with the single-layer conv.
    print("   🔧 Forcing original model Lambda = 1.0 for numerical comparison...")
    for m in train_model.modules():
        if isinstance(m, AdvancedVanillaBlock):
            m.current_lambda = 1.0

    # ------------------------------------------------
    # B. Load Deployment Model (Deployment Mode)
    # ------------------------------------------------
    print(f"📥 Loading Deployment Model (Deploy Mode): {os.path.basename(deploy_ckpt)}")
    deploy_model = VanillaNetASR(vocab_size=vocab_size, deploy=True)
    deploy_model.load_state_dict(torch.load(deploy_ckpt, map_location=device))
    deploy_model.to(device)
    deploy_model.eval()

    # ------------------------------------------------
    # C. Phase 1: Parameter Comparison
    # ------------------------------------------------
    print("\n" + "="*50)
    print("📊 Phase 1: Parameter Comparison")
    print("-" * 50)
    
    params_train = count_parameters(train_model)
    params_deploy = count_parameters(deploy_model)
    
    print(f"  [Original] Params: {params_train:,} ({params_train/1e6:.2f} M)")
    print(f"  [Deploy]   Params: {params_deploy:,} ({params_deploy/1e6:.2f} M)")
    
    diff_params = params_train - params_deploy
    print(f"  📉 Reduction Result: Reduced {diff_params:,} parameters")
    
    if diff_params > 0:
        print("  ✅ Check Passed: Parameters reduced.")
    else:
        print("  ❌ Check Failed: No change in parameters!")

    # ------------------------------------------------
    # D. Phase 2: Output Consistency Check (Sanity Check)
    # ------------------------------------------------
    print("\n" + "="*50)
    print("🧪 Phase 2: Output Consistency Check (Sanity Check)")
    print("-" * 50)
    
    # Dummy Data: Batch=1, Channel=1, Freq=80, Time=200
    dummy_input = torch.randn(1, 1, 80, 200).to(device)
    
    with torch.no_grad():
        out_original = train_model(dummy_input)
        out_fused = deploy_model(dummy_input)

    diff_val = check_difference(out_original, out_fused)
    print(f"  Max Absolute Difference: {diff_val:.8f}")

    # Set a tolerance threshold (floating point operations may cause slight deviations, usually 1e-5 ~ 1e-3)
    if diff_val < 1e-3:
        print("  ✅ Check Passed! Results are consistent before and after merge.")
    else:
        print("  ❌ Warning! Difference is too large, check merge logic.")

    # ------------------------------------------------
    # E. Phase 3: Speed Benchmark
    # ------------------------------------------------
    print("\n" + "="*50)
    print("🏎️ Phase 3: Speed Benchmark")
    print("-" * 50)
    print("  Running stress test (Loops=1000)...")

    time_original, fps_original = benchmark_model(train_model, dummy_input, device=device)
    time_fused, fps_fused = benchmark_model(deploy_model, dummy_input, device=device)

    print(f"\n  [Original Model] Latency: {time_original:.4f} ms | FPS: {fps_original:.1f}")
    print(f"  [Merged Model]   Latency: {time_fused:.4f} ms | FPS: {fps_fused:.1f}")

    speedup = (time_original - time_fused) / time_original * 100
    print("-" * 50)
    print(f"  🚀 Speedup: {speedup:.2f}%")
    print("="*50 + "\n")

if __name__ == "__main__":
    # File Paths
    TRAIN_CKPT = os.path.join(project_root, "vanillanet_asr_best_val.pth") # Weights after training
    DEPLOY_CKPT = os.path.join(project_root, "vanillanet_asr_deploy.pth")       # Weights after conversion
    VOCAB_PATH = os.path.join(project_root, "vocab.json")
    
    # Check if files exist
    if not os.path.exists(TRAIN_CKPT) or not os.path.exists(DEPLOY_CKPT):
        print("❌ Model weight files not found!")
        print(f"Please check:\n1. {TRAIN_CKPT} (Generated after training)\n2. {DEPLOY_CKPT} (Generated after running convert_to_deploy.py)")
    else:
        verify_deployment_full(TRAIN_CKPT, DEPLOY_CKPT, VOCAB_PATH)