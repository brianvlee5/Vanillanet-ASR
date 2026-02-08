import os
import sys
import torch
import torchaudio
import torchaudio.transforms as T
import argparse
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf  # 核心解法：直接用這個讀，不靠 torchaudio

# ---------------------------------------------------------
# 環境設定
# ---------------------------------------------------------
# 確保能讀取專案模組
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from models.vanillanet import VanillaNetASR, AdvancedVanillaBlock
from utils.tokenizer import CTCTokenizer
from utils.decoder import greedy_decoder

# ==========================================
# 1. 設定與工具函式
# ==========================================
SAMPLE_RATE = 16000
N_MELS = 80

def count_parameters(model):
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def load_inference_model(checkpoint_path, vocab_size, device, deploy_mode=False):
    """
    Load model weights.
    """
    mode_str = "Deployment Mode" if deploy_mode else "Training Mode"
    print(f"🏗️ Initializing Model: {mode_str}")
    
    # Initialize model structure
    model = VanillaNetASR(vocab_size=vocab_size, deploy=deploy_mode)
    
    # Load weights
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
    print(f"📥 Loading weights: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval()
    
    # Force Lambda to 1.0 for original model
    if not deploy_mode:
        print("🔧 [Training Mode] Forcing lambda = 1.0")
        for module in model.modules():
            if isinstance(module, AdvancedVanillaBlock):
                module.current_lambda = 1.0
                
    return model

def preprocess_audio(audio_path, device):
    """
    Load and preprocess audio using SoundFile (Bypassing torchaudio.load).
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
    # ---------------------------------------------------------
    # 🔥 核心修改：直接使用 soundfile 讀取，繞過 torchaudio.load
    # ---------------------------------------------------------
    try:
        # sf.read 回傳: audio_np (Time, Channels), sample_rate
        audio_np, sr = sf.read(audio_path)
    except Exception as e:
        raise RuntimeError(f"SoundFile failed to read audio: {e}")

    # 轉成 Tensor
    waveform = torch.from_numpy(audio_np).float()
    
    # 形狀調整：soundfile 是 (Time, Channels)，但 PyTorch 需要 (Channels, Time)
    if waveform.dim() == 1:
        # 單聲道: [Time] -> [1, Time]
        waveform = waveform.unsqueeze(0)
    else:
        # 多聲道: [Time, Channels] -> [Channels, Time]
        waveform = waveform.t()
    
    # B. 重取樣 (Resample)
    if sr != SAMPLE_RATE:
        resampler = T.Resample(sr, SAMPLE_RATE)
        waveform = resampler(waveform)
    
    # 多聲道轉單聲道
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
        
    # C. 轉 Mel Spectrogram
    mel_transform = T.MelSpectrogram(
        sample_rate=SAMPLE_RATE, 
        n_fft=400, 
        win_length=400, 
        hop_length=160, 
        n_mels=N_MELS
    )
    amplitude_to_db = T.AmplitudeToDB()
    
    mel_spec = mel_transform(waveform)
    log_mel_spec = amplitude_to_db(mel_spec) # [1, 80, Time]
    
    # D. 增加 Batch 維度
    input_tensor = log_mel_spec.unsqueeze(0).to(device)
    
    return input_tensor, log_mel_spec

def predict_single_file(audio_path, model, tokenizer, device, show_plot=False):
    """Perform inference on a single file."""
    try:
        # 1. Preprocessing
        input_tensor, spec_tensor = preprocess_audio(audio_path, device)
        
        # 2. Model Prediction
        with torch.no_grad():
            output = model(input_tensor) # [1, Out_Time, Vocab]
            
        # 3. Decoding
        pred_text = greedy_decoder(output, tokenizer)[0]
        
        # 4. Display Information
        print("\n" + "="*40)
        print(f"🎧 Audio: {os.path.basename(audio_path)}")
        
        # Count Parameters
        params = count_parameters(model)
        print(f"📊 Model Params: {params:,} (Approx. {params/1e6:.2f} M)")
        print(f"🤖 Recognition Result: \n{pred_text}")
        print("="*40 + "\n")
        
        # 5. Plotting
        if show_plot:
            plt.figure(figsize=(10, 3))
            plt.imshow(spec_tensor[0].cpu().numpy(), origin='lower', aspect='auto', cmap='inferno')
            plt.title(f"Prediction: {pred_text[:30]}...")
            plt.colorbar(format='%+2.0f dB')
            plt.tight_layout()
            
            # Check if running in a headless environment
            if os.environ.get('DISPLAY', '') == '':
                save_name = 'result_spec.png'
                print(f"⚠️ No display environment detected. Spectrogram saved as '{save_name}'")
                plt.savefig(save_name)
            else:
                plt.show()
                
        return pred_text

    except Exception as e:
        print(f"❌ Inference failed: {e}")
        import traceback
        traceback.print_exc()
        return None

# ==========================================
# Main Execution (CLI)
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VanillaNet ASR Inference Tool")
    parser.add_argument("--audio", type=str, required=True, help="Path to audio file (.flac/.wav)")
    parser.add_argument("--checkpoint", type=str, default="vanillanet_asr_deploy.pth", help="Path to model checkpoint")
    parser.add_argument("--vocab", type=str, default="vocab.json", help="Path to vocabulary file")
    parser.add_argument("--deploy", action="store_true", help="Is this the deployed model (single-layer structure)?")
    parser.add_argument("--plot", action="store_true", help="Show spectrogram plot")
    
    args = parser.parse_args()
    
    # 1. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Device: {device}")
    
    # 2. Load Tokenizer
    if not os.path.exists(args.vocab):
        print(f"❌ Vocabulary file not found {args.vocab}")
        sys.exit(1)
    tokenizer = CTCTokenizer.load(args.vocab)
    
    # 3. Load Model
    model = load_inference_model(
        args.checkpoint, 
        vocab_size=len(tokenizer), 
        device=device, 
        deploy_mode=args.deploy
    )
    
    # 4. Run Prediction
    predict_single_file(args.audio, model, tokenizer, device, show_plot=args.plot)