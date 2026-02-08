import os
import random
import torch
import torch.nn as nn 
import torchaudio
import torchaudio.transforms as T
import pandas as pd
import soundfile as sf
from torch.utils.data import Dataset

# ==========================================
# [Added] Robust Audio Backend Configuration
# ==========================================
try:
    # Prioritize 'soundfile' as it is the most stable backend
    torchaudio.set_audio_backend("soundfile")
    # print("🔊 Audio backend set to: soundfile")
except Exception:
    try:
        # If failed, fallback to 'sox_io'
        torchaudio.set_audio_backend("sox_io")
        print("⚠️ Failed to load soundfile backend, switching to sox_io")
    except Exception as e:
        print(f"❌ Warning: Unable to set audio backend. Error: {e}")


class LibriSpeechDataset(Dataset):
    def __init__(self, csv_file, tokenizer, sample_rate=16000, n_mels=80):
        # Ensure CSV file exists
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"CSV file not found: {csv_file}")
            
        self.data = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        
        # Default to False, switch to True in train.py for augmentation
        self.training = False 
        
        # Define SpecAugment (Time and Frequency Masking)
        self.time_masking = T.TimeMasking(time_mask_param=30)
        self.freq_masking = T.FrequencyMasking(freq_mask_param=15)
        
        # Define feature extractor (Mel Spectrogram)
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=400,
            win_length=400,
            hop_length=160,  # 10ms stride
            n_mels=n_mels
        )
        self.amplitude_to_db = T.AmplitudeToDB()

    def __len__(self):
        return len(self.data)

    def train(self):
        """Switch to training mode (Enable augmentation)"""
        self.training = True
        
    def eval(self):
        """Switch to evaluation mode (Disable augmentation)"""
        self.training = False

    def __getitem__(self, idx):
        # 1. Read file path and transcript
        row = self.data.iloc[idx]
        audio_path = row['path']
        text = str(row['text'])

        # 2. Load Audio
        # Waveform shape: [channel, time]
        try:
            # Attempt standard loading method
            waveform, sr = torchaudio.load(audio_path)
        except Exception:
            # If error occurs (e.g., TorchCodec error), fallback to soundfile directly
            # soundfile.read returns a numpy array: (time, channels)
            audio_np, sr = sf.read(audio_path)
            
            # Convert to Tensor
            waveform = torch.from_numpy(audio_np).float()
            
            # Adjust dimensions: soundfile is (time, channels), torchaudio expects (channels, time)
            if waveform.dim() == 1:
                # Mono: [time] -> [1, time]
                waveform = waveform.unsqueeze(0)
            else:
                # Multi-channel: [time, channels] -> [channels, time]
                waveform = waveform.t()
        
        # Resample if sample rate mismatches
        if sr != self.sample_rate:
            resampler = T.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        # --- Data Augmentation A: Noise Injection ---
        if self.training:
            noise_level = random.uniform(0.001, 0.05)
            noise = torch.randn_like(waveform) * noise_level
            waveform = waveform + noise
        
        # 3. Convert to Log-Mel Spectrogram
        # Shape: [1, n_mels, time]
        mel_spec = self.mel_transform(waveform)
        log_mel_spec = self.amplitude_to_db(mel_spec) 

        # --- Data Augmentation B: SpecAugment ---
        if self.training:
            log_mel_spec = self.time_masking(log_mel_spec)
            log_mel_spec = self.freq_masking(log_mel_spec)

        # 4. Keep original single channel, do not repeat
        # Shape remains [1, n_mels, time]
        input_tensor = log_mel_spec

        # 5. Tokenization (Text to IDs)
        label_ids = self.tokenizer.encode(text)

        return input_tensor, torch.tensor(label_ids, dtype=torch.long)

# ==========================================
# Collate Function (Batch Padding)
# ==========================================

def asr_collate_fn(batch):
    """
    Custom collate function for batching variable-length audio.
    batch: List of tuples (spec, label)
    """
    # 1. Unpack batch
    # item[0] is spectrogram, item[1] is label
    spectrograms = [item[0] for item in batch]
    labels = [item[1] for item in batch]

    # --- 2. Handle Spectrogram Padding (Time Dimension) ---
    # Spec shape: [1, n_mels, time] -> We only care about time (dim 2)
    # Find the maximum time length in this batch
    input_lengths = torch.tensor([s.size(2) for s in spectrograms], dtype=torch.long)
    max_len = input_lengths.max()
    
    # Create a large zero-filled tensor [Batch, 1, n_mels, Max_Time]
    batch_size = len(spectrograms)
    n_mels = spectrograms[0].size(1)
    
    # Default padding with 0 (Silence)
    padded_specs = torch.zeros(batch_size, 1, n_mels, max_len)
    
    # Paste each spectrogram onto the padded tensor (Left-aligned)
    for i, spec in enumerate(spectrograms):
        spec_len = spec.size(2)
        padded_specs[i, :, :, :spec_len] = spec

    # --- 3. Handle Label Padding ---
    # Label shape: [L]
    label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    
    # Use pad_sequence for automatic padding
    # padding_value=-1 indicates invalid labels (Ignored during loss calculation)
    padded_labels = nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-1)

    # Returns: 
    # 1. padded_specs:  [B, 1, 80, T_max] (Model Input)
    # 2. padded_labels: [B, L_max]        (Target Labels)
    # 3. input_lengths: [B]               (Original time lengths for loss calculation)
    # 4. label_lengths: [B]               (Original label lengths for loss calculation)
    return padded_specs, padded_labels, input_lengths, label_lengths