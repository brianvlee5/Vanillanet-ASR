import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# Import custom modules
from configs import config
from utils.tokenizer import CTCTokenizer
from utils.dataset import LibriSpeechDataset, asr_collate_fn
# Ensure these are imported correctly
from models.vanillanet import VanillaNetASR
from utils.decoder import greedy_decoder
from utils.metric import calculate_cer

# ==========================================
# 1. Train/Validation Split Utility
# ==========================================
def prepare_splits(full_csv_path, val_ratio=0.1, seed=42):
    """
    Split the full manifest into train and validation sets if they don't exist.
    """
    data_dir = os.path.dirname(full_csv_path)
    train_csv = os.path.join(data_dir, "train_split.csv")
    val_csv = os.path.join(data_dir, "val_split.csv")

    # If splits already exist, return paths directly
    if os.path.exists(train_csv) and os.path.exists(val_csv):
        print(f"✅ Detected existing split datasets:\n   - {train_csv}\n   - {val_csv}")
        return train_csv, val_csv

    print("✂️ Splitting dataset (Train/Val Split)...")
    df = pd.read_csv(full_csv_path)
    
    # Split data
    train_df, val_df = train_test_split(df, test_size=val_ratio, random_state=seed)
    
    # Save to CSV
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    
    print(f"✅ Split complete! Train: {len(train_df)} samples, Val: {len(val_df)} samples")
    return train_csv, val_csv

# ==========================================
# 2. DataLoader Constructor
# ==========================================
def get_loaders(tokenizer, batch_size=16, num_workers=4):
    """
    Create DataLoaders for Training and Validation.
    """
    # 1. Prepare data paths
    # Locate path via config for flexibility
    full_csv_path = os.path.join(os.path.dirname(config.DATA_ROOT), "train_manifest.csv")
    
    # Fallback check if full path doesn't exist (e.g., if prepare_data.py wasn't run)
    if not os.path.exists(full_csv_path):
        full_csv_path = "data/train_manifest.csv"

    # Execute split
    train_csv, val_csv = prepare_splits(full_csv_path)

    # 2. Create Datasets
    train_dataset = LibriSpeechDataset(
        csv_file=train_csv, 
        tokenizer=tokenizer,
        n_mels=80
    )
    # [Fix] Enable training mode (Activate Augmentation)
    train_dataset.train()

    val_dataset = LibriSpeechDataset(
        csv_file=val_csv, 
        tokenizer=tokenizer,
        n_mels=80
    )
    # Validation set doesn't need augmentation (defaults to eval mode)

    print(f"📦 Datasets ready | Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    # 3. Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,       # Shuffle for training
        num_workers=num_workers,
        collate_fn=asr_collate_fn,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,      # No shuffle for validation
        num_workers=num_workers,
        collate_fn=asr_collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader

# ==========================================
# 3. Single Epoch Training & Validation Functions
# ==========================================

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch_idx, total_epochs, update_lambda=True):
    """
    Train for one epoch.
    """
    # 🌟 Key Step: Update lambda (For VanillaNet curriculum learning)
    # Note: During finetuning, lambda might need to be fixed at 1.0 or handled differently.
    if update_lambda:
        model.update_lambda(epoch_idx, total_epochs)
        
        # Get current lambda value (for display)
        current_lambda = 0.0
        for m in model.modules():
            if hasattr(m, 'current_lambda'):
                current_lambda = m.current_lambda
                break
        print(f"📈 Epoch {epoch_idx} | Lambda: {current_lambda:.4f}") 
    
    model.train()
    running_loss = 0.0
    
    # Progress bar
    pbar = tqdm(dataloader, desc=f"Epoch {epoch_idx}")
    
    for batch_idx, (specs, labels, input_lens, label_lens) in enumerate(pbar):
        # Move data to device
        specs = specs.to(device)   # [Batch, 1, 80, Time]
        labels = labels.to(device) # [Batch, Label_Len]
        
        # Zero gradients
        optimizer.zero_grad()
        
        # --- A. Forward Pass ---
        # outputs shape: [Batch, Out_Time, Vocab] (Log Softmaxed)
        outputs = model(specs)
        
        # --- B. Handle Length Alignment ---
        # Ratio: Out_Time / In_Time
        out_time = outputs.size(1)
        in_time = specs.size(3)
        
        # Calculate effective lengths after compression
        # input_lens are original lengths, multiply by compression ratio
        out_lengths = (input_lens * (out_time / in_time)).long()
        
        # --- C. Calculate CTC Loss ---
        # PyTorch CTCLoss expects: (Time, Batch, Vocab)
        outputs_time_major = outputs.permute(1, 0, 2)
        
        loss = criterion(outputs_time_major, labels, out_lengths, label_lens)
        
        # --- D. Backward Pass ---
        loss.backward()
        
        # Gradient Clipping
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        
        optimizer.step()
        
        running_loss += loss.item()
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
    # --- Simple Preview after Epoch ---
    with torch.no_grad():
        # Predict the first sample of the last batch for monitoring
        pred_text = greedy_decoder(outputs, dataloader.dataset.tokenizer)
        print(f"📝 [Prediction Example] {pred_text[0]}")
                
    return running_loss / len(dataloader)

def validate(model, dataloader, criterion, device):
    """Validation function: Calculate Loss and CER."""
    model.eval()
    running_loss = 0.0
    total_cer = 0.0
    total_samples = 0
    tokenizer = dataloader.dataset.tokenizer
    
    with torch.no_grad():
        for specs, labels, input_lens, label_lens in dataloader:
            specs = specs.to(device)
            labels = labels.to(device)
            
            outputs = model(specs)
            
            # Align lengths
            out_time = outputs.size(1)
            in_time = specs.size(3)
            out_lengths = (input_lens * (out_time / in_time)).long()
            
            # Calculate Loss
            outputs_time_major = outputs.permute(1, 0, 2)
            loss = criterion(outputs_time_major, labels, out_lengths, label_lens)
            running_loss += loss.item()

            # ---------------------------
            # Calculate CER
            # ---------------------------
            # 1. Decode predictions (outputs are Batch-first)
            decoded_preds = greedy_decoder(outputs, tokenizer)
            
            # 2. Decode ground truth labels
            decoded_targets = []
            for i in range(len(labels)):
                true_len = label_lens[i].item()
                # Filter out padding (-1)
                true_label_ids = [
                    idx for idx in labels[i][:true_len].tolist() if idx != -1
                ]
                decoded_targets.append(tokenizer.decode(true_label_ids))
            
            # 3. Accumulate CER
            for pred, target in zip(decoded_preds, decoded_targets):
                cer = calculate_cer(target, pred)
                total_cer += cer
                total_samples += 1
            
    avg_loss = running_loss / len(dataloader)
    avg_cer = total_cer / total_samples if total_samples > 0 else 1.0

    return avg_loss, avg_cer

# ==========================================
# 4. Main Training Loop
# ==========================================
if __name__ == "__main__":
    # --- 1. Setup and Preparation ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Device used: {device}")
    
    # Build Tokenizer
    vocab_path = "vocab.json"
    if not os.path.exists(vocab_path):
        # Assume csv is under data/
        csv_path = os.path.join(os.path.dirname(config.DATA_ROOT), "train_manifest.csv") 
        if not os.path.exists(csv_path):
             csv_path = "data/train_manifest.csv"
             
        from utils.tokenizer import build_vocab_from_manifest
        chars = build_vocab_from_manifest(csv_path)
        tokenizer = CTCTokenizer(chars)
        tokenizer.save_vocab(vocab_path)
    else:
        print(f"📖 Loading existing vocabulary: {vocab_path}")
        tokenizer = CTCTokenizer.load(vocab_path)

    # Get DataLoaders
    train_loader, val_loader = get_loaders(
        tokenizer, 
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS
    )

    # --- 2. Initialize Model ---
    print("🏗️ Initializing VanillaNetASR...")
    # To resume training, load_state_dict here
    model = VanillaNetASR(vocab_size=len(tokenizer), deploy=False).to(device)
    
    # Define Loss
    criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
    
    # Define Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-4)
    
    # Define Learning Rate Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )

    # --- 3. Start Training ---
    NUM_EPOCHS = config.NUM_EPOCHS  # Total training epochs

    best_val_loss = float('inf')
    best_val_cer = float('inf')

    print("🚀 Starting training (with validation)...")

    for epoch in range(1, NUM_EPOCHS + 1):
        
        # 1. Training Stage
        # Pass NUM_EPOCHS for update_lambda calculation
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, 
            epoch_idx=epoch, total_epochs=NUM_EPOCHS
        )
        
        # 2. Validation Stage
        print(f"🔍 Validating Epoch {epoch}...")
        val_loss, val_cer = validate(model, val_loader, criterion, device)
        
        # 3. Adjust Learning Rate (Based on Val Loss)
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}, CER: {val_cer:.4f}")
        
        # 4. Save checkpoint only if Validation Loss improves (Prevent Overfitting)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Save best model
            torch.save(model.state_dict(), "vanillanet_asr_best_val.pth")
            print(f"💾 Model saved (New Best Val loss: {best_val_loss:.4f})")
        else:
            print("Model did not improve, skipping save.")

    # Training finished, saving final weights
    torch.save(model.state_dict(), "vanillanet_asr_final_val.pth")
    print("\n🎉 All training complete!")