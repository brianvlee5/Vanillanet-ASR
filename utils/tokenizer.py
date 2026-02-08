import pandas as pd
import json
import os
from typing import List

# ==========================================
# 1. Vocabulary Construction Function
# ==========================================

def build_vocab_from_manifest(csv_path: str) -> List[str]:
    """
    Read Manifest CSV, analyze all occurring characters, and return a sorted list of unique characters.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Manifest file not found: {csv_path}")

    print(f"📖 Reading Manifest to build vocabulary: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    # Ensure 'text' column is string type
    df['text'] = df['text'].astype(str)

    # Collect all unique characters
    all_text = "".join(df['text'].tolist())
    unique_chars = sorted(list(set(all_text)))

    print(f"🔤 Original Character Set ({len(unique_chars)} chars):")
    # Print partial preview only
    print(f"{unique_chars[:10]} ... {unique_chars[-5:]}")
    
    return unique_chars

# ==========================================
# 2. Tokenizer Class Definition
# ==========================================

class CTCTokenizer:
    def __init__(self, vocab_list):
        # Index 0 is reserved for CTC Blank
        self.vocab = ["<blank>"] + vocab_list
        
        # Build char -> id mapping
        self.char2id = {char: idx for idx, char in enumerate(self.vocab)}
        
        # Build id -> char mapping
        self.id2char = {idx: char for idx, char in enumerate(self.vocab)}
        
    def encode(self, text):
        """Convert text to integer list (For Training)"""
        # Ignore unknown characters
        return [self.char2id[c] for c in text if c in self.char2id]
    
    def decode(self, ids):
        """Convert integer list back to text (For Inference)"""
        # Basic conversion only, does not include CTC deduplication logic
        # (Deduplication is handled by greedy_decoder or beam_search)
        return "".join([self.id2char[i] for i in ids if i in self.id2char])
    
    def __len__(self):
        return len(self.vocab)

    def save_vocab(self, path="vocab.json"):
        """Save vocabulary to file for later inference"""
        with open(path, "w") as f:
            json.dump(self.vocab, f)
            print(f"✅ Vocabulary saved to: {path}")

    @classmethod
    def load(cls, path="vocab.json"):
        """[New] Load Tokenizer from file (For Inference)"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Vocabulary file not found: {path}")
            
        with open(path, "r") as f:
            vocab_list = json.load(f)
            
        # Note: Saved vocab includes <blank>, but __init__ adds it automatically.
        # Remove leading <blank> to avoid duplication.
        if vocab_list and vocab_list[0] == "<blank>":
            vocab_list = vocab_list[1:]
            
        return cls(vocab_list)

# ==========================================
# 3. Test Block
# ==========================================
if __name__ == "__main__":
    # Testing workflow
    test_csv = "data/train_manifest.csv"
    if os.path.exists(test_csv):
        # 1. Build Vocabulary
        chars = build_vocab_from_manifest(test_csv)
        
        # 2. Initialize Tokenizer
        tokenizer = CTCTokenizer(chars)
        print(f"\n📊 Final Vocabulary Size (including <blank>): {len(tokenizer)}")
        print(f"Vocabulary Preview: {tokenizer.vocab[:10]}...")
        
        # 3. Test Encode/Decode
        sample_text = "HELLO"
        encoded = tokenizer.encode(sample_text)
        decoded = tokenizer.decode(encoded)
        print(f"\nConversion Test: {sample_text} -> {encoded} -> {decoded}")
        
        # 4. Test Save
        tokenizer.save_vocab("vocab.json")