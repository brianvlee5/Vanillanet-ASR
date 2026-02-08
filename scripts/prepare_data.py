import os
import sys
import pandas as pd

# ---------------------------------------------------------
# Add project root to system path to import configs from the parent directory
# ---------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

# Import data path from configuration file
from configs.config import DATA_ROOT

def create_librispeech_manifest(data_root, output_name="train.csv"):
    """
    Scan LibriSpeech directory and generate a CSV manifest file.
    """
    data = []
    
    print(f"🚀 Starting to scan directory: {data_root}")
    
    if not os.path.exists(data_root):
        print(f"❌ Error: Directory not found {data_root}")
        return None
    
    # os.walk recursively traverses all subdirectories
    for root, dirs, files in os.walk(data_root):
        for file in files:
            if file.endswith(".trans.txt"):
                # Found transcript file, full path is root/file
                trans_path = os.path.join(root, file)
                
                # Open this transcript file to read content
                with open(trans_path, "r", encoding="utf-8") as f:
                    for line in f:
                        # LibriSpeech format: "SPEAKER-CHAPTER-ID TRANSCRIPT TEXT..."
                        parts = line.strip().split(" ", 1)
                        
                        if len(parts) == 2:
                            file_id = parts[0]
                            transcript = parts[1]
                            
                            # Construct the corresponding .flac audio file path
                            flac_path = os.path.join(root, f"{file_id}.flac")
                            
                            # Append to list
                            data.append({
                                "path": flac_path,
                                "text": transcript
                            })
    
    print(f"🎉 Scan complete! Found {len(data)} entries.")
    
    # To keep the project organized, save the CSV in the data/ directory
    output_path = os.path.join(project_root, "data", output_name)
    
    # Convert to DataFrame and save as CSV
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"✅ Manifest saved to: {output_path}")
    
    return df

if __name__ == "__main__":
    # This block runs when the script is executed directly
    print("Executing data preparation script...")
    
    # 1. Create manifest (using DATA_ROOT from config.py)
    # Note: We set the filename to train_manifest.csv
    df = create_librispeech_manifest(DATA_ROOT, output_name="train_manifest.csv")

    if df is not None:
        # 2. Check the first 5 entries (Sanity Check)
        print("\n👀 Data Preview (First 5 rows):")
        pd.set_option('display.max_colwidth', 100) # Widen display to show full paths
        
        print(df.head())

        # 3. Simple statistics
        print(f"\n📊 Data Statistics:")
        print(f"Total entries: {len(df)}")