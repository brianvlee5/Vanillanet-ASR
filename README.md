# VanillaNet-ASR: High-Efficiency Speech Recognition 🚀

A lightweight Automatic Speech Recognition (ASR) project based on the **VanillaNet** architecture.

The core feature of this project is the implementation of the **Reparameterization** mechanism:
* **Training Phase**: Utilizes a deep non-linear structure (Deep Training Strategy) to achieve high-precision feature extraction capabilities.
* **Deployment Phase**: Merges network layers through mathematical transformation, compressing the model into a minimalist **single-layer convolution structure**, significantly boosting inference speed and reducing parameter count.

## 📂 Project Structure

    VanillaNet-ASR/
    ├── configs/
    │   └── config.py          # Data paths and global configurations
    ├── data/                  # Data manifests (CSV) and vocabulary (vocab.json)
    ├── models/
    │   ├── vanillanet.py      # Core VanillaNet model (includes Series Activation & Reparameterization)
    ├── utils/
    │   ├── dataset.py         # Data loading (Dataset) and batch collation (Collate_fn)
    │   ├── tokenizer.py       # CTC Tokenizer (Text to ID)
    │   ├── decoder.py         # Greedy Decoder (ID to Text)
    │   └── metric.py          # CER (Character Error Rate) calculation tool
    ├── scripts/
    │   ├── prepare_data.py    # [Data Prep] Scan audio files and generate CSV
    │   ├── convert_to_deploy.py # [Model Conversion] Convert trained model to deployment mode
    │   └── verify_deploy.py   # [Verification] Check parameter reduction and speed test
    ├── train.py               # Main training script
    ├── inference.py           # Inference demo script (CLI)
    ├── requirements.txt       # Dependencies
    └── README.md              # Project documentation

## 🛠️ Installation

Python 3.8+ and a CUDA environment are recommended.

Project Dependencies (requirements.txt):

    torch>=2.0.0
    torchaudio>=2.0.0
    numpy
    pandas
    tqdm
    matplotlib
    scikit-learn
    soundfile

Installation Commands:

    # 1. Clone the project
    git clone https://github.com/your_username/VanillaNet-ASR.git
    cd VanillaNet-ASR

    # 2. Install packages
    pip install -r requirements.txt

## 🚀 Quick Start

### 1. Data Preparation
Please download the LibriSpeech (train-clean-100) dataset first, and modify the `DATA_ROOT` path in `configs/config.py`. Then execute:

    # Scan directories and generate data/train_manifest.csv
    python scripts/prepare_data.py

### 2. Training
Run the main script to start training. The process will automatically split the validation set and save the best model (`vanillanet_asr_best_val.pth`).

    python train.py

### 3. Model Reparameterization
This is the highlight of the project. After training, we convert the "Deep Model" into a "Single-Layer Convolution Deployment Model".

    python scripts/convert_to_deploy.py

This generates a smaller file named `vanilla_asr_deploy.pth`.

### 4. Benchmark & Verification
Compare the parameter differences and inference speedup before and after conversion.

    python scripts/verify_deploy.py

### 5. Inference
Perform single-file speech recognition using the converted model.

    # Test the deployed model (Fast)
    python inference.py --audio "test_audio.flac" --deploy --plot

    # Test the original model (For debugging)
    python inference.py --audio "test_audio.flac" --checkpoint "vanillanet_finetuned_noise.pth"

## 🧠 Core Technology

### VanillaBlock Mechanism
Based on the VanillaNet paper, this project implements a dynamic Lambda update mechanism:
1.  **Series Activation**: Stacks multiple activation functions to learn non-linear features.
2.  **Lambda Decay**: As epochs increase, non-linear layers gradually degenerate into identity mappings, guiding the model to learn linear structures.

### Reparameterization (Merge Layers)
In `scripts/convert_to_deploy.py`, we leverage the linearity of convolutions to merge `Conv1 -> BN -> Act -> Conv2 -> BN` into a single `Conv` layer.

$$W_{fused} = W_{conv2} * W_{conv1}$$

This results in a model with absolutely no extra Branch or Activation operations during inference, achieving extreme speed.

## 📊 Example Results

| Model Status | Parameters | Latency |
| :--- | :--- | :--- |
| **Training Mode** | ~51.24 M | 1.5 ms |
| **Deploy Mode** | **~49.83 M** | **1.34 ms** |
| **Improvement** | **📉 -2.75 %** | **10.74% Speedup** | 

## 🖼️ Inference Example

Here is a visual demonstration of the model recognizing a speech sample. The image below shows the **Mel-Spectrogram** of the input audio, with the model's prediction displayed as the title.

**Command:**

    python inference.py --audio "test_audio.flac" --deploy --plot

**Visualization:**

![Inference Result](inference_demo.png)

* **Ground Truth**: Good morning please have a seat, thank you....
* **X-Axis**: Time frames
* **Y-Axis**: Frequency (Mel scale)
* **Prediction**: The text recognized by the model (Greedy Decoder).

## 📝 Reference
This project is based on the paper:
[VanillaNet: the Power of Minimalism in Deep Learning](https://arxiv.org/abs/2305.12972)