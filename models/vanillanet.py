import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. Series Activation (Core Activation Module)
# ==========================================

class SeriesActivation(nn.Module):
    def __init__(self, channels, k=3):
        """
        Core innovation of VanillaNet: Series of stacked activation functions.
        Args:
            channels: Number of input feature channels.
            k: Number of stacked activation functions (Paper recommends k=3).
        """
        super().__init__()
        self.k = k
        self.channels = channels
        
        # Learnable Parameters
        # weight: Controls the weight of different activation functions
        # bias: Controls the bias of activation functions to adjust operation range
        self.weights = nn.Parameter(torch.ones(k, channels, 1, 1))
        self.biases = nn.Parameter(torch.zeros(k, channels, 1, 1))
        
        # Base activation function (Paper uses ReLU, bounded=False)
        self.act = nn.ReLU()

    def forward(self, x):
        # x shape: [Batch, Channels, Height, Width]
        
        # Implementation of paper formula: Sum( w_i * Act(x + b_i) )
        output = 0
        for i in range(self.k):
            # 1. Adjust input distribution (Shift)
            transformed_input = x + self.biases[i]
            
            # 2. Pass through activation and scale (Scale & Activate)
            # Using Broadcasting mechanism: [B, C, H, W] + [C, 1, 1]
            output += self.weights[i] * self.act(transformed_input)
            
        return output

# ==========================================
# 2. Basic Block (Used for Stem or simple layers)
# ==========================================
class VanillaBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, kernel_size=5, act_num=3, dropout=0.25):
        super().__init__()
        
        # 1. Convolution Layer
        self.conv = nn.Conv2d(
            in_ch, out_ch, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=kernel_size//2, 
            bias=False # Bias is usually not needed when followed by BN
        )
        
        # 2. Batch Normalization
        self.bn = nn.BatchNorm2d(out_ch)
        
        # 3. Series Activation
        self.act = SeriesActivation(out_ch, k=act_num)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.dropout(x)
        return x

# ==========================================
# 3. Advanced Block (Supports Reparameterization and Deep Training)
# ==========================================
class AdvancedVanillaBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, kernel_size=5, act_num=3, dropout=0.25, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = kernel_size // 2
        self.current_lambda = 0.0 
        
        # External Non-linearity (Permanently preserved)
        self.final_act = SeriesActivation(out_ch, k=act_num)
        self.dropout = nn.Dropout(p=dropout)

        if deploy:
            # Deployment Mode: Merged single-layer convolution
            self.reparam_conv = nn.Conv2d(
                in_ch, out_ch, kernel_size, stride, padding=self.padding, bias=True
            )
        else:
            # --- Training Mode Structure ---
            
            # Main Convolution (Large Kernel)
            self.conv1 = nn.Conv2d(
                in_ch, out_ch, kernel_size, stride=stride, padding=self.padding, bias=False
            )
            self.bn1 = nn.BatchNorm2d(out_ch)
            
            # Auxiliary Convolution (1x1) - Used to increase depth
            self.conv2 = nn.Conv2d(
                out_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False
            )
            self.bn2 = nn.BatchNorm2d(out_ch)
            
            # Internal simple activation (Disappears as lambda increases)
            self.internal_act = SeriesActivation(out_ch, k=act_num)

    def forward(self, x):
        # --- A. Deployment Mode ---
        if self.deploy:
            y = self.reparam_conv(x)
            y = self.final_act(y)
            return self.dropout(y)

        # --- B. Training Mode ---
        
        # 1. First Convolution
        y = self.conv1(x)
        y = self.bn1(y)
        
        # 2. Internal Activation Path (Deep Training Strategy)
        # Simplified Logic: As lambda increases, the model gradually ignores non-linearity 
        # in the intermediate layers, converging towards linearity.
        # Ideally, there is a mixing mechanism, but for ASR stability, 
        # we maintain the structure: Conv1 -> BN -> Conv2 -> BN
        x_act = self.internal_act(y)

        if self.current_lambda > 0:
            y_inner = (1 - self.current_lambda) * x_act + self.current_lambda * y
        else:
            y_inner = x_act
        
        z = self.conv2(y_inner)
        z = self.bn2(z)
        
        # 3. External Non-linearity
        out = self.final_act(z) 
        
        return self.dropout(out)

    def set_lambda(self, lam):
        self.current_lambda = lam

    def _fuse_bn_tensor(self, conv, bn):
        """Fuse Conv and BN weights (Returns Tensor)"""
        w = conv.weight
        mean = bn.running_mean
        var_sqrt = torch.sqrt(bn.running_var + bn.eps)
        gamma = bn.weight
        beta = bn.bias
        
        if conv.bias is not None:
            b = conv.bias
        else:
            b = torch.zeros_like(mean)
            
        w_new = w * (gamma / var_sqrt).reshape(-1, 1, 1, 1)
        b_new = (b - mean) * (gamma / var_sqrt) + beta
        return w_new, b_new

    def switch_to_deploy(self):
        """Merge Conv1-BN1-Conv2-BN2 into a single Conv layer"""
        if self.deploy: return
        
        # 1. Fuse Conv1 + BN1
        k1, b1 = self._fuse_bn_tensor(self.conv1, self.bn1) # Shape: [out, in, k, k]
        
        # 2. Fuse Conv2 + BN2
        k2, b2 = self._fuse_bn_tensor(self.conv2, self.bn2) # Shape: [out, out, 1, 1]
        
        # 3. Merge two convolutions (Conv2 * Conv1)
        # This is a 1x1 convolution (k2) acting on the output of kxK convolution (k1).
        # Mathematically equivalent to a linear combination of k1's filters.
        
        # k2 shape: [O, I, 1, 1] -> Treated as matrix multiplication weights
        # k1 shape: [I, In, K, K]
        
        # Use F.conv2d to calculate the convolution of weights
        # Treat k1 as "input feature map" and k2 as "convolution kernel"
        # Input (k1): [C_mid, C_in, K, K] -> Transpose -> [C_in, C_mid, K, K]
        k1_T = k1.permute(1, 0, 2, 3)
        
        # Filter (k2): [C_out, C_mid, 1, 1]
        # Output: [C_in, C_out, K, K]
        final_weight_T = F.conv2d(k1_T, k2, padding=0) 
        
        # Transpose back: [C_out, C_in, K, K]
        final_weight = final_weight_T.permute(1, 0, 2, 3)
        
        # 4. Merge Biases
        # Conv2( Conv1(x) + b1 ) + b2 = Conv2(Conv1(x)) + Conv2(b1) + b2
        # Calculate Conv2(b1):
        b1_reshaped = b1.view(1, -1, 1, 1) # [1, C_mid, 1, 1]
        bias_part1 = F.conv2d(b1_reshaped, k2).view(-1) # [C_out]
        final_bias = bias_part1 + b2
        
        # 5. Create new layer
        self.reparam_conv = nn.Conv2d(
            self.in_ch, self.out_ch, self.kernel_size, self.stride, 
            padding=self.padding, bias=True
        )
        self.reparam_conv.weight.data = final_weight
        self.reparam_conv.bias.data = final_bias
        
        # 6. Delete old objects to save memory
        del self.conv1, self.bn1, self.conv2, self.bn2
        if hasattr(self, 'internal_act'):
            del self.internal_act
            
        self.deploy = True

# ==========================================
# 4. VanillaNet ASR Main Model
# ==========================================
class VanillaNetASR(nn.Module):
    def __init__(self, vocab_size, dims=[64, 128, 256, 512, 1024], kernels=[3, 5, 7, 9], deploy=False):
        super().__init__()
        self.deploy = deploy
        self.dims = dims
        
        # 1. Stem Block (Initial Feature Extraction)
        # Input: [Batch, 1, 80, Time]
        # Assuming input channel=1 (Mel Spectrogram)
        self.stem = nn.Sequential(
            nn.Conv2d(1, dims[0], kernel_size=4, stride=(2, 2), padding=1),
            nn.BatchNorm2d(dims[0]),
            nn.ReLU(),
        )

        # 2. Main Body (Stacking Advanced Blocks)
        self.stages = nn.ModuleList()
        current_dim = dims[0]
        
        # Define Stride for each Stage
        # (2, 2) means frequency and time are both halved
        # (2, 1) means frequency is halved, time is preserved (Time resolution is crucial for ASR)
        # Note: The number of strides must match len(dims) - 1
        stage_strides = [(2, 2), (2, 1), (2, 1), (1, 1)] 
        
        # Safety check
        if len(dims) != len(kernels) + 1:
            raise ValueError(f"Length mismatch: dims ({len(dims)}) vs kernels ({len(kernels)}) (Should differ by 1)")
        
        for i, stride in enumerate(stage_strides):
            if i + 1 < len(dims):
                next_dim = dims[i+1]
                k_size = kernels[i]
                
                # Use AdvancedVanillaBlock
                self.stages.append(
                    AdvancedVanillaBlock(
                        in_ch=current_dim, 
                        out_ch=next_dim, 
                        stride=stride, 
                        kernel_size=k_size, 
                        act_num=3,
                        deploy=deploy # Pass deployment status
                    )
                )
                current_dim = next_dim
            
        # 3. Head (Classification Head)
        # Average out the frequency dimension (Freq), keep Time dimension
        # Input: [Batch, Channel, Freq, Time] -> Output: [Batch, Channel, 1, Time]
        self.avg_pool = nn.AdaptiveAvgPool2d((1, None))
        
        self.head_dropout = nn.Dropout(p=0.4)
        
        # Final Classification: Channel -> Vocab Size
        self.fc = nn.Linear(dims[-1], vocab_size)
        
    def forward(self, x):
        # 1. Input: [Batch, 1, Mel, Time]
        
        # 2. Pass through Stem
        x = self.stem(x)

        # 3. Pass through all Stages
        for i, stage in enumerate(self.stages):
            x = stage(x)
        
        # 4. Global Average Pooling (Remove Frequency dimension)
        # [B, C, F, T] -> [B, C, 1, T]
        x = self.avg_pool(x)
        
        # 5. Adjust dimensions for Linear layer
        # [B, C, 1, T] -> squeeze -> [B, C, T] -> permute -> [B, T, C]
        x = x.squeeze(2).permute(0, 2, 1)
        
        x = self.head_dropout(x)
        
        # 6. Classification
        # [B, T, C] -> [B, T, Vocab]
        x = self.fc(x)
        
        # 7. Log Softmax (CTC Loss requires Log Probability)
        # dim=2 corresponds to Vocab dimension
        return F.log_softmax(x, dim=2)

    def update_lambda(self, current_epoch, max_epochs):
        """
        Called at the start of each epoch to update lambda values for all blocks.
        """
        if self.deploy: return
        
        # Strategy: Linearly increase lambda from 0 to 1 during the first 60% of training.
        # For the remaining 40%, lock lambda at 1 to force the model to learn linear structures.
        target_ratio = 0.6 
        
        progress = current_epoch / max_epochs
        
        if progress < target_ratio:
            # Linear increase
            new_lambda = progress / target_ratio
        else:
            # Lock
            new_lambda = 1.0
        
        # Recursively update all sub-modules
        for module in self.modules():
            if isinstance(module, AdvancedVanillaBlock):
                module.current_lambda = new_lambda

    def switch_to_deploy(self):
        """
        Convert the entire model to inference mode (Merge weights)
        """
        if self.deploy:
            print("⚠️ Model is already in deploy mode. Skipping conversion.")
            return

        print("🔄 Converting model to deploy mode (Reparameterization)...")
        for module in self.modules():
            if isinstance(module, AdvancedVanillaBlock):
                module.switch_to_deploy()
        
        self.deploy = True
        print("✅ Model conversion complete! Structure is now single-layer convolution.")