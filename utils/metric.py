import torch

def calculate_cer(reference, hypothesis):
    """
    Calculate Character Error Rate (CER) - Using Levenshtein Distance Algorithm
    
    Args:
        reference (str): Ground Truth
        hypothesis (str): Model Prediction
        
    Returns:
        float: CER Score (0.0 ~ 1.0+)
    """
    r = list(reference)
    h = list(hypothesis)
    
    # Create Distance Matrix (DP Table)
    d = torch.zeros((len(r) + 1) * (len(h) + 1), dtype=torch.int32)
    d = d.view((len(r) + 1, (len(h) + 1)))
    
    # Initialize boundary values
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    
    # Dynamic Programming to calculate Minimum Edit Distance
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            if r[i - 1] == h[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                sub = d[i - 1][j - 1] + 1
                ins = d[i][j - 1] + 1
                rem = d[i - 1][j] + 1
                d[i][j] = min(sub, ins, rem)
    
    # CER = Edit Distance / Reference String Length
    distance = float(d[len(r)][len(h)])
    length = len(r)
    
    if length == 0:
        return 0.0 if len(h) == 0 else 1.0
        
    return distance / length

def compute_batch_cer(outputs, targets, tokenizer):
    """
    (Optional) Helper function to calculate average CER for an entire Batch
    """
    from utils.decoder import greedy_decoder
    
    # 1. Decode first
    decoded_preds = greedy_decoder(outputs, tokenizer)
    
    # 2. Decode Targets (Since DataLoader outputs IDs)
    # targets shape: [Batch, Max_Len]
    decoded_targets = []
    for i in range(targets.shape[0]):
        # Filter out padding (-1)
        valid_ids = [idx.item() for idx in targets[i] if idx.item() != -1]
        decoded_targets.append(tokenizer.decode(valid_ids))
        
    # 3. Accumulate CER
    total_cer = 0
    for pred, ref in zip(decoded_preds, decoded_targets):
        total_cer += calculate_cer(ref, pred)
        
    return total_cer / len(outputs)