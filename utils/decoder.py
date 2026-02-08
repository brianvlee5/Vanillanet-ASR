import torch

def greedy_decoder(output, tokenizer):
    """
    Simple CTC Greedy Decoder
    
    Args:
        output: Model output [Batch, Time, Vocab] (Logits or LogProb)
        tokenizer: Our custom CTCTokenizer object
    
    Returns:
        decoded_sentences: List[str]
    """
    # 1. Get the index with the maximum probability
    # output shape: [Batch, Time, Vocab] -> [Batch, Time]
    arg_maxes = torch.argmax(output, dim=2) 
    
    decoded_sentences = []
    
    # Iterate over each batch
    for i in range(arg_maxes.shape[0]):
        args = arg_maxes[i] # Indices for a single sample [Time]
        decode_ids = []
        
        for j, index_tensor in enumerate(args):
            index = index_tensor.item()
            
            # CTC Rule 1: Merge Repeats
            # If the current index is the same as the previous one, skip it
            if j != 0 and index == args[j-1].item():
                continue
            
            # CTC Rule 2: Remove Blank
            # Assuming Blank Index is fixed at 0
            if index == 0:
                continue
            
            decode_ids.append(index)
            
        # 3. Convert back to text
        text = tokenizer.decode(decode_ids)
        decoded_sentences.append(text)
        
    return decoded_sentences