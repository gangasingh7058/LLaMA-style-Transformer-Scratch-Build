import torch
from torch import nn
from model_args import ModelArgs
from model import Transformer
from dataset import Shakes_Pear_Dataset
import tiktoken
from torch.nn import functional as F


def inference():

    torch.set_grad_enabled(False)
    data=Shakes_Pear_Dataset(ModelArgs.max_seq_len)

    ModelArgs.vocab_size=data.get_vocab_size()
    ModelArgs.n_kv_heads=2

    model=Transformer(ModelArgs)
    checkpoint=torch.load('../checkpoints/model_epoch_10.pt', map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    print("Model Loaded Successfully")
    tokenizer=tiktoken.get_encoding('gpt2')
    prompt = "To be or not to be, that is"
    tokens=tokenizer.encode(prompt)


    # Print Model Params
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total Trainable Parameters: {total_params}")


    cur_seq=len(tokens)
    pad_id=tokenizer.eot_token
    eos_id=tokenizer.eot_token
    seq=torch.full((ModelArgs.max_seq_len,), pad_id, dtype=torch.long)
    seq[:cur_seq]=torch.tensor(tokens, dtype=torch.long)

    # 1. Prefill (feed prompt)
    prompt_len = cur_seq
    prompt_tensor = seq[:prompt_len].unsqueeze(0)
    output = model(prompt_tensor, 0, training_mode=False)
    
    # Get first token
    next_token = torch.argmax(F.softmax(output[0, -1, :], dim=-1), dim=-1)
    
    # 2. Generation Loop
    gen_len = prompt_len
    if gen_len < ModelArgs.max_seq_len:
        seq[gen_len] = next_token
        gen_len += 1

    while gen_len < ModelArgs.max_seq_len:
        if next_token == eos_id:
            break
            
        # Feed ONLY the last token
        input_token = next_token.view(1, 1)
        # start_pos is the index where this token was just placed (gen_len - 1)
        output = model(input_token, gen_len - 1, training_mode=False)
        
        next_token = torch.argmax(F.softmax(output[0, -1, :], dim=-1), dim=-1)
        
        if gen_len < ModelArgs.max_seq_len:
            seq[gen_len] = next_token
            gen_len += 1

    output_prompt = tokenizer.decode(seq[:gen_len].tolist())

    return output_prompt

if __name__=="__main__":
    result = inference()
    print(result)