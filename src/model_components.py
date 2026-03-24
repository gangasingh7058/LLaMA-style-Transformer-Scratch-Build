import torch
from torch import nn 
from torch.nn import functional as F 
from model_args import ModelArgs
import math

def precompute_theta_pos_embeddings(head_dim: int,seq_len: int,device: str,theta: float=10000.0):
    # dim should be even
    assert head_dim % 2 == 0,"Dimesntion Should be Even"

    # Formula theta_i = 10000^(-2(i-1)/dim) for i = [1,2,3...dim/2]
    theta_numerator=torch.arange(start=0,end=head_dim,step=2).float()

    theta = 1.0/(theta**(theta_numerator/head_dim)).to(device)

    # Generate Positions m
    # (Seq_Len)
    m=torch.arange(start=0,end=seq_len,device=device)

    # For every position m calculate values of m*theta
    # (Seq_Len)*(head_dim/2) -> (Seq_Len,head_dim/2)
    freqs=torch.outer(m,theta).float()

    # Convert to form 1*cos(m*theta) + 1*i*sin(m*theta)
    freq_complex=torch.polar(abs=torch.ones_like(freqs),angle=freqs)

    return freq_complex


def apply_rotary_embeddings(x: torch.Tensor,freq_complex: torch.Tensor, device: str):
    # x : (B , Seq_Len , H , H_dim)
    b , sq, h , h_dim=x.shape
    x=x.reshape(b,sq,h,-1,2)
    x_complex=torch.view_as_complex(x)

    # (Seq_Len,Head_Dim/2) -> (1,Seq_Len,1,Head_Dim/2)
    freq_complex=freq_complex.unsqueeze(0).unsqueeze(2)

    x_rotated = x_complex * freq_complex

    x_out=torch.view_as_real(x_rotated)

    x_out=x_out.reshape(b,sq,h,h_dim)

    return x_out.type_as(x).to(device)



class RMSNorm(nn.Module):

    def __init__(self , dim: int,eps: float = 1e-6):
        super().__init__()

        self.eps = eps

        # Gama Parameter
        self.weight = nn.Parameter(torch.ones(dim))

    
    def forward(self , x: torch.Tensor) -> torch.Tensor:

        # x: (B , Seq_Len , Dim)

        rms=torch.sqrt(x.pow(2).mean(dim =-1,keepdim=True))

        normalized_values = x / rms

        return self.weight * normalized_values
    
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch_size, seq_len, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        # (B, Seq_Len, N_KV_Heads, 1, Head_Dim)
        x[:, :, :, None, :]
        # (B, Seq_Len, N_KV_Heads, N_Rep, Head_Dim)
        .expand(batch_size, seq_len, n_kv_heads, n_rep, head_dim)
        # (B, Seq_Len, N_KV_Heads * N_Rep, Head_Dim)
        .reshape(batch_size, seq_len, n_kv_heads * n_rep, head_dim)
    )

class SelfAttention(nn.Module):

    def __init__(self , args: ModelArgs):
        super().__init__()

        self.n_kv_heads = args.n_kv_heads if args.n_kv_heads is not None else args.n_heads

        self.n_heads_q = args.n_heads

        self.n_rep=self.n_heads_q // self.n_kv_heads

        self.head_dim = args.dim // args.n_heads

        self.wq=nn.Linear(args.dim,args.n_heads*self.head_dim,bias=False)
        self.wk=nn.Linear(args.dim,self.n_kv_heads*self.head_dim,bias=False)
        self.wv=nn.Linear(args.dim,self.n_kv_heads*self.head_dim,bias=False)

        self.wo=nn.Linear(args.n_heads * self.head_dim,args.dim,bias=False)

        self.cache_k=torch.zeros((args.max_batch_size,args.max_seq_len,self.n_kv_heads,self.head_dim))
        self.cache_v=torch.zeros((args.max_batch_size,args.max_seq_len,self.n_kv_heads,self.head_dim))

    def forward(self, x: torch.Tensor , start_pos: int, freqs_complex: torch.Tensor, training_mode: bool = False):
        # x: (Batch_Size, Seq_Len, Dim)
        batch_size , seq_len , dim = x.shape

        # (B, Seq_Len, Dim) -> (B, Seq_Len, H_q * head_dim)
        xq=self.wq(x)
        # (B, Seq_Len, Dim) -> (B, Seq_Len, H_KV * head_dim)
        xk=self.wk(x)
        # (B, Seq_Len, Dim) -> (B, Seq_Len, H_KV * head_dim)
        xv=self.wv(x)

        # (B, Seq_Len, H_q * head_dim) -> (B, Seq_Len, H_q, head_dim)
        xq=xq.view(batch_size , seq_len , self.n_heads_q , self.head_dim)
        # (B, Seq_Len, H_KV * head_dim) -> (B, Seq_Len, H_KV, head_dim)
        xk=xk.view(batch_size,seq_len,self.n_kv_heads,self.head_dim)
        # (B, Seq_Len, H_KV * head_dim) -> (B, Seq_Len, H_KV, head_dim)
        xv=xv.view(batch_size,seq_len,self.n_kv_heads,self.head_dim)

        # Apply Rotary Embeddings
        xq=apply_rotary_embeddings(xq,freqs_complex,device=x.device)
        xk=apply_rotary_embeddings(xk,freqs_complex,device=x.device)

        if training_mode:
            # ===== TRAINING PATH: full-sequence attention with causal mask =====
            # No KV cache needed during training

            # (B, Seq_Len, H_KV, Head_Dim) --> (B, Seq_Len, H_Q, Head_Dim)
            keys = repeat_kv(xk, self.n_rep)
            values = repeat_kv(xv, self.n_rep)

            # Transpose to (B, H, Seq_Len, Head_Dim)
            xq = xq.transpose(1, 2)
            keys = keys.transpose(1, 2)
            values = values.transpose(1, 2)

            # (B, H_Q, Seq_Len, Head_Dim) @ (B, H_Q, Head_Dim, Seq_Len) -> (B, H_Q, Seq_Len, Seq_Len)
            scores = torch.matmul(xq, keys.transpose(2, 3)) / math.sqrt(self.head_dim)

            # Apply causal mask: prevent attending to future tokens
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

            scores = F.softmax(scores.float(), dim=-1).type_as(xq)

            # (B, H_Q, Seq_Len, Seq_Len) @ (B, H_Q, Seq_Len, Head_Dim) -> (B, H_Q, Seq_Len, Head_Dim)
            output = torch.matmul(scores, values)
            # (B, H_Q, Seq_Len, Head_Dim) -> (B, Seq_Len, H_Q, Head_Dim) -> (B, Seq_Len, Dim)
            output = (output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1))
            return self.wo(output)

        else:
            # ===== INFERENCE PATH: KV cache (original behavior) =====
            # Replace the entry in the cache
            self.cache_k[:batch_size, start_pos : start_pos + seq_len] = xk
            self.cache_v[:batch_size, start_pos : start_pos + seq_len] = xv

            # (B, Seq_Len_KV, H_KV, Head_Dim)
            keys = self.cache_k[:batch_size, : start_pos + seq_len]
            # (B, Seq_Len_KV, H_KV, Head_Dim)
            values = self.cache_v[:batch_size, : start_pos + seq_len]

            # (B, Seq_Len_KV, H_KV, Head_Dim) --> (B, Seq_Len_KV, H_Q, Head_Dim)
            keys = repeat_kv(keys, self.n_rep)
            # (B, Seq_Len_KV, H_KV, Head_Dim) --> (B, Seq_Len_KV, H_Q, Head_Dim)
            values = repeat_kv(values, self.n_rep)

            # (B, 1, H_Q, Head_Dim) -> (B, H_Q, 1, Head_Dim)
            xq = xq.transpose(1, 2)
            # (B, Seq_Len_KV, H_Q, Head_Dim) -> (B, H_Q, Seq_Len_KV, Head_Dim)
            keys = keys.transpose(1, 2)
            # (B, Seq_Len_KV, H_Q, Head_Dim) -> (B, H_Q, Seq_Len_KV, Head_Dim)
            values = values.transpose(1, 2)

            # (B, H_Q, 1, Head_Dim) @ (B, H_Q, Head_Dim, Seq_Len_KV) -> (B, H_Q, 1, Seq_Len_KV)
            scores = torch.matmul(xq, keys.transpose(2, 3)) / math.sqrt(self.head_dim)
            # (B, H_Q, 1, Seq_Len_KV) -> (B, H_Q, 1, Seq_Len_KV)
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)

            # (B, H_Q, 1, Seq_Len) @ (B, H_Q, Seq_Len_KV, Head_Dim) -> (B, H_Q, 1, Head_Dim)
            output = torch.matmul(scores, values)
            # (B, H_Q, 1, Head_Dim) -> (B, 1, H_Q, Head_Dim) -> (B, 1, Dim)
            output = (output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1))
            return self.wo(output) # (B, 1, Dim) -> (B, 1, Dim)
    
class FeedForward(nn.Module):
    def __init__(
        self,
        args: ModelArgs
    ):
        super().__init__()

        hidden_dim = 4 * args.dim
        hidden_dim = int(2 * hidden_dim / 3)
        if args.ffn_dim_multiplier is not None:
            hidden_dim = int(args.ffn_dim_multiplier * hidden_dim)
        # Round the hidden_dim to the nearest multiple of the multiple_of parameter
        hidden_dim = args.multiple_of * ((hidden_dim + args.multiple_of - 1) // args.multiple_of)

        self.w1 = nn.Linear(args.dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, args.dim, bias=False)
        self.w3 = nn.Linear(args.dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor):
        # (B, Seq_Len, Dim) --> (B, Seq_Len, Hidden_Dim)
        swish = F.silu(self.w1(x))
        # (B, Seq_Len, Dim) --> (B, Seq_Len, Hidden_Dim)
        x_V = self.w3(x)
        # (B, Seq_Len, Hidden_Dim) * (B, Seq_Len, Hidden_Dim) --> (B, Seq_Len, Hidden_Dim)
        x = swish * x_V
        # (B, Seq_Len, Hidden_Dim) --> (B, Seq_Len, Dim)
        x = self.w2(x)
        return x
