import math
import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, nums_head: int, hidden_dim: int)  -> None:
        super().__init__()
        self.nums_head = nums_head
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // nums_head

        # head_dim * nums_head = hidden_dim

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)

        # gpt2 & llama
        self.attn_dropout = nn.Dropout(0.1)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        return

    def forward(self, X, attention_mask=None):
        # X shape = [bsz, seq, hidden_dim]
        # attn_mask shape = [bsz, seq]

        bsz, seq_len, _ = X.size()

        Q = self.q_proj(X)
        K = self.k_proj(X)
        V = self.v_proj(X)

        q_state = Q.view(bsz, seq_len, self.nums_head, self.head_dim).permute(0, 2, 1, 3)
        k_state = K.view(bsz, seq_len, self.nums_head, self.head_dim).transpose(1, 2)
        v_state = V.view(bsz, seq_len, self.nums_head, self.head_dim).transpose(1, 2)

        attn_weight = (
            q_state @ k_state.transpose(-1, -2) / math.sqrt(self.head_dim) # head dim
        )

        print(type(attention_mask))

        # attn_weight shape [bsz, num_heads, seq_len, seq_len]
        # attention_mask shape [bsz, num_heads, seq_len, seq_len]
        if attention_mask is not None:
            attn_weight = attn_weight.masked_fill(
                attention_mask == 0, float("-1e20")
            )

        attn_weight = torch.softmax(attn_weight, dim=3)
        print(attn_weight)

        attn_weight = self.attn_dropout(attn_weight)
        output_mid = attn_weight @ v_state

        output_mid = output_mid.transpose(1, 2).contiguous()

        output = output_mid.view(bsz, seq_len, -1)
        output = self.o_proj(output)
        return output


def test():
    attention_mask = (
        torch.tensor(
            [
                [0, 1],
                [0, 0],
                [1, 0]
            ]
        )
        .unsqueeze(1)
        .unsqueeze(2)
        .expand(3, 8, 2, 2)
    )

    x = torch.rand(3, 2, 128)
    net = MultiHeadAttention(8, 128)
    print(net(x, attention_mask).shape)
    return

test()