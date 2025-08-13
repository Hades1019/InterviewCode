import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, hidden_dim: int, epsilon: float = 1e-6):
        super().__init__()
        self.eps = epsilon
        self.gamma = nn.Parameter(torch.ones(hidden_dim))
        self.beta = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, x):
        # x: [bsz, seq_len, hidden_dim]
        mean = x.mean(dim=-1, keepdim=True)  # [bsz, seq_len, 1]
        std = x.std(dim=-1, keepdim=True)    # [bsz, seq_len, 1]

        out = (x - mean) / (std + self.eps)
        out = out * self.gamma + self.beta

        return out


def test():
    # 示例测试
    x = torch.randn(2, 3, 128)  # bsz=2, seq_len=3, hidden_dim=4
    print(x)
    ln = LayerNorm(128)
    out = ln(x)
    print(out.mean(dim=-1))  # 每个 token 的特征均值接近 0
    print(out.std(dim=-1))  # 每个 token 的特征标准差接近 1

test()