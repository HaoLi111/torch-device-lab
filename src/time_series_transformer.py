import torch
import torch.nn as nn


class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim=4, d_model=128, output_dim=1):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.scale = 1.0 / (d_model ** 0.5)
        self.softmax = nn.Softmax(dim=-1)

        self.fc = nn.Linear(d_model, d_model)
        self.relu = nn.ReLU()
        self.output_projection = nn.Linear(d_model, output_dim)

    def forward(self, x):
        h = self.input_projection(x)

        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)

        attn_scores = torch.bmm(q, k.transpose(1, 2)) * self.scale
        attn_weights = self.softmax(attn_scores)
        attn_output = torch.bmm(attn_weights, v)

        out = self.fc(attn_output[:, -1, :])
        out = self.relu(out)
        return self.output_projection(out)
