import numpy as np
from math import factorial
import math

import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        hidden_dims = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(in_dim, out_dim)
            for in_dim, out_dim in zip(
                [input_dim] + hidden_dims, hidden_dims + [output_dim])
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = torch.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def control_points_to_lane_points(lanes):
    # lanes = lanes.reshape(-1, lanes.shape[-1] // 3, 3)
    lanes = lanes.reshape(-1, 4, 3)

    def comb(n, k):
        return factorial(n) // (factorial(k) * factorial(n - k))

    n_points = 11
    n_control = lanes.shape[1]
    A = np.zeros((n_points, n_control))
    t = np.arange(n_points) / (n_points - 1)
    for i in range(n_points):
        for j in range(n_control):
            A[i, j] = comb(n_control - 1, j) * np.power(1 - t[i], n_control - 1 - j) * np.power(t[i], j)
    bezier_A = torch.tensor(A, dtype=torch.float32).to(lanes.device)

    lanes = torch.einsum('ij,njk->nik', bezier_A, lanes)
    lanes = lanes.reshape(lanes.shape[0], -1)

    return lanes


def bezier_curve_sample(control_points, num_samples=100):
    # assert control_points.shape[-1] == 3, 'xyz is needed'
    assert control_points.shape[-2] == 4, 'only support cubic bezier curve with 4 control points'

    t = torch.linspace(0, 1, num_samples).to(control_points)
    t = t.view(*[1 for _ in range(control_points.ndim - 2)], -1, 1)
    one_minus_t = 1 - t

    points = (one_minus_t ** 3) * control_points[..., 0:1, :] + \
                3 * t * (one_minus_t ** 2) * control_points[..., 1:2, :] + \
                3 * (t ** 2) * one_minus_t * control_points[..., 2:3, :] + \
                (t ** 3) * control_points[..., 3:4, :]
    return points


def bezier_length_pytorch(P0, P1, P2, P3, num_points=100):
    # P0, P1, P2, P3: Control points of the Bezier curve with shape(n,1,3)

    # Create t values for numerical integration
    t_values = torch.linspace(0, 1, steps=num_points, device=P0.device)
    dt = t_values[1] - t_values[0]

    t_values = t_values[None, :, None]

    # Precompute differences
    A = 3 * (P1 - P0)
    B = 3 * (P2 - P1)
    C = 3 * (P3 - P2)

    # Compute weights
    w0 = (1 - t_values) ** 2
    w1 = 2 * (1 - t_values) * t_values
    w2 = t_values ** 2

    # Compute derivative at each t
    derivative = w0 * A + w1 * B + w2 * C

    # Compute magnitude of derivative at each t
    derivative_norm = torch.norm(derivative, dim=-1)

    # Approximate integral using the trapezoidal rule
    length = torch.trapz(derivative_norm, dx=dt, dim=-1)

    return length


class PositionEmbeddingSine(nn.Module):
    def __init__(
        self,
        input_channel,
        out_channel=256,
        embed_dims=128,
        depth=1,
        temperature=10000,
        normalize=False,
        pc_range=None,
        pt_dim=2,
        **kwargs,
    ):
        super().__init__()
        self.temp = temperature
        self.embed_dims = embed_dims
        emb_layer = [
            nn.Linear(input_channel * embed_dims, out_channel),
        ]
        for _ in range(depth):
            emb_layer.extend([
                nn.ReLU(),
                nn.Linear(out_channel, out_channel),
            ])
        self.q_embedding = nn.Sequential(*emb_layer)
        
        self.normalize = normalize
        self.pc_range = pc_range
        self.pt_dim = pt_dim
            

    def forward(self, feat):
        if self.normalize:
            real_w = self.pc_range[3] - self.pc_range[0]
            real_h = self.pc_range[4] - self.pc_range[1]
            
            feat = feat.unflatten(-1, (-1, self.pt_dim))
            # shape: B x N x 2 x xy
            # norm feat's xy to [0, 1]
            feat[..., 0] = (feat[..., 0] - self.pc_range[0]) / real_w
            feat[..., 1] = (feat[..., 1] - self.pc_range[1]) / real_h
            if self.pt_dim > 2:
                real_z = self.pc_range[5] - self.pc_range[2]
                feat[..., 2] = (feat[..., 2] - self.pc_range[2]) / real_z

            feat = feat.flatten(-2)

        scale = 2 * math.pi
        feat = feat * scale
        temperature = self.temp

        dim_t = torch.arange(
            self.embed_dims, dtype=feat.dtype, device=feat.device)
        dim_t = temperature ** (2 * (dim_t // 2) / self.embed_dims)
        pos = feat[..., None] / dim_t
        posemb = torch.cat([
            pos[..., 0::2].sin(), pos[..., 1::2].cos()], dim=-1)
        
        return self.q_embedding(posemb.flatten(2))


class MLPPosEmbedding(nn.Module):
    def __init__(self, inc, mid_c=256, outc=128, num_layers=2, **kwargs):
        super().__init__()
        self.pos_head = MLP(inc, mid_c, outc, num_layers=num_layers)
            # 4, 2 * hidden_dim, hidden_dim, num_layers=num_layers)

    def forward(self, x):
        return self.pos_head(x)



def build_pos_embed(**args):
    cls = args.pop('type')

    return eval(cls)(**args)
