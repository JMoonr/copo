import math
from functools import partial

import torch
import torch.nn as nn

from einops.layers.torch import Rearrange


def pos2posemb3d(pos, num_pos_feats=128, use_z=True, temperature=10000):
    scale = 2 * math.pi
    pos = pos * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pos.device)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode='floor') / num_pos_feats)
    pos_x = pos[..., 0, None] / dim_t
    pos_y = pos[..., 1, None] / dim_t
    if use_z:
        pos_z = pos[..., 2, None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
    if use_z:
        pos_z = torch.stack((pos_z[..., 0::2].sin(), pos_z[..., 1::2].cos()), dim=-1).flatten(-2)
        posemb = torch.cat((pos_y, pos_x, pos_z), dim=-1)
    else:
        posemb = torch.cat((pos_y, pos_x), dim=-1)
    return posemb


def calculate_angel(start_points, end_points, dim=-1):
    lane_vectors = end_points - start_points

    delta_x = lane_vectors[..., 0]
    delta_y = lane_vectors[..., 1]

    # Calculate the angle using atan2 (in radians)
    angles = torch.atan2(delta_y, delta_x)

    cos_theta = torch.cos(angles)
    sin_theta = torch.sin(angles)

    cos_sin = torch.stack([cos_theta, sin_theta], dim=2)
    return cos_sin




class MySEPtsPosEmbeddingSine(nn.Module):
    def __init__(self, each_pos_feats=128, embed_dims=256, coord_dims=3, with_angel=False, xyz_pos_fuse='add'):
        super().__init__()
        self.each_pos_feats = each_pos_feats
        self.embed_dims = embed_dims
        self.coord_dims = coord_dims
        self.with_angel = with_angel
        self.xyz_pos_fuse = xyz_pos_fuse

        pt_rate = 1 if xyz_pos_fuse=='add' else 2

        if self.with_angel:
            self.angel_embedding = nn.Linear(2, self.embed_dims)
            self.pos_embedding = nn.Linear(self.each_pos_feats*coord_dims*pt_rate, self.embed_dims)
            # self.ang_pos_embedding = nn.Sequential(
            #     nn.Linear(self.embed_dims, self.embed_dims),
            #     nn.ReLU(),
            #     nn.Linear(self.embed_dims, self.embed_dims),
            # )
        else:
            self.pos_embedding = nn.Sequential(
            # Rearrange('b n p d -> b d n p'),
            nn.Linear(self.each_pos_feats*coord_dims*pt_rate, self.embed_dims),
            nn.ReLU(),
            nn.Linear(self.embed_dims, self.embed_dims),
            # Rearrange('b d n p -> b n p d')
        )


    def forward(self, refpt):
        # B x N x 1 x P x (xyz)
        refpt = refpt.detach()
        
        pt2emb = partial(
            pos2posemb3d,
            num_pos_feats=self.each_pos_feats,
            use_z=self.coord_dims>2)
        
        # B x N x (xyz)
        sta_point = refpt[..., 0, :self.coord_dims].squeeze(-2)
        end_point = refpt[..., -1, :self.coord_dims].squeeze(-2)

        if self.with_angel:
            angel = calculate_angel(sta_point, end_point)
            angel = self.angel_embedding(angel)
        
        if self.xyz_pos_fuse == 'cat':
            refpt_pos = torch.cat([pt2emb(sta_point), pt2emb(end_point)], dim=-1)
        elif self.xyz_pos_fuse == 'add':
            refpt_pos = pt2emb(sta_point) + pt2emb(end_point)
        else:
            raise ValueError
        
        refpt_pos = self.pos_embedding(refpt_pos)

        if self.with_angel:
            refpt_pos = refpt_pos + angel
        
        # B x N x C
        return refpt_pos

