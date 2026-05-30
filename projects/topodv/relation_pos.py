import math
import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Union
from torch import Tensor

from .detr_opts.bricks.misc import Conv2dNormActivation

from einops import rearrange


def build_relation_embedding(relemb_cfg):
    relemb_cls = relemb_cfg.pop('type')
    assert relemb_cls is not None
    relemb_ins = eval(relemb_cls)

    return relemb_ins(**relemb_cfg)


@functools.lru_cache  # use lru_cache to avoid redundant calculation for dim_t
def get_dim_t(num_pos_feats: int, temperature: int, device: torch.device):
    dim_t = torch.arange(
        num_pos_feats // 2, dtype=torch.float32, device=device)
    dim_t = temperature**(dim_t * 2 / num_pos_feats)
    return dim_t  # (0, 2, 4, ..., ⌊n/2⌋*2)


def get_sine_pos_embed(
    pos_tensor: Tensor,
    num_pos_feats: int = 128,
    temperature: int = 10000,
    scale: float = 2 * math.pi,
    exchange_xy: bool = True,
) -> Tensor:
    """Generate sine position embedding for a position tensor

    :param pos_tensor: shape as (..., 2*n).
    :param num_pos_feats: projected shape for each float in the tensor, defaults to 128
    :param temperature: the temperature used for scaling the position embedding, defaults to 10000
    :param exchange_xy: exchange pos x and pos. For example,
        input tensor is [x, y], the results will be [pos(y), pos(x)], defaults to True
    :return: position embedding with shape (None, n * num_pos_feats)
    """
    dim_t = get_dim_t(num_pos_feats, temperature, pos_tensor.device)

    pos_res = pos_tensor.unsqueeze(-1) * scale / dim_t
    pos_res = torch.stack((pos_res.sin(), pos_res.cos()), dim=-1).flatten(-2)
    if exchange_xy:
        pos_res = exchange_xy_fn(pos_res)
    pos_res = pos_res.flatten(-2)
    return pos_res


def cal_delta_xy(endpoint):
    # Calculate vectors for each pair type
    start_to_start_vector = endpoint[:, None, :, 0, :2] - endpoint[..., None, 0, :2]
    end_to_end_vector = endpoint[:, None, :, 1, :2] - endpoint[..., None, 1, :2]
    start_to_end_vector = endpoint[:, None, :, 0, :2] - endpoint[..., None, 1, :2]
    end_to_start_vector = endpoint[:, None, :, 1, :2] - endpoint[..., None, 0, :2]

    all_vectors = torch.stack([
        start_to_start_vector, end_to_end_vector, start_to_end_vector, end_to_start_vector], dim=-2)
    # Shape: (batch_size, num_lanes, num_lanes, 4, 2)

    return all_vectors


def endpoint_rel_encoding(
    endpoint, eps=1e-6, norm_xy=True, with_parallel_case=False,
    with_vector=False):
    # construct position relation
    # xy1, wh1 = src_boxes.split([2, 2], -1)
    # xy2, wh2 = tgt_boxes.split([2, 2], -1)
    # delta_xy = torch.abs(xy1.unsqueeze(-2) - xy2.unsqueeze(-3))
    # delta_xy = torch.log(delta_xy / (wh1.unsqueeze(-2) + eps) + 1.0)

    # delta_xs = torch.minimum(
    #     torch.abs(endpoint[:, :, 0, 0] - endpoint[:, :, 1, 0]),
    #     torch.abs(endpoint[:, :, 1, 0] - endpoint[:, :, 0, 0]))
    # delta_ys = torch.minimum(
    #     torch.abs(endpoint[:, :, 0, 1] - endpoint[:, :, 1, 1]),
    #     torch.abs(endpoint[:, :, 1, 1] - endpoint[:, :, 0, 1]))
    
    s2e_dist = torch.norm(endpoint[:, None, :, 0, :2] - endpoint[..., None, 1, :2], p=2, dim=-1)
    e2s_dist = torch.norm(endpoint[:, None, :, 1, :2] - endpoint[..., None, 0, :2], p=2, dim=-1)
    
    if with_parallel_case:
        s2s_dist = torch.norm(endpoint[:, None, :, 0, :2] - endpoint[..., None, 0, :2], p=2, dim=-1)
        e2e_dist = torch.norm(endpoint[:, None, :, 1, :2] - endpoint[..., None, 1, :2], p=2, dim=-1)
        all_distances = torch.stack(
            [s2s_dist, e2e_dist, s2e_dist, e2s_dist], dim=-1)
        
    else:
        all_distances = torch.stack(
            [s2e_dist, e2e_dist], dim=-1)

    if with_vector:
        all_vectors = cal_delta_xy(endpoint)
        min_distances, min_indices = torch.min(all_distances, dim=-1)  # Get min distance values and their indices
        min_vectors = all_vectors.gather(-2, min_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 1, 2))  # Shape: (batch_size, num_lanes, num_lanes, 1, 2)
        min_vectors = min_vectors.squeeze(-2)
    else:
        min_distances = torch.min(all_distances, dim=-1).values
        # (batch_size, num_lanes, num_lanes)
        min_vectors = None

    if norm_xy:
        min_distances = torch.log(min_distances + 1.0).unsqueeze(-1)
        min_vectors = torch.log(min_vectors + 1.0) if min_vectors is not None else None
    else:
        min_distances = min_distances[..., None]

    # delta_wh = torch.log((wh1.unsqueeze(-2) + eps) / (wh2.unsqueeze(-3) + eps))

    # calculate the tangent 
    # tangent = todo
    
    # pos_embed = torch.cat([delta_xy, delta_wh], -1)  # [batch_size, num_boxes1, num_boxes2, 4]
    if with_vector:
        pos_embed = torch.cat([min_distances, min_vectors], dim=-1)
    else:
        pos_embed = min_distances

    return pos_embed


class PositionRelationEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        temperature=10000.,
        scale=100.,
        activation_layer=nn.ReLU,
        inplace=True,
        num_lanes_one2one=300,
        input_feat=1,
        add_angle_relation=False,
        add_deltaxy_relation=False,
        norm_xy=True,
        with_parallel_case=False,
    ):
        super().__init__()
        self.add_angle_relation = add_angle_relation
        self.add_deltaxy_relation = add_deltaxy_relation
        self.norm_xy = norm_xy
        self.with_parallel_case = with_parallel_case

        inc = input_feat + (1 if add_angle_relation else 0)
        inc = inc + (2 if add_deltaxy_relation else 0)

        self.pos_proj = Conv2dNormActivation(
            embed_dim * inc,
            num_heads,
            kernel_size=1,
            inplace=inplace,
            norm_layer=None,
            activation_layer=activation_layer,
        )
        self.pos_func = functools.partial(
            get_sine_pos_embed,
            num_pos_feats=embed_dim,
            temperature=temperature,
            scale=scale,
            exchange_xy=False,
        )
        self.num_lanes_one2one = num_lanes_one2one

    def forward(self, reference_points):


        torch._assert(reference_points.shape[-2] == 4, f"reference_points much have 4 control points")

        endpoints = reference_points[:, :self.num_lanes_one2one, [0, -1], :].detach() # b,n, 4, 3

        with torch.no_grad():
            pos_embed = endpoint_rel_encoding(
                endpoints,
                norm_xy=self.norm_xy,
                with_vector=self.add_deltaxy_relation,
                with_parallel_case=self.with_parallel_case)
            # if self.add_deltaxy_relation:
            #     delta_xy = compute_deltaxy_encoding(endpoints)
            #     pos_embed = torch.cat([pos_embed, delta_xy], dim=-1)
            if self.add_angle_relation:
                angle_embed = compute_pairwise_cossim(endpoints)
                pos_embed = torch.cat([pos_embed, angle_embed], dim=-1)

            pos_embed = self.pos_func(pos_embed).permute(0, 3, 1, 2)

        pos_embed = rearrange(self.pos_proj(pos_embed), 'b n q k -> (b n) q k')

        return pos_embed.clone()


        # src_boxes: [batch_size, num_boxes1, 4]
        # tgt_boxes: [batch_size, num_boxes2, 4]




def compute_deltaxy_encoding(endpoint, temperature=10000., eps=1e-6):
    # Calculate bidirectional vectors between endpoints
    vector_d_ij = endpoint[:, None, :, 0, :2] - endpoint[..., None, 1, :2]  # vector from end of i to start of j
    vector_d_ji = endpoint[:, None, :, 1, :2] - endpoint[..., None, 0, :2]  # inverse vector from start of j to end of i

    dist_d_ij = torch.norm(vector_d_ij, p=2, dim=-1)
    dist_d_ji = torch.norm(vector_d_ji, p=2, dim=-1)

    min_dist_mask = dist_d_ij < dist_d_ji

    min_vector = torch.where(min_dist_mask[..., None], vector_d_ij, vector_d_ji)

    # # Embed the x and y components separately using sine-cosine encoding
    # pos_x = torch.stack([torch.sin(min_vector[..., 0] / temperature), torch.cos(min_vector[..., 0] / temperature)], dim=-1)
    # pos_y = torch.stack([torch.sin(min_vector[..., 1] / temperature), torch.cos(min_vector[..., 1] / temperature)], dim=-1)

    # # Concatenate x and y positional encodings
    # pos_embed = torch.cat([pos_x, pos_y], dim=-1)

    # Normalize min_vector by its own L2 norm
    # min_vector_norm = torch.norm(min_vector, p=2, dim=-1, keepdim=True)
    # min_vector_normalized = min_vector / (min_vector_norm + eps)
    min_vector = torch.log(min_vector + 1.0)

    return pos_embed


# def compute_lane_dir_angle(endpoint, eps=1e-6):
#     u1 = endpoint[:, :, 1, :2] - endpoint[:, :, 0, :2]
#     u2 = endpoint[:, None, :, 1, :2] - endpoint[..., None, 0, :2]

#     u1_norm = u1 / (torch.norm(u1, p=2, dim=-1, keepdim=True) + eps)
#     u2_norm = u2 / (torch.norm(u2, p=2, dim=-1, keepdim=True) + eps)

#     cos_theta = (u1_norm[:, :, None, :] * u2_norm).sum(dim=-1)  # Dot product for each pair of lanes

#     # Optionally, convert to the angle in radians
#     angle = torch.acos(cos_theta.clamp(-1 + eps, 1 - eps))

#     return cos_theta, angle  # Returning both cosine and angle (in radians)


def compute_pairwise_cossim(endpoint, eps=1e-6):
    # endpoint has shape (B, N, 2, 2), where:

    # Step 1: Compute orientation vectors for each lane
    directions = endpoint[:, :, -1, :2] - endpoint[:, :, 0, :2]
    # Shape: (B, N, 2)

    # Step 2: Normalize each direction vector to get unit vectors
    unit_directions = F.normalize(directions, p=2, dim=-1)  # Shape: (B, N, 2)

    unit_directions_a = unit_directions.unsqueeze(2)  # Shape: (B, N, 1, 2)
    unit_directions_b = unit_directions.unsqueeze(1)  # Shape: (B, 1, N, 2)

    cosine_relation = (unit_directions_a * unit_directions_b).sum(dim=-1, keepdim=True)  # Shape: (B, N, N, 1)

    return cosine_relation



class PositionVecRelationEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        temperature=10000.,
        scale=100.,
        activation_layer=nn.ReLU,
        inplace=True,
        num_lanes_one2one=300,
        input_feat=4,  # Updated input feature dimension to reflect x and y encoding
    ):
        super().__init__()
        self.pos_proj = Conv2dNormActivation(
            embed_dim * input_feat,
            num_heads,
            kernel_size=1,
            inplace=inplace,
            norm_layer=None,
            activation_layer=activation_layer,
        )
        self.num_lanes_one2one = num_lanes_one2one

    def forward(self, reference_points):
        torch._assert(reference_points.shape[-2] == 4, "reference_points must have 4 control points")

        endpoints = reference_points[:, :self.num_lanes_one2one, [0, -1], :].detach()  # b, n, 4, 3

        with torch.no_grad():
            pos_embed = compute_lane_orientation_angle(endpoints)
            pos_embed = rearrange(pos_embed, 'b n m -> b m n')
        pos_embed = rearrange(self.pos_proj(pos_embed), 'b n q k -> (b n) q k')

        return pos_embed.clone()
