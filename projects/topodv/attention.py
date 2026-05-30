from cmath import pi
from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
import mmcv
import cv2 as cv
import copy
import warnings
from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import xavier_init, constant_init
from mmcv.cnn.bricks.registry import (ATTENTION, TRANSFORMER_LAYER,
                                      TRANSFORMER_LAYER_SEQUENCE)
from mmcv.cnn.bricks.transformer import BaseTransformerLayer, TransformerLayerSequence, MultiheadAttention
import math
from mmcv.runner.base_module import BaseModule, ModuleList, Sequential
from mmcv.utils import (ConfigDict, build_from_cfg, deprecated_api_warning,
                        to_2tuple)

from mmcv.utils import ext_loader
from einops import einsum, rearrange, repeat



from projects.topomlp.models.utils.multi_scale_deformable_attn_function import MultiScaleDeformableAttnFunction_fp32, \
    MultiScaleDeformableAttnFunction_fp16



@ATTENTION.register_module()
class LaneAttention(BaseModule):

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 num_levels=1,
                 num_sampled_points=10,
                 num_offset_points=4,
                 im2col_step=64,
                 dropout=0.1,
                 batch_first=False,
                 norm_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.norm_cfg = norm_cfg
        self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first
        self.fp16_enabled = False

        # you'd better set dim_per_head to a power of 2
        # which is more efficient in the CUDA implementation
        def _is_power_of_2(n):
            if (not isinstance(n, int)) or (n < 0):
                raise ValueError(
                    'invalid input for _is_power_of_2: {} (type: {})'.format(
                        n, type(n)))
            return (n & (n - 1) == 0) and n != 0

        if not _is_power_of_2(dim_per_head):
            warnings.warn(
                "You'd better set embed_dims in "
                'MultiScaleDeformAttention to make '
                'the dimension of each attention head a power of 2 '
                'which is more efficient in our CUDA implementation.')

        num_points = num_sampled_points * num_offset_points
        self.num_sampled_points = num_sampled_points
        self.num_offset_points = num_offset_points

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.sampling_offsets = nn.Linear(
            embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims,
                                           num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)

        self.init_weights()

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        constant_init(self.sampling_offsets, 0.)
        thetas = torch.arange(
            self.num_heads, dtype=torch.float32
        ) * (2.0 * math.pi / self.num_heads)

        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init /
                     grid_init.abs().max(-1, keepdim=True)[0]).view(
                         self.num_heads, 1, 1,
                         2).repeat(1, self.num_levels, self.num_points, 1)
        grid_init = grid_init.view(
            self.num_heads, 1, self.num_sampled_points,
            self.num_offset_points, 2)
        # for i in range(self.num_points // self.num_offset_points):
        #     grid_init[:, :, :, i, :] *= i + 1
        for i in range(self.num_offset_points):
            grid_init[:, :, :, i, :] *= i + 1

        grid_init = grid_init.view(self.num_heads, self.num_levels, self.num_points, 2)

        self.sampling_offsets.bias.data = grid_init.view(-1)
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        xavier_init(self.output_proj, distribution='uniform', bias=0.)
        self._is_init = True

    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_padding_mask=None,
                reference_points=None,
                spatial_shapes=None,
                level_start_index=None,
                flag='decoder',
                **kwargs):

        reference_points3d, reference_points = reference_points, reference_points[..., :2]

        if value is None:
            value = query

        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos

        if not self.batch_first:
            # change to (bs, num_query ,embed_dims)
            query = query.permute(1, 0, 2)
            value = value.permute(1, 0, 2)

        bs, num_query, _ = query.shape
        bs, num_value, _ = value.shape
        assert (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum() == num_value

        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(bs, num_value, self.num_heads, -1)

        sampling_offsets = self.sampling_offsets(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points, 2)
        attention_weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_levels * self.num_points)
        attention_weights = attention_weights.softmax(-1)

        attention_weights = attention_weights.view(bs, num_query,
                                                   self.num_heads,
                                                   self.num_levels,
                                                   self.num_points)


        if reference_points.shape[-1] == 2:
            reference_points = rearrange(
                reference_points,
                'b nquery nlevel npoint xy -> b nquery 1 nlevel npoint 1 xy',
            )
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
            sampling_offsets = sampling_offsets \
                / offset_normalizer[None, None, None, :, None, :]
            sampling_locations = reference_points + rearrange(
                sampling_offsets,
                'b nquery nhead nlevel (nrefpt noffset) xy -> b nquery nhead nlevel nrefpt noffset xy',
                nrefpt=reference_points.shape[-3]
            )
            assert sampling_locations.shape[4] == self.num_sampled_points
            assert sampling_locations.shape[5] == self.num_offset_points
            sampling_locations = sampling_locations.flatten(4, 5)
        else:
            raise ValueError(
                f'Last dim of reference_points must be'
                f' 2, but get {reference_points.shape[-1]} instead.')
        if torch.cuda.is_available() and value.is_cuda:

            # using fp16 deformable attention is unstable because it performs many sum operations
            if value.dtype == torch.float16:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            else:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            output = MultiScaleDeformableAttnFunction.apply(
                value, spatial_shapes, level_start_index, sampling_locations,
                attention_weights, self.im2col_step)
        else:
            output = multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, sampling_locations, attention_weights)

        output = self.output_proj(output)

        if not self.batch_first:
            # (num_query, bs ,embed_dims)
            output = output.permute(1, 0, 2)

        return self.dropout(output) + identity


@ATTENTION.register_module()
class LaneAttentionV3(LaneAttention):
    """
    Original deform attention, which means num_sampled_points has to be one.

    """
    def __init__(self, *args, num_sampled_points=1, **kwargs):
        assert num_sampled_points == 1
        super().__init__(*args, num_sampled_points=num_sampled_points, **kwargs)


@ATTENTION.register_module()
class LaneAttentionV2(BaseModule):
    """
    Each sampled points conduct deform attn independently
    """

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 num_levels=1,
                 num_sampled_points=10,
                 num_offset_points=4,
                 im2col_step=64,
                 dropout=0.1,
                 batch_first=False,
                 norm_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.norm_cfg = norm_cfg
        self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first
        self.fp16_enabled = False

        # you'd better set dim_per_head to a power of 2
        # which is more efficient in the CUDA implementation
        def _is_power_of_2(n):
            if (not isinstance(n, int)) or (n < 0):
                raise ValueError(
                    'invalid input for _is_power_of_2: {} (type: {})'.format(
                        n, type(n)))
            return (n & (n - 1) == 0) and n != 0

        if not _is_power_of_2(dim_per_head):
            warnings.warn(
                "You'd better set embed_dims in "
                'MultiScaleDeformAttention to make '
                'the dimension of each attention head a power of 2 '
                'which is more efficient in our CUDA implementation.')

        num_points = num_sampled_points * num_offset_points
        self.num_sampled_points = num_sampled_points
        self.num_offset_points = num_offset_points

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.sampling_offsets = nn.Linear(
            embed_dims, num_heads * num_levels * num_offset_points * 2)
        self.attention_weights = nn.Linear(embed_dims,
                                           num_heads * num_offset_points * num_levels)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.init_weights()

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        constant_init(self.sampling_offsets, 0.)
        thetas = torch.arange(
            self.num_heads,
            dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init /
                     grid_init.abs().max(-1, keepdim=True)[0]).view(
                         self.num_heads, 1, 1,
                         2).repeat(1, self.num_levels, self.num_offset_points, 1)
        for i in range(self.num_offset_points):
            grid_init[:, :, i, :] *= i + 1

        self.sampling_offsets.bias.data = grid_init.view(-1)
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        xavier_init(self.output_proj, distribution='uniform', bias=0.)
        self._is_init = True

    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_padding_mask=None,
                reference_points=None,
                spatial_shapes=None,
                level_start_index=None,
                flag='decoder',
                **kwargs):

        if value is None:
            value = query

        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos

        if not self.batch_first:
            # change to (bs, num_query ,embed_dims)
            query = query.permute(1, 0, 2)
            value = value.permute(1, 0, 2)

        bs, num_query, _ = query.shape
        bs, num_value, _ = value.shape
        assert (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum() == num_value

        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(bs, num_value, self.num_heads, -1)

        assert spatial_shapes.shape[0] == 1
        sampled_query = F.grid_sample(
            rearrange(
                value.unflatten(1, (spatial_shapes[0][0].item(), spatial_shapes[0][1].item())),
                'b h w nhead c -> b (nhead c) h w'),
            rearrange(
                reference_points,
                'b n nl k c -> b n (nl k) c') * 2 - 1,
            mode='bilinear', padding_mode='zeros',
            align_corners=True
        )
        sampled_query = rearrange(sampled_query, 'b c n nrefpt -> b (n nrefpt) c')
        num_query = sampled_query.shape[1]

        num_points = self.num_offset_points
        sampling_offsets = self.sampling_offsets(sampled_query).view(
            bs, num_query, self.num_heads, self.num_levels, num_points, 2)
        attention_weights = self.attention_weights(sampled_query).view(
            bs, num_query, self.num_heads, self.num_levels * num_points)
        attention_weights = attention_weights.softmax(-1)

        attention_weights = attention_weights.view(bs, num_query,
                                                   self.num_heads,
                                                   self.num_levels,
                                                   num_points)

        if reference_points.shape[-1] == 2:
            reference_points = rearrange(
                reference_points,
                'b nquery nlevel npoint xy -> b nquery 1 nlevel npoint 1 xy',
            )
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
            sampling_offsets = sampling_offsets \
                / offset_normalizer[None, None, None, :, None, :]

            sampling_locations = reference_points + rearrange(
                sampling_offsets,
                'b (nquery nrefpt) nhead nlevel noffset xy -> b nquery nhead nlevel nrefpt noffset xy',
                nrefpt=reference_points.shape[-3]
            )
            assert sampling_locations.shape[4] == self.num_sampled_points
            assert sampling_locations.shape[5] == self.num_offset_points
            sampling_locations = sampling_locations.flatten(4, 5)
        else:
            raise ValueError(
                f'Last dim of reference_points must be'
                f' 2, but get {reference_points.shape[-1]} instead.')
        if torch.cuda.is_available() and value.is_cuda:

            # using fp16 deformable attention is unstable because it performs many sum operations
            if value.dtype == torch.float16:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            else:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            output = MultiScaleDeformableAttnFunction.apply(
                value, spatial_shapes, level_start_index, sampling_locations,
                attention_weights, self.im2col_step)
        else:
            output = multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, sampling_locations, attention_weights)

        output = self.output_proj(output)

        if not self.batch_first:
            # (num_query, bs ,embed_dims)
            output = output.permute(1, 0, 2)

        return self.dropout(output) + identity


class SE1d(nn.Module):
    def __init__(self, in_chnls, ratio, ndim_index=0):
        super(SE1d, self).__init__()
        # self.squeeze = nn.AdaptiveAvgPool2d((1, 1))
        self.compress = nn.Linear(in_chnls, in_chnls // ratio)
        self.excitation = nn.Linear(in_chnls // ratio, in_chnls)
        self.ndim_index = ndim_index

    def forward(self, x):
        out = torch.mean(x, dim=self.ndim_index, keepdim=True)
        out = self.compress(out)
        out = F.relu(out)
        out = self.excitation(out)
        return x * torch.sigmoid(out)



@ATTENTION.register_module()
class MyCustomMSDeformableAttention(BaseModule):
    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 num_levels=4,
                 num_points=4,
                 im2col_step=64,
                 dropout=0.1,
                 batch_first=False,
                 norm_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.norm_cfg = norm_cfg
        self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first
        self.fp16_enabled = False

        # you'd better set dim_per_head to a power of 2
        # which is more efficient in the CUDA implementation
        def _is_power_of_2(n):
            if (not isinstance(n, int)) or (n < 0):
                raise ValueError(
                    'invalid input for _is_power_of_2: {} (type: {})'.format(
                        n, type(n)))
            return (n & (n - 1) == 0) and n != 0

        if not _is_power_of_2(dim_per_head):
            warnings.warn(
                "You'd better set embed_dims in "
                'MultiScaleDeformAttention to make '
                'the dimension of each attention head a power of 2 '
                'which is more efficient in our CUDA implementation.')

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.sampling_offsets = nn.Linear(
            embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims,
                                           num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.init_weights()

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        constant_init(self.sampling_offsets, 0.)
        thetas = torch.arange(
            self.num_heads,
            dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init /
                     grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1,
            2).repeat(1, self.num_levels, self.num_points, 1)
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1

        self.sampling_offsets.bias.data = grid_init.view(-1)
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        xavier_init(self.output_proj, distribution='uniform', bias=0.)
        self._is_init = True

    @deprecated_api_warning({'residual': 'identity'},
                            cls_name='MultiScaleDeformableAttention')
    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_padding_mask=None,
                reference_points=None,
                spatial_shapes=None,
                level_start_index=None,
                flag='decoder',
                **kwargs):

        if value is None:
            value = query

        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos
        if not self.batch_first:
            # change to (bs, num_query ,embed_dims)
            query = query.permute(1, 0, 2)
            value = value.permute(1, 0, 2)

        bs, num_query, _ = query.shape
        bs, num_value, _ = value.shape
        assert (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum() == num_value

        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(bs, num_value, self.num_heads, -1)

        sampling_offsets = self.sampling_offsets(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points, 2)
        attention_weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_levels * self.num_points)
        attention_weights = attention_weights.softmax(-1)

        attention_weights = attention_weights.view(bs, num_query,
                                                   self.num_heads,
                                                   self.num_levels,
                                                   self.num_points)
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
            sampling_locations = reference_points[:, :, None, :, None, :] \
                + sampling_offsets \
                / offset_normalizer[None, None, None, :, None, :]
        elif reference_points.shape[-1] == 4:
            sampling_locations = reference_points[:, :, None, :, None, :2] \
                + sampling_offsets / self.num_points \
                * reference_points[:, :, None, :, None, 2:] \
                * 0.5
        else:
            raise ValueError(
                f'Last dim of reference_points must be'
                f' 2 or 4, but get {reference_points.shape[-1]} instead.')
        if torch.cuda.is_available() and value.is_cuda:

            # using fp16 deformable attention is unstable because it performs many sum operations
            if value.dtype == torch.float16:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            else:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            output = MultiScaleDeformableAttnFunction.apply(
                value, spatial_shapes, level_start_index, sampling_locations,
                attention_weights, self.im2col_step)
        else:
            output = multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, sampling_locations, attention_weights)

        output = self.output_proj(output)

        if not self.batch_first:
            # (num_query, bs ,embed_dims)
            output = output.permute(1, 0, 2)

        return self.dropout(output) + identity



@ATTENTION.register_module()
class MSDACross2D3D(BaseModule):
    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 num_levels=4,
                 num_points=8,
                 im2col_step=64,
                 depth_norm_distance=100,
                 dropout=0.1,
                 position_range=None,
                 fusion_method='sum',
                 batch_first=False,
                 norm_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.norm_cfg = norm_cfg
        self.batch_first = batch_first
        self.fp16_enabled = False
        self.position_range = position_range
        self.fusion_method = fusion_method
        assert fusion_method in ['se', 'sum']
        if self.fusion_method == 'se':
            # assert not batch_first
            self.fusion_module = nn.Sequential(
                SE1d(in_chnls=embed_dims * 2, ratio=4,
                     ndim_index=1 if batch_first else 0),
                nn.Linear(embed_dims * 2, embed_dims)
            )

        # you'd better set dim_per_head to a power of 2
        # which is more efficient in the CUDA implementation
        def _is_power_of_2(n):
            if (not isinstance(n, int)) or (n < 0):
                raise ValueError(
                    'invalid input for _is_power_of_2: {} (type: {})'.format(
                        n, type(n)))
            return (n & (n - 1) == 0) and n != 0

        if not _is_power_of_2(dim_per_head):
            warnings.warn(
                "You'd better set embed_dims in "
                'MultiScaleDeformAttention to make '
                'the dimension of each attention head a power of 2 '
                'which is more efficient in our CUDA implementation.')

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.depth_norm_distance = depth_norm_distance

        # uv
        self.dropout = nn.Dropout(dropout)
        self.sampling_offsets = nn.Linear(
            embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims,
                                           num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)

        # bev
        self.dropout_bev = nn.Dropout(dropout)
        self.sampling_offsets_bev = nn.Linear(
            embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights_bev = nn.Linear(embed_dims,
                                           num_heads * num_levels * num_points)
        self.value_proj_bev = nn.Linear(embed_dims, embed_dims)
        self.output_proj_bev = nn.Linear(embed_dims, embed_dims)

        self.init_weights()

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        constant_init(self.sampling_offsets, 0.)
        thetas = torch.arange(
            self.num_heads,
            dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init /
                     grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1,
            2).repeat(1, self.num_levels, self.num_points, 1)
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1

        with torch.no_grad():
            self.sampling_offsets.bias.data = nn.Parameter(grid_init.view(-1))
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        xavier_init(self.output_proj, distribution='uniform', bias=0.)

        # bev
        constant_init(self.sampling_offsets_bev, 0.)
        with torch.no_grad():
            self.sampling_offsets_bev.bias.data = nn.Parameter(grid_init.view(-1))
        xavier_init(self.value_proj_bev, distribution='uniform', bias=0.)
        xavier_init(self.output_proj_bev, distribution='uniform', bias=0.)
        xavier_init(self.output_proj, distribution='uniform', bias=0.)
        
        self._is_init = True

    def ref_to_lidar(self, reference_points, pc_range, not_y=True):
        reference_points = reference_points.clone()
        reference_points[..., 0:1] = reference_points[..., 0:1] * \
            (pc_range[3] - pc_range[0]) + pc_range[0]
        if not not_y:
            reference_points[..., 1:2] = reference_points[..., 1:2] * \
                (pc_range[4] - pc_range[1]) + pc_range[1]
        reference_points[..., 2:3] = reference_points[..., 2:3] * \
            (pc_range[5] - pc_range[2]) + pc_range[2]
        return reference_points

    def point_sampling(self, reference_points, lidar2img, ori_shape):
        x, y, mask = ground2img(
            reference_points, H=2, W=2,
            lidar2img=lidar2img, ori_shape=ori_shape,
            mask=None, return_img_pts=True)
        return torch.stack([x, y], -1), mask

    def ref3d_to_bev(self, reference_points, position_range):
        x3d = reference_points[..., 0]
        y3d = reference_points[..., 1]
        return torch.stack([
            (x3d - position_range[0]) / (position_range[3] - position_range[0]),
            (y3d - position_range[1]) / (position_range[4] - position_range[1]),
        ], dim=-1)

    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_padding_mask=None,
                reference_points=None,
                reference_depth=None,
                spatial_shapes=None,
                level_start_index=None,
                pc_range=None,
                lidar2img=None,
                pad_shape=None,
                key_pos=None,
                point_feats=None,
                bev_feat_flatten=None,
                bev_shapes=None,
                bev_level_start_index=None,
                **kwargs):

        if value is None:
            value = key
        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos

        if key_pos is not None:
            assert False
            value = value + key_pos

        if not self.batch_first:
            # change to (bs, num_query ,embed_dims)
            query = query.permute(1, 0, 2).contiguous()
            value = value.permute(1, 0, 2).contiguous()

        bs, num_query, _ = query.shape
        bs, num_value, _ = value.shape
        assert (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum() == num_value

        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(bs, num_value, self.num_heads, -1)

        sampling_offsets = self.sampling_offsets(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points, 2)
        attention_weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_levels * self.num_points)
        attention_weights = attention_weights.softmax(-1)

        attention_weights = attention_weights.view(bs, num_query,
                                                   self.num_heads,
                                                   self.num_levels,
                                                   self.num_points)


        # FV deform attn
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
            sampling_locations = reference_points[:, :, None, :, None, :] \
                + sampling_offsets \
                / offset_normalizer[None, None, None, :, None, :]
        elif reference_points.shape[-1] == 4:
            sampling_locations = reference_points[:, :, None, :, None, :2] \
                + sampling_offsets / self.num_points \
                * reference_points[:, :, None, :, None, 2:] \
                * 0.5
        else:
            raise ValueError(
                f'Last dim of reference_points must be'
                f' 2 or 4, but get {reference_points.shape[-1]} instead.')
        if torch.cuda.is_available() and value.is_cuda:

            # using fp16 deformable attention is unstable because it performs many sum operations
            if value.dtype == torch.float16:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            else:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            output = MultiScaleDeformableAttnFunction.apply(
                value, spatial_shapes, level_start_index, sampling_locations,
                attention_weights, self.im2col_step)
        else:
            output = multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, sampling_locations, attention_weights)

        output = self.output_proj(output)
        output = self.dropout(output)

        # BEV deform attn
        u = reference_points[..., 0] * pad_shape[0][1]
        v = reference_points[..., 1] * pad_shape[0][0]
        d = reference_depth * self.depth_norm_distance # self.position_range[3] # assume x
        d = d.squeeze(-1)
        xyz_cam = torch.stack([u, v, d[:, :, None].repeat(1, 1, u.shape[2])], dim=-1)
        xyz_bev = einsum(
            F.pad(xyz_cam, (0, 1), value=1),
            torch.linalg.inv(lidar2img),
            'b n k c, b m c -> b n k m')
        reference_points_bev = self.ref3d_to_bev(xyz_cam, self.position_range)

        # bev-msda
        value_bev = bev_feat_flatten
        if not self.batch_first:
            value_bev = value_bev.permute(1, 0, 2).contiguous()
        value_bev = self.value_proj_bev(value_bev)
        value_bev = value_bev.view(bs, value_bev.shape[1], self.num_heads, -1)

        sampling_offsets_bev = self.sampling_offsets_bev(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points, 2)
        attention_weights_bev = self.attention_weights_bev(query).view(
            bs, num_query, self.num_heads, self.num_levels * self.num_points)
        attention_weights_bev = attention_weights_bev.softmax(-1)

        attention_weights_bev = attention_weights_bev.view(bs, num_query,
                                                   self.num_heads,
                                                   self.num_levels,
                                                   self.num_points)
        if reference_points_bev.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [bev_shapes[..., 1], bev_shapes[..., 0]], -1)
            sampling_locations_bev = reference_points_bev[:, :, None, :, None, :] \
                + sampling_offsets_bev \
                / offset_normalizer[None, None, None, :, None, :]
        elif reference_points_bev.shape[-1] == 4:
            sampling_locations_bev = reference_points_bev[:, :, None, :, None, :2] \
                + sampling_offsets_bev / self.num_points \
                * reference_points_bev[:, :, None, :, None, 2:] \
                * 0.5
        else:
            raise ValueError(
                f'Last dim of reference_points_bev must be'
                f' 2 or 4, but get {reference_points_bev.shape[-1]} instead.')
        if torch.cuda.is_available() and value_bev.is_cuda:

            # using fp16 deformable attention is unstable because it performs many sum operations
            if value.dtype == torch.float16:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            else:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            output_bev = MultiScaleDeformableAttnFunction.apply(
                value_bev, bev_shapes, bev_level_start_index, sampling_locations_bev,
                attention_weights_bev, self.im2col_step)
        else:
            output_bev = multi_scale_deformable_attn_pytorch(
                f, bev_shapes, sampling_locations_bev, attention_weights_bev)

        output_bev = self.output_proj_bev(output_bev)
        output_bev = self.dropout_bev(output_bev)

        if self.fusion_method == 'sum':
            output = output + output_bev
        elif self.fusion_method == 'se':
            output = self.fusion_module(
                torch.cat([output, output_bev], dim=-1)) + output
        else:
            raise NotImplementedError()

        if not self.batch_first:
            output = output.permute(1, 0, 2).contiguous()

        return output + identity



@ATTENTION.register_module()
class SeparateAttention(MultiheadAttention):
    # separate one (one2one, one2many) as into two

    def __init__(self, *args, num_one2one, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_one2one = num_one2one

    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_pos=None,
                attn_mask=None,
                key_padding_mask=None,
                **kwargs):

        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if key_pos is None:
            if query_pos is not None:
                # use query_pos if key_pos is not available
                if query_pos.shape == key.shape:
                    key_pos = query_pos
                else:
                    warnings.warn(f'position encoding of key is'
                                  f'missing in {self.__class__.__name__}.')
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos

        if self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        assert key_padding_mask is None
        query_o2o, query_o2m = torch.split(query, [self.num_one2one, query.shape[0] - self.num_one2one], dim=0)
        key_o2o, key_o2m = torch.split(key, [self.num_one2one, key.shape[0] - self.num_one2one], dim=0)
        value_o2o, value_o2m = torch.split(value, [self.num_one2one, value.shape[0] - self.num_one2one], dim=0)

        if attn_mask is not None:
            attn_mask = repeat(attn_mask, 'b n m -> (b nhead) n m', nhead=self.attn.num_heads)

        out_o2o = self.attn(
            query=query_o2o,
            key=key_o2o,
            value=value_o2o,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask)[0]
        if self.training:
            out_o2m = self.attn(
                query=query_o2m,
                key=key_o2m,
                value=value_o2m,
                attn_mask=None,
                key_padding_mask=None)[0]
        else:
            out_o2m = query_o2m

        out = torch.cat([out_o2o, out_o2m], dim=0)

        if self.batch_first:
            out = out.transpose(0, 1)

        return identity + self.dropout_layer(self.proj_drop(out))
