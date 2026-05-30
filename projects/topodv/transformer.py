import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

from mmcv.cnn import xavier_init
from mmcv.cnn.bricks.transformer import build_transformer_layer_sequence
from mmcv.runner import auto_fp16, force_fp32
from mmcv.runner.base_module import BaseModule
from mmdet.models.utils.builder import TRANSFORMER

from mmcv.cnn.bricks.registry import TRANSFORMER_LAYER_SEQUENCE, TRANSFORMER_LAYER
from mmcv.cnn.bricks.transformer import TransformerLayerSequence, BaseTransformerLayer
from mmdet.models.utils.transformer import inverse_sigmoid, DeformableDetrTransformer
from einops import rearrange, repeat, einsum

import warnings
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mmcv
from mmcv.cnn import xavier_init, constant_init
from mmcv.cnn.bricks.registry import ATTENTION
from mmcv.runner.base_module import BaseModule
from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
from .bevformer.modules.multi_scale_deformable_attn_function import MultiScaleDeformableAttnFunction_fp32
from .misc import bezier_curve_sample, PositionEmbeddingSine
from .attention import SeparateAttention
from .my_posemb import MySEPtsPosEmbeddingSine
from .relation_pos import build_relation_embedding



@TRANSFORMER.register_module()
class LaneDeformTransformer(BaseModule):

    def __init__(self,
                 decoder=None,
                 embed_dims=256,
                 num_control_points=4,
                #  num_sampled_points=10,
                 pts_dim=3,
                 **kwargs):
        super().__init__(**kwargs)
        self.decoder = build_transformer_layer_sequence(decoder)
        self.embed_dims = embed_dims
        self.num_control_points = num_control_points
        # self.num_sampled_points = num_sampled_points
        self.pts_dim = pts_dim
        self.fp16_enabled = False
        self.init_layers()

    def init_layers(self):
        self.reference_points = nn.Linear(
            self.embed_dims, self.pts_dim * self.num_control_points)

    def init_weights(self):
        super().init_weights()
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # for m in self.modules():
        #     if isinstance(m, LaneAttention):
        #         m.init_weights()
        xavier_init(self.reference_points, distribution='uniform', bias=0.)

    @auto_fp16(apply_to=('mlvl_feats', 'bev_queries', 'object_query_embed', 'prev_bev', 'bev_pos'))
    def forward(self,
                # mlvl_feats,
                bev_embed,
                query,
                query_pos,
                bev_h,
                bev_w,
                reg_branches=None,
                cls_branches=None,
                self_attn_mask=None,
                **kwargs):
        bs = bev_embed.size(1)
        reference_points = self.reference_points(query_pos)

        # ident init: repeat reference points to num points
        # reference_points = reference_points.repeat(1, 1, self.points_num)
        reference_points = reference_points.unflatten(
            -1, (self.num_control_points, self.pts_dim))
        reference_points = reference_points.sigmoid()
        init_reference_out = reference_points

        inter_states, inter_references, inter_lclc_pred = self.decoder(
            query=query,
            key=None,
            value=bev_embed,
            query_pos=query_pos,
            reference_points=reference_points,
            reg_branches=reg_branches,
            cls_branches=cls_branches,
            self_attn_mask=self_attn_mask,
            **kwargs)

        inter_references_out = inter_references
        return inter_states, init_reference_out, inter_references_out, inter_lclc_pred


@TRANSFORMER_LAYER_SEQUENCE.register_module()
class LaneDecoder(TransformerLayerSequence):

    def __init__(self, 
                 *args, 
                 return_intermediate=False, 
                 pc_range=None, 
                 embed_dims=256,
                 pts_dim=3,
                 num_sampled_points=10,
                 use_refpt_qpos=False,
                 refpt_qpos_depth=1,
                 with_cp=False,
                 with_lclc_iterative_refinement=False,
                 hops_lclc_iterative_refinement=1,
                 with_lclc_dist_attn_bias=False,
                 refpt_pos_layer='PositionEmbeddingSine',

                 # if use nn.embedding, do not exchange q, qpos
                 donot_exchange_query_pos_when_use_refpt_qpos=False,
                 with_lclc_relation_attn_bias=False,
                 relation_embedding=dict(
                    type='PositionRelationEmbedding',
                    embed_dim=16*2,
                    num_heads=8,
                    num_lanes_one2one=300,
                    add_angle_relation=False,
                    add_deltaxy_relation=False,
                    norm_xy=False,
                    with_parallel_case=False
                ),
                 num_lanes_one2one=300,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.return_intermediate = return_intermediate
        self.fp16_enabled = False
        self.pc_range = pc_range
        self.pts_dim = pts_dim
        self.num_sampled_points = num_sampled_points
        self.with_cp = with_cp
        self.with_lclc_iterative_refinement = with_lclc_iterative_refinement
        if isinstance(hops_lclc_iterative_refinement, int):
            hops_lclc_iterative_refinement = [hops_lclc_iterative_refinement for _ in self.layers]
        self.hops_lclc_iterative_refinement = hops_lclc_iterative_refinement
        self.with_lclc_dist_attn_bias = with_lclc_dist_attn_bias

        # if with_lclc_iterative_refinement:
        #     assert all([isinstance(l.attentions[0], SeparateAttention) for l in self.layers])

        for layer in self.layers:
            assert layer.batch_first, 'LaneDecoder only supports batch_first'

        self.use_refpt_qpos = use_refpt_qpos
        if use_refpt_qpos:
            if refpt_pos_layer == 'PositionEmbeddingSine':
                self.lane_refpt_qpos = PositionEmbeddingSine(
                    input_channel=num_sampled_points * 2,
                    out_channel=embed_dims,
                    embed_dims=32,
                    temperature=10000,
                    depth=refpt_qpos_depth,
                )
            elif refpt_pos_layer == 'learned':
                self.lane_refpt_qpos = nn.Linear(num_sampled_points * 3, embed_dims)
            elif 'septs' in refpt_pos_layer:
                self.lane_refpt_qpos = MySEPtsPosEmbeddingSine(
                    each_pos_feats=128,
                    embed_dims=embed_dims,
                    coord_dims=3 if 'xyz' in refpt_pos_layer else 2,
                    with_angel=True if 'angel' in refpt_pos_layer else False,
                )
            else:
                raise ValueError('not implemented QAQ')
        if self.need_point_query_pos:
            self.lane_point_refpt_qpos = PositionEmbeddingSine(
                input_channel=2,
                out_channel=embed_dims,
                embed_dims=embed_dims,
                temperature=10000,
                depth=refpt_qpos_depth,
            )

        if self.need_point_embedding:
            self.point_embedding = nn.Embedding(num_sampled_points, embed_dims)
            torch.nn.init.uniform_(self.point_embedding.weight)

        self.donot_exchange_query_pos_when_use_refpt_qpos = donot_exchange_query_pos_when_use_refpt_qpos

        self.num_lanes_one2one = num_lanes_one2one

        self.with_lclc_relation_attn_bias = with_lclc_relation_attn_bias
        if self.with_lclc_relation_attn_bias:
            self.lclc_rel_posemb = build_relation_embedding(relation_embedding)

    @property
    def need_point_embedding(self):
        return any([
            getattr(layer, 'use_point_query_for_deform', False) and 
            getattr(layer, 'lane2point_query_strategy', 'latr') == 'latr'
        for layer in self.layers])

    @property
    def need_point_query_pos(self):
        return any([
            getattr(layer, 'use_point_query_for_deform', False)
        for layer in self.layers])

    def generate_biased_attn_mask(self, bias_map, init_self_attn_mask):
        if self.training:
            self_attn_mask = torch.zeros_like(init_self_attn_mask).float()
            self_attn_mask.masked_fill_(init_self_attn_mask, float('-inf'))
            self_attn_mask = self_attn_mask[None].repeat(bias_map.shape[0], 1, 1)
            self_attn_mask[:, :self.num_lanes_one2one, :self.num_lanes_one2one] += bias_map
        else:
            self_attn_mask = bias_map
        
        return self_attn_mask


    def forward(
        self,
        query,
        key=None,
        value=None,
        query_pos=None,
        reference_points=None,
        reg_branches=None,
        cls_branches=None,
        attr_branch=None,
        lclc_branches=None,
        key_padding_mask=None,
        self_attn_mask=None,
        spatial_shapes=None,
        level_start_index=None,

        img_metas=None,
        pv_feat=None,
        img_feats=None,
        **kwargs,
    ):
        if self.use_refpt_qpos and not self.donot_exchange_query_pos_when_use_refpt_qpos: # exchange
            query, query_pos = query_pos, query

        output = query
        init_reference_points = reference_points.clone()

        intermediate = []
        intermediate_reference_points = [init_reference_points]
        # intermediate_sampled_poitns = []
        intermediate_lclc_pred = []

        transformer_extra_kwargs = {}
        if self.need_point_embedding:
            transformer_extra_kwargs.update(dict(
                point_embedding=self.point_embedding.weight,
            ))
        init_self_attn_mask = self_attn_mask

        for lid, layer in enumerate(self.layers):
            if self.with_lclc_iterative_refinement and lid > 0:
                with torch.no_grad():
                    lclc_pred = intermediate_lclc_pred[-1].detach()
                    num_heads = layer.attentions[0].num_heads
                    nondirect_edge = lclc_pred + lclc_pred.permute(0, 2, 1)
                    if self.hops_lclc_iterative_refinement[lid] > 1:
                        nondirect_edge = torch.matrix_power(nondirect_edge, self.hops_lclc_iterative_refinement[lid]) + nondirect_edge
                    nondirect_edge = repeat(nondirect_edge, 'b h w -> (b n) h w', n=num_heads)
                    self_attn_mask = self.generate_biased_attn_mask(nondirect_edge, init_self_attn_mask)
                    
            elif self.with_lclc_dist_attn_bias and lid > 0:
                with torch.no_grad():
                    num_heads = layer.attentions[0].num_heads
                    endpoint = reference_points[:, :self.num_lanes_one2one, [0, -1], :].detach() # b,n, 4, 3
                    endpoint_min_dist = torch.minimum(
                        torch.norm(endpoint[:, None, :, 0, :2] - endpoint[..., None, 1, :2], p=2, dim=-1),
                        torch.norm(endpoint[:, None, :, 1, :2] - endpoint[..., None, 0, :2], p=2, dim=-1),
                    )
                    sigma = 0.1
                    sigma2 = sigma ** 2
                    self_attn_bias = inverse_sigmoid(torch.exp(-(endpoint_min_dist ** 2) / 2 / sigma2).clamp(1e-6, 1 - 1e-6))
                    nondirect_edge = repeat(self_attn_bias, 'b h w -> (b n) h w', n=num_heads)
                    self_attn_mask = self.generate_biased_attn_mask(nondirect_edge, init_self_attn_mask)
                    
            elif self.with_lclc_relation_attn_bias and lid > 0:
                num_heads = layer.attentions[0].num_heads
                new_dist_bias = self.lclc_rel_posemb(reference_points)
                self_attn_mask = self.generate_biased_attn_mask(new_dist_bias, init_self_attn_mask)
            else:
                self_attn_mask = init_self_attn_mask

            # BS NUM_QUERY NUM_LEVEL NUM_REFPTS 3
            # reference_points_input = reference_points[..., None, [0, -1], :2]
            reference_points_input = bezier_curve_sample(
                reference_points, self.num_sampled_points)
            # intermediate_sampled_poitns.append(reference_points_input)
            # unsqeeze for num level
            reference_points_input = reference_points_input.unsqueeze(2)

            if self.need_point_query_pos:
                point_query_pos = self.lane_point_refpt_qpos(rearrange(
                    reference_points_input[..., :2], 'b n nlvl np xy -> b (n np) nlvl xy'))
                transformer_extra_kwargs.update(dict(
                    point_query_pos=point_query_pos))

            if self.use_refpt_qpos:
                        query_pos = self.lane_refpt_qpos(reference_points_input)

            if self.training and self.with_cp:
                output = cp.checkpoint(
                    layer,

                    use_reentrant=False,

                    query=output,
                    key=key,
                    value=value,
                    query_pos=query_pos,
                    reference_points=reference_points_input,
                    key_padding_mask=key_padding_mask,
                    attn_masks=[self_attn_mask, None],
                    spatial_shapes=spatial_shapes,
                    level_start_index=level_start_index,
                    pc_range=self.pc_range,

                    **transformer_extra_kwargs,
                )
            else:
                output = layer(
                    query=output,
                    key=key,
                    value=value,
                    query_pos=query_pos,
                    reference_points=reference_points_input,
                    key_padding_mask=key_padding_mask,
                    attn_masks=[self_attn_mask, None],
                    spatial_shapes=spatial_shapes,
                    level_start_index=level_start_index,
                    pc_range=self.pc_range,

                    **transformer_extra_kwargs,
                )

            tmp = reg_branches[lid](output)
            bs, num_query, _ = tmp.shape
            tmp = tmp.view(bs, num_query, -1, self.pts_dim)

            tmp = tmp + inverse_sigmoid(reference_points)
            tmp = tmp.sigmoid()
            reference_points = tmp.detach()

            if lid < len(self.layers) - 1 and self.with_lclc_iterative_refinement:
                # lc_attr = attr_branch[lid](output)
                num_o2o = self.num_lanes_one2one
                assert layer.batch_first
                lclc_preds = lclc_branches[lid](
                    [output[:, :num_o2o]], [output[:, :num_o2o]],
                    [reference_points[:, :num_o2o].flatten(-2)],
                    [reference_points[:, :num_o2o].flatten(-2)],
                )
                if isinstance(lclc_preds, (list, tuple)): # custom topo ll head
                    if self.training:
                        lclc_pred = lclc_preds[0][0]
                    else:
                        lclc_pred = lclc_preds[0]
                else:
                    lclc_pred = lclc_preds

                lclc_pred = lclc_pred.squeeze(-1)
                intermediate_lclc_pred.append(lclc_pred)

            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(
                intermediate_reference_points), torch.stack(intermediate_lclc_pred) if self.with_lclc_iterative_refinement else []

        return output, reference_points, lclc_pred


@TRANSFORMER_LAYER.register_module()
class CustomDetrTransformerDecoderLayerCP(BaseTransformerLayer):

    def __init__(self,
                 attn_cfgs,
                 ffn_cfgs,
                 operation_order=None,
                 norm_cfg=dict(type='LN'),
                 **kwargs):
        super().__init__(
            attn_cfgs=attn_cfgs,
            ffn_cfgs=ffn_cfgs,
            operation_order=operation_order,
            norm_cfg=norm_cfg,
            **kwargs)
        assert len(operation_order) == 6
        assert set(operation_order) == set(
            ['self_attn', 'norm', 'cross_attn', 'ffn'])



@TRANSFORMER_LAYER.register_module()
class Lane2PointTransformerLayer(BaseTransformerLayer):
    def __init__(self,
                 use_point_query_for_deform=False,
                 lane2point_query_strategy='latr',
                 point2lane_query_strategy='mlp',
                 batch_first=True,
                 num_sampled_points=11,
                 **kwargs):
        super().__init__(batch_first=batch_first, **kwargs)
        assert batch_first
        embed_dims = self.attentions[0].embed_dims
        self.use_point_query_for_deform = use_point_query_for_deform
        self.lane2point_query_strategy = lane2point_query_strategy
        self.point2lane_query_strategy = point2lane_query_strategy
        self.num_sampled_points = num_sampled_points
        if use_point_query_for_deform:
            if lane2point_query_strategy == 'latr':
                pass
            elif lane2point_query_strategy == 'xyz_mlp':
                raise NotImplementedError('xyz_mlp lane-to-point query is not part of the released CoPo config.')
            else:
                raise ValueError(f'Unknown lane2point query strategy: {lane2point_query_strategy}')

            if point2lane_query_strategy == 'mlp':
                self.point2lane_query_layer = nn.Linear(num_sampled_points, 1)
            else:
                raise ValueError(f'Unknown point2lane query strategy: {point2lane_query_strategy}')

    def forward(self,
                query,
                key=None,
                value=None,
                query_pos=None,
                key_pos=None,
                attn_masks=None,
                query_key_padding_mask=None,
                key_padding_mask=None,
                **kwargs):
        norm_index = 0
        attn_index = 0
        ffn_index = 0
        identity = query
        if attn_masks is None:
            attn_masks = [None for _ in range(self.num_attn)]
        elif isinstance(attn_masks, torch.Tensor):
            attn_masks = [
                copy.deepcopy(attn_masks) for _ in range(self.num_attn)
            ]
            warnings.warn(f'Use same attn_mask in all attentions in '
                          f'{self.__class__.__name__} ')
        else:
            assert len(attn_masks) == self.num_attn, f'The length of ' \
                        f'attn_masks {len(attn_masks)} must be equal ' \
                        f'to the number of attention in ' \
                        f'operation_order {self.num_attn}'

        for layer in self.operation_order:
            if layer == 'self_attn':
                temp_key = temp_value = query
                query = self.attentions[attn_index](
                    query,
                    temp_key,
                    temp_value,
                    identity if self.pre_norm else None,
                    query_pos=query_pos,
                    key_pos=query_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=query_key_padding_mask,
                    **kwargs)
                attn_index += 1
                identity = query

            elif layer == 'norm':
                query = self.norms[norm_index](query)
                norm_index += 1

            elif layer == 'cross_attn':

                if self.use_point_query_for_deform:
                    reference_points = kwargs.pop('reference_points')
                    if self.lane2point_query_strategy == 'latr':
                        # merge number query and number points
                        point_embedding = kwargs['point_embedding']
                        query = rearrange(query, 'b n c -> b n 1 c') + rearrange(point_embedding, 'k c -> 1 1 k c')
                        query = rearrange(query, 'b n k c -> b (n k) c')
                        reference_points = rearrange(reference_points, 'b nq nlvl np xyz -> b (nq np) nlvl 1 xyz')
                        query_pos = kwargs['point_query_pos']
                        # query_pos = query_pos[:, :, None] + rearrange(point_query_pos, ' b (n np) c -> b n np c', n=query_pos.shape[1])
                        # query_pos = query_pos.flatten(1, 2)
                    else:
                        raise ValueError(f'Unknown lane2point query strategy: {lane2point_query_strategy}')

                query = self.attentions[attn_index](
                    query,
                    key,
                    value,
                    identity if self.pre_norm else None,
                    query_pos=query_pos,
                    key_pos=key_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=key_padding_mask,
                    reference_points=reference_points,
                    **kwargs)

                if self.use_point_query_for_deform:
                    if self.point2lane_query_strategy == 'mlp':
                        query = self.point2lane_query_layer(rearrange(
                            query, 'b (n np) c -> b n c np', np=self.num_sampled_points)
                        ).squeeze(-1)
                    else:
                        raise ValueError(f'Unknown point2lane query strategy: {self.point2lane_query_strategy}')

                attn_index += 1
                identity = query

            elif layer == 'ffn':
                query = self.ffns[ffn_index](
                    query, identity if self.pre_norm else None)
                ffn_index += 1

        return query


@TRANSFORMER_LAYER.register_module()
class DetrTransformerDecoderLayerWithDepth(BaseTransformerLayer):
    """Implements decoder layer in DETR transformer.

    Args:
        attn_cfgs (list[`mmcv.ConfigDict`] | list[dict] | dict )):
            Configs for self_attention or cross_attention, the order
            should be consistent with it in `operation_order`. If it is
            a dict, it would be expand to the number of attention in
            `operation_order`.
        feedforward_channels (int): The hidden dimension for FFNs.
        ffn_dropout (float): Probability of an element to be zeroed
            in ffn. Default 0.0.
        operation_order (tuple[str]): The execution order of operation
            in transformer. Such as ('self_attn', 'norm', 'ffn', 'norm').
            Default：None
        act_cfg (dict): The activation config for FFNs. Default: `LN`
        norm_cfg (dict): Config dict for normalization layer.
            Default: `LN`.
        ffn_num_fcs (int): The number of fully-connected layers in FFNs.
            Default：2.
    """

    def __init__(self,
                 attn_cfgs,
                 ffn_cfgs,
                 operation_order=None,
                 norm_cfg=dict(type='LN'),
                 **kwargs):
        super(DetrTransformerDecoderLayerWithDepth, self).__init__(
            attn_cfgs=attn_cfgs,
            ffn_cfgs=ffn_cfgs,
            operation_order=operation_order,
            norm_cfg=norm_cfg,
            **kwargs)
        assert len(operation_order) == 6
        assert set(operation_order) == set(
            ['self_attn', 'norm', 'cross_attn', 'ffn'])

    def forward(self,
                query,
                key=None,
                value=None,
                query_pos=None,
                key_pos=None,
                attn_masks=None,
                query_key_padding_mask=None,
                key_padding_mask=None,
                **kwargs):

        norm_index = 0
        attn_index = 0
        ffn_index = 0
        identity = query
        if attn_masks is None:
            attn_masks = [None for _ in range(self.num_attn)]
        elif isinstance(attn_masks, torch.Tensor):
            attn_masks = [
                copy.deepcopy(attn_masks) for _ in range(self.num_attn)
            ]
            warnings.warn(f'Use same attn_mask in all attentions in '
                          f'{self.__class__.__name__} ')
        else:
            assert len(attn_masks) == self.num_attn, f'The length of ' \
                        f'attn_masks {len(attn_masks)} must be equal ' \
                        f'to the number of attention in ' \
                        f'operation_order {self.num_attn}'

        for layer in self.operation_order:
            if layer == 'self_attn':
                temp_key = temp_value = query
                query = self.attentions[attn_index](
                    query,
                    temp_key,
                    temp_value,
                    identity if self.pre_norm else None,
                    query_pos=query_pos,
                    key_pos=query_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=query_key_padding_mask,
                    **kwargs)
                attn_index += 1
                identity = query

            elif layer == 'norm':
                query = self.norms[norm_index](query)
                norm_index += 1

            elif layer == 'cross_attn':
                query = self.attentions[attn_index](
                    query,
                    key,
                    value,
                    identity if self.pre_norm else None,
                    query_pos=query_pos,
                    key_pos=key_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=key_padding_mask,
                    **kwargs)
                attn_index += 1
                identity = query

            elif layer == 'ffn':
                query = self.ffns[ffn_index](
                    query, identity if self.pre_norm else None)
                ffn_index += 1

        return query



@TRANSFORMER.register_module()
class DeformableDetrTransformerWithDepth(DeformableDetrTransformer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_depth = nn.Linear(self.embed_dims, 1)
        xavier_init(self.reference_depth, distribution='uniform', bias=0.)

    def gen_encoder_output_proposals(self, memory, memory_padding_mask,
                                     spatial_shapes):
        N, S, C = memory.shape
        proposals = []
        _cur = 0
        for lvl, (H, W) in enumerate(spatial_shapes):
            mask_flatten_ = memory_padding_mask[:, _cur:(_cur + H * W)].view(
                N, H, W, 1)
            valid_H = torch.sum(~mask_flatten_[:, :, 0, 0], 1)
            valid_W = torch.sum(~mask_flatten_[:, 0, :, 0], 1)

            grid_y, grid_x = torch.meshgrid(
                torch.linspace(
                    0, H - 1, H, dtype=torch.float32, device=memory.device),
                torch.linspace(
                    0, W - 1, W, dtype=torch.float32, device=memory.device))
            grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)

            scale = torch.cat([valid_W.unsqueeze(-1),
                               valid_H.unsqueeze(-1)], 1).view(N, 1, 1, 2)
            grid = (grid.unsqueeze(0).expand(N, -1, -1, -1) + 0.5) / scale
            wh = torch.ones_like(grid) * 0.05 * (2.0**lvl)
            proposal = torch.cat((grid, wh), -1).view(N, -1, 4)
            proposals.append(proposal)
            _cur += (H * W)
        output_proposals = torch.cat(proposals, 1)
        output_proposals_valid = ((output_proposals > 0.01) &
                                  (output_proposals < 0.99)).all(
                                      -1, keepdim=True)
        output_proposals = torch.log(output_proposals / (1 - output_proposals))
        output_proposals = output_proposals.masked_fill(
            memory_padding_mask.unsqueeze(-1), float('inf'))
        output_proposals = output_proposals.masked_fill(
            ~output_proposals_valid, float('inf'))

        output_memory = memory
        output_memory = output_memory.masked_fill(
            memory_padding_mask.unsqueeze(-1), float(0))
        output_memory = output_memory.masked_fill(~output_proposals_valid,
                                                  float(0))
        output_memory = self.enc_output_norm(self.enc_output(output_memory))
        return output_memory, output_proposals

    def forward(self,
                mlvl_feats,
                mlvl_masks,
                query_embed,
                mlvl_pos_embeds,
                reg_branches=None,
                cls_branches=None,
                **kwargs):
        assert self.as_two_stage or query_embed is not None

        feat_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (feat, mask, pos_embed) in enumerate(
                zip(mlvl_feats, mlvl_masks, mlvl_pos_embeds)):
            bs, c, h, w = feat.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            feat = feat.flatten(2).transpose(1, 2)
            mask = mask.flatten(1)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed = pos_embed + self.level_embeds[lvl].view(1, 1, -1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            feat_flatten.append(feat)
            mask_flatten.append(mask)
        feat_flatten = torch.cat(feat_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=feat_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1, )), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack(
            [self.get_valid_ratio(m) for m in mlvl_masks], 1)

        reference_points = \
            self.get_reference_points(spatial_shapes,
                                      valid_ratios,
                                      device=feat.device)

        feat_flatten = feat_flatten.permute(1, 0, 2)  # (H*W, bs, embed_dims)
        lvl_pos_embed_flatten = lvl_pos_embed_flatten.permute(
            1, 0, 2)  # (H*W, bs, embed_dims)
        memory = self.encoder(
            query=feat_flatten,
            key=None,
            value=None,
            query_pos=lvl_pos_embed_flatten,
            query_key_padding_mask=mask_flatten,
            spatial_shapes=spatial_shapes,
            reference_points=reference_points,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            **kwargs)

        memory = memory.permute(1, 0, 2)
        bs, _, c = memory.shape
        if self.as_two_stage:
            output_memory, output_proposals = \
                self.gen_encoder_output_proposals(
                    memory, mask_flatten, spatial_shapes)
            output_proposals = torch.nan_to_num(output_proposals, nan=0.0, posinf=1.0, neginf=-1.0)
            enc_outputs_class = cls_branches[self.decoder.num_layers](
                output_memory)
            enc_outputs_coord_unact = \
                reg_branches[
                    self.decoder.num_layers](output_memory)[..., :4] + output_proposals

            topk = self.two_stage_num_proposals
            # We only use the first channel in enc_outputs_class as foreground,
            # the other (num_classes - 1) channels are actually not used.
            # Its targets are set to be 0s, which indicates the first
            # class (foreground) because we use [0, num_classes - 1] to
            # indicate class labels, background class is indicated by
            # num_classes (similar convention in RPN).
            # See https://github.com/open-mmlab/mmdetection/blob/master/mmdet/models/dense_heads/deformable_detr_head.py#L241 # noqa
            # This follows the official implementation of Deformable DETR.
            topk_proposals = torch.topk(
                enc_outputs_class[..., 0], topk, dim=1)[1]
            topk_coords_unact = torch.gather(
                enc_outputs_coord_unact, 1,
                topk_proposals.unsqueeze(-1).repeat(1, 1, 4))
            topk_coords_unact = topk_coords_unact.detach()
            reference_points = topk_coords_unact.sigmoid()
            init_reference_out = reference_points
            pos_trans_out = self.pos_trans_norm(
                self.pos_trans(self.get_proposal_pos_embed(topk_coords_unact)))
            query_pos, query = torch.split(pos_trans_out, c, dim=2)
        else:
            query_pos, query = torch.split(query_embed, c, dim=1)
            query_pos = query_pos.unsqueeze(0).expand(bs, -1, -1)
            query = query.unsqueeze(0).expand(bs, -1, -1)
            reference_points = self.reference_points(query_pos).sigmoid()
            init_reference_out = reference_points

        reference_depth = self.reference_depth(query_pos).sigmoid()
        init_reference_out = reference_points
        reference_points = torch.cat([reference_points, reference_depth], dim=-1)

        # decoder
        query = query.permute(1, 0, 2)
        memory = memory.permute(1, 0, 2)
        query_pos = query_pos.permute(1, 0, 2)
        inter_states, inter_references, inter_depths = self.decoder(
            query=query,
            key=None,
            value=memory,
            query_pos=query_pos,
            key_padding_mask=mask_flatten,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            reg_branches=reg_branches,
            **kwargs)

        inter_references_out = inter_references
        if self.as_two_stage:
            return inter_states, init_reference_out,\
                inter_references_out, enc_outputs_class,\
                enc_outputs_coord_unact, \
                inter_depths
        return inter_states, init_reference_out, \
            inter_references_out, None, None, \
            inter_depths



@TRANSFORMER_LAYER_SEQUENCE.register_module()
class DeformableDetrTransformerDecoderWithDepth(TransformerLayerSequence):
    """Implements the decoder in DETR transformer.

    Args:
        return_intermediate (bool): Whether to return intermediate outputs.
        coder_norm_cfg (dict): Config of last normalization layer. Default：
            `LN`.
    """

    def __init__(self, *args, return_intermediate=False, **kwargs):

        super(DeformableDetrTransformerDecoderWithDepth, self).__init__(*args, **kwargs)
        self.return_intermediate = return_intermediate

    def forward(self,
                query,
                *args,
                reference_points=None,
                valid_ratios=None,
                reg_branches=None,
                **kwargs):
        output = query
        reference_points, reference_depth = torch.split(
            reference_points, [reference_points.shape[-1] - 1, 1], dim=-1)

        intermediate = []
        intermediate_reference_points = []
        intermediate_depth = []
        for lid, layer in enumerate(self.layers):
        
            if reference_points.shape[-1] == 4:
                reference_points_input = reference_points[:, :, None] * \
                    torch.cat([valid_ratios, valid_ratios], -1)[:, None]
            else:
                assert reference_points.shape[-1] == 2
                reference_points_input = reference_points[:, :, None] * \
                    valid_ratios[:, None]
            output = layer(
                output,
                *args,
                reference_points=reference_points_input,
                reference_depth=reference_depth,
                **kwargs)
            output = output.permute(1, 0, 2)

            if reg_branches is not None:
                tmp = reg_branches[lid](output)

                if reference_points.shape[-1] == 4:
                    new_reference_points = tmp[..., :4] + inverse_sigmoid(
                        reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                else:
                    assert reference_points.shape[-1] == 2
                    new_reference_points = tmp[..., :4]
                    new_reference_points[..., :2] = tmp[
                        ..., :2] + inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()

            new_reference_depth = (inverse_sigmoid(
                reference_depth) + tmp[..., -1:]).sigmoid()
            reference_depth = new_reference_depth.detach()

            output = output.permute(1, 0, 2)
            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)
                intermediate_depth.append(new_reference_depth) # before detach for loss

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(
                intermediate_reference_points), torch.stack(
                intermediate_depth)

        return output, reference_points, new_reference_depth
