import copy

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat, einsum

import mmcv
from mmcv.cnn import Linear, bias_init_with_prob, build_activation_layer
from mmcv.cnn.bricks.transformer import build_feedforward_network
from mmcv.runner import auto_fp16, force_fp32
from mmcv.utils import TORCH_VERSION, digit_version
from mmdet.core import build_assigner, build_sampler, multi_apply, reduce_mean
from mmdet.models.builder import HEADS, build_loss
from mmdet.models.dense_heads import AnchorFreeHead
from mmdet.models.utils import build_transformer
from mmdet.models.utils.transformer import inverse_sigmoid
from math import factorial

from mmcv.cnn.bricks.registry import (ATTENTION, FEEDFORWARD_NETWORK, POSITIONAL_ENCODING,
                                      TRANSFORMER_LAYER, TRANSFORMER_LAYER_SEQUENCE)

from mmcv.utils import (ConfigDict, build_from_cfg, deprecated_api_warning,
                        to_2tuple)

from mmdet.core.bbox.iou_calculators import bbox_overlaps
from mmdet.core import bbox_xyxy_to_cxcywh

from projects.topomlp.models.heads.topo_ll_head import TopoLLHead
from projects.topomlp.models.heads.topo_lt_head import TopoLTHead
from .misc import bezier_curve_sample, build_pos_embed

from .edge_feat import compute_angle_between_lanes



class TopoV2HeadMixIn(object):

    def init_custom_modules(
        self,
        o1_type='lane',
        o2_type='bbox',
        nce_loss_weight=0.,
        nce_num_pos=1,
        nce_num_neg=3,
        nce_use_all_pos=True,
    ):
        self.rpe = None

        self.o1_type = o1_type
        self.o2_type = o2_type
        self.nce_loss_weight = nce_loss_weight
        self.nce_num_pos = nce_num_pos
        self.nce_num_neg = nce_num_neg
        self.nce_use_all_pos = nce_use_all_pos
        if nce_use_all_pos:
            assert nce_num_pos == 1, 'this need to be 1'

    def update_relation_feat(
        self,
        o1_feats, o1_outs,
        o2_feats, o2_outs,
        relationship_tensor=None,
        **kwargs,
    ):
        if getattr(self, 'rpe') is not None:
            def get_pos_feat(outs, t):
                if t == 'lane':
                    pos_feat = outs['all_lanes_preds']
                elif t == 'bbox':
                    pos_feat = outs['all_bbox_preds'][..., :2]
                else:
                    raise ValueError(f'{t} not supported')
                return pos_feat

            o1_pos_feat = get_pos_feat(o1_outs, self.o1_type)
            o2_pos_feat = get_pos_feat(o2_outs, self.o2_type)
            rpe_emb = self.rpe(o1_pos_feat, o2_pos_feat, **kwargs)
            relationship_tensor = relationship_tensor + rpe_emb

        return relationship_tensor

    def full_loss(
        self,
        rel_preds,
        o1_pos,
        o2_pos,
        o1_assign_results,
        o2_assign_results,
        gt_adjs,
        layer_idx=-1,
    ):
        assert layer_idx == -1
        losses = dict()

        B, num_query_o1, num_query_o2, _ = rel_preds.size()
        o1_assign = o1_assign_results[-1]
        o1_pos_inds = o1_assign['pos_inds']
        o1_pos_assigned_gt_inds = o1_assign['pos_assigned_gt_inds']

        if self.shared_param:
            o2_assign = o1_assign
            o2_pos_inds = o1_pos_inds
            o2_pos_assigned_gt_inds = o1_pos_assigned_gt_inds
        else:
            o2_assign = o2_assign_results[-1]
            o2_pos_inds = o2_assign['pos_inds']
            o2_pos_assigned_gt_inds = o2_assign['pos_assigned_gt_inds']

        all_targets = []
        all_rel_preds = []
        all_nce_pairs = []

        for i in range(B):
            gt_adj = gt_adjs[i]
            target = torch.zeros_like(rel_preds[i].squeeze(-1), dtype=gt_adj.dtype, device=rel_preds.device)
            xs = o1_pos_inds[i].unsqueeze(-1).repeat(1, o2_pos_inds[i].size(0))
            ys = o2_pos_inds[i].unsqueeze(0).repeat(o1_pos_inds[i].size(0), 1)
            target[xs, ys] = gt_adj[o1_pos_assigned_gt_inds[i]][:, o2_pos_assigned_gt_inds[i]]
            xs_new = o1_pos_inds[i]
            ys_new = o2_pos_inds[i]

            if self.o2_type == 'bbox':
                target = 1 - target[xs_new][:, ys_new].view(-1).long()
                rel_pred = rel_preds[i][xs_new][:, ys_new].view(-1, 1)
            elif self.o2_type == 'lane':
                target = 1 - target[xs_new][:, ys_new].view(-1).long()
                rel_pred = rel_preds[i][xs_new][:, ys_new].view(-1, 1)
            else:
                raise NotImplementedError()

            if self.nce_loss_weight > 0 and target.numel() > 0 and min(len(xs_new), len(ys_new)) >= max(self.nce_num_pos, self.nce_num_neg):
                masked_rel_pred = rel_pred.view(len(xs_new), -1)
                target_hw = target.view(len(xs_new), -1)

                mask_gt_neg = target_hw == 1
                mask_gt_pos = target_hw == 0

                P_masked_gt_1 = masked_rel_pred.masked_fill(mask_gt_neg, float('inf'))
                P_masked_gt_0 = masked_rel_pred.masked_fill(mask_gt_pos, float('-inf'))

                for direct in [0, 1]:
                    top_k_min_values_gt_1, _ = \
                        torch.topk(P_masked_gt_1,
                                   (len(xs_new) if direct == 0 else len(ys_new)),
                                   dim=direct, largest=False)
                    top_j_max_values_gt_0, _ = \
                        torch.topk(P_masked_gt_0,
                                   min(target_hw.shape[direct], self.nce_num_neg),
                                   dim=direct, largest=True)

                    if direct == 0:
                        top_k_min_values_gt_1 = top_k_min_values_gt_1.transpose(0, 1)
                        top_j_max_values_gt_0 = top_j_max_values_gt_0.transpose(0, 1)

                    all_nce_pairs.append(torch.cat([
                        rearrange(top_k_min_values_gt_1, 'b k -> b k 1'),
                        repeat(top_j_max_values_gt_0, 'b j -> b k j',
                                k=top_k_min_values_gt_1.shape[1]),
                    ], dim=-1).flatten(0, 1))

            all_rel_preds.append(rel_pred)
            all_targets.append(target)

        if sum([t.shape[0] for t in all_targets]) == 0:
            loss_rel = rel_preds.mean() * 0.
        else:
            loss_rel = self.loss_rel(
                torch.cat(all_rel_preds, dim=0),
                torch.cat(all_targets, dim=0))

        if digit_version(TORCH_VERSION) >= digit_version('1.8'):
            loss_rel = torch.nan_to_num(loss_rel)
        losses.update(dict(loss_rel=loss_rel))

        if self.o2_type == 'lane':
            if self.loss_ll_l1_weight > 0:
                loss_ll_l1 = self.loss_ll_l1(
                    o1_pos, o2_pos,
                    o1_pos_inds,
                    o2_pos_inds,
                    1 - torch.cat(all_targets, dim=0))
                if digit_version(TORCH_VERSION) >= digit_version('1.8'):
                    loss_ll_l1 = torch.nan_to_num(loss_ll_l1)
            losses.update(dict(loss_ll_l1=loss_ll_l1))

        if self.nce_loss_weight > 0:
            if len(all_nce_pairs):
                all_nce_pairs = torch.cat(all_nce_pairs)
                is_valid = torch.isfinite(all_nce_pairs).all(dim=1)

                if is_valid.sum() == 0:
                    loss_rel_nce = rel_preds.sum() * 0
                else:
                    all_nce_pairs = all_nce_pairs[is_valid]
                    loss_rel_nce = F.cross_entropy(
                        all_nce_pairs,
                        torch.zeros_like(all_nce_pairs[:, 0]).long())
                    loss_rel_nce = torch.nan_to_num(loss_rel_nce)
            else:
                loss_rel_nce = rel_preds.sum() * 0
            losses[f'loss_nce_rel'] = loss_rel_nce * self.nce_loss_weight

        return losses

    def control_points_to_lane_points(self, lanes):

        lanes = lanes.reshape(-1, lanes.shape[-1] // 3, 3)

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




@HEADS.register_module()
class CustomTopoLTHead(TopoLTHead, TopoV2HeadMixIn):
    def __init__(self, *args,
                 in_channels_o1,
                 in_channels_o2=None,
                 shared_param=False,
                 loss_rel=dict(
                    type='FocalLoss',
                    use_sigmoid=True,
                    gamma=2.0,
                    alpha=0.25),
                 add_pos=False,
                 pos_dimension=9,
                 is_detach=False,
                 pc_range=None,
                 lc_bsample_num=11,
                 pos_embed1=dict(
                    type='PositionEmbeddingSine',
                    input_channel=11*2,
                    embed_dims=32,
                    out_channel=128,
                 ),
                 pos_embed2=dict(
                    type='PositionEmbeddingSine',
                    input_channel=2*2,
                    embed_dims=32,
                    out_channel=128,
                    ),
                 with_lcdv=False,
                 **kwargs):
        super().__init__(
            in_channels_o1=in_channels_o1,
            in_channels_o2=in_channels_o2,
            shared_param=shared_param,
            loss_rel=loss_rel,
            add_pos=add_pos,
            pos_dimension=pos_dimension,
            is_detach=is_detach,
        )
        self.pc_range = pc_range
        self.init_custom_modules(
            *args, o1_type='lane', o2_type='bbox', **kwargs)
        if self.add_pos:
            self.pos_embed = None
            del self.pos_embed
            self.pos_embed1 = build_pos_embed(**pos_embed1)
            self.pos_embed2 = build_pos_embed(**pos_embed2)

        self.lc_bsample_num = lc_bsample_num

        self.with_lcdv = with_lcdv
        if self.with_lcdv:
            self.lcdv_fuse = nn.Sequential(
                nn.Linear(256, self.MLP_o2.layers[-1].out_features),
                nn.ReLU(True)
            )

    def forward(self, o1_feats, o2_feats,
                img_metas=None,
                all_lc_preds_list=None,
                all_te_preds_list=None,
                all_lc_cls_scores_list=None,
                all_te_cls_scores_list=None,
                **kwargs):

        layer_idx = [len(o1_feats) - 1]

        all_relation_preds = []
        all_relationship_tensors = []

        for lidx in layer_idx:
            o1_embeds = o1_feats[lidx].clone()
            o2_embeds = o2_feats[lidx].clone()

            if self.is_detach:
                o1_embeds = o1_embeds.detach()
                o2_embeds = o2_embeds.detach()

            o1_embeds = self.MLP_o1(o1_embeds)
            o2_embeds = self.MLP_o2(o2_embeds)

            if self.add_pos or self.with_lcdv:

                with torch.no_grad():
                    lidar2img = torch.from_numpy(np.stack([
                        tmp['lidar2img'][0] for tmp in img_metas
                    ])).to(o1_embeds)
                    img_shape = img_metas[0]['img_shape']
                    lc_pred = all_lc_preds_list[lidx].unflatten(-1, (-1, 3))
                    lc_pred = bezier_curve_sample(lc_pred, num_samples=self.lc_bsample_num)
                    te_pred = all_te_preds_list[lidx][..., :4]
                    pc_range = self.pc_range

                    refpt_3d = lc_pred

                    refpt_cam = einsum(
                        F.pad(refpt_3d, (0, 1), value=1), lidar2img,
                        'b ... k, b m k -> b ... m')
                    eps = 1e-6
                    refpt_img = torch.stack([
                        refpt_cam[..., 0] / refpt_cam[..., 2].clamp(eps) / img_shape[0][1],
                        refpt_cam[..., 1] / refpt_cam[..., 2].clamp(eps) / img_shape[0][0],
                        refpt_cam[..., 2]
                    ], dim=-1)
                    invalid_mask = (refpt_img[..., 0] < 0).float() + (refpt_img[..., 0] >= 1).float() + \
                                   (refpt_img[..., 1] < 0).float() + (refpt_img[..., 1] >= 1).float() + \
                                   (refpt_img[..., 2] < eps).float()
                    refpt_img[invalid_mask.bool()] = 0

                    refpt_img = torch.nan_to_num(refpt_img.clamp(0, 1))
                    te_pred = torch.nan_to_num(te_pred).clamp(0, 1).detach()

            if self.add_pos:
                o1_pos = refpt_img[..., :2]
                o2_pos = te_pred.unflatten(-1, (-1, 2))
                o1_embeds = self.pos_embed1(o1_pos) + o1_embeds
                o2_embeds = self.pos_embed2(o2_pos) + o2_embeds

            if self.with_lcdv:
                refpt_img_lcpv_m1p1 = refpt_img * 2 - 1
                lc_pv_feat = kwargs.get('lc_pv_feat', None)

                refpt_img_lcpv_feat = F.grid_sample(
                    lc_pv_feat,
                    refpt_img_lcpv_m1p1[..., [0, -1], :2],
                    mode='bilinear'
                )
                refpt_img_lcpv_feat = refpt_img_lcpv_feat.sum(-1)
                refpt_img_lcpv_feat = self.lcdv_fuse(refpt_img_lcpv_feat.permute(0, 2, 1))
                o1_embeds += refpt_img_lcpv_feat

            num_query_o1 = o1_embeds.size(1)
            num_query_o2 = o2_embeds.size(1)
            o1_tensor = o1_embeds.unsqueeze(2).repeat(1, 1, num_query_o2, 1)
            o2_tensor = o2_embeds.unsqueeze(1).repeat(1, num_query_o1, 1, 1)

            relationship_tensor = torch.cat([o1_tensor, o2_tensor], dim=-1)
            relationship_tensor = \
                self.update_relation_feat(
                    o1_feats[lidx], dict(
                        all_lanes_preds=all_lc_preds_list[lidx],
                        all_cls_scores=all_lc_cls_scores_list[lidx]) if all_lc_cls_scores_list is not None else None,
                    o2_feats[lidx], dict(
                        all_bbox_preds=all_te_preds_list[lidx],
                        all_cls_scores=all_te_cls_scores_list[lidx]),
                    relationship_tensor,
                    **kwargs
                )

            relationship_pred = self.classifier(relationship_tensor)

            all_relationship_tensors.append(relationship_tensor)
            all_relation_preds.append(relationship_pred)

        if self.training:
            return all_relation_preds, all_relationship_tensors
        else:
            return all_relation_preds[-1], all_relationship_tensors[-1]

    def loss(self, rel_preds, o1_assign_results, o2_assign_results, gt_adjs, **kwargs):
        all_layer_losses = {}
        for lidx, rel_pred in enumerate(rel_preds):

            losses = self.full_loss(
                rel_preds=rel_pred,
                o1_pos=None,
                o2_pos=None,
                o1_assign_results=[o1_assign_results[-1]],
                o2_assign_results=[o2_assign_results[-1]],
                gt_adjs=gt_adjs,
                **kwargs,
            )
            for k, v in losses.items():
                all_layer_losses[f'{k}_{lidx}'] = v
        return all_layer_losses



@HEADS.register_module()
class CustomTopoLLHead(TopoLLHead, TopoV2HeadMixIn):
    def __init__(self,
                 *args,
                 in_channels_o1=None,
                 in_channels_o2=None,
                 shared_param=False,
                 loss_rel=dict(
                     type='FocalLoss',
                     use_sigmoid=True,
                     gamma=2.0,
                     alpha=0.25),
                 loss_ll_l1_weight=0,
                 add_lane_pred=False,
                 lane_pred_dimension=12,
                 is_detach=False,
                 only_use_septs=False,
                 only_use_xy=False,
                 lane_pos_embed=None,
                 use_espt_diff=False,
                 **kwargs):
        if only_use_septs and lane_pos_embed is None:
            lane_pred_dimension = 2 * 2 if only_use_xy else 2 * 3
        elif lane_pos_embed is not None:
            lane_pred_dimension = lane_pos_embed.get('out_channel', None)
            assert lane_pred_dimension is not None
        super().__init__(
            in_channels_o1=in_channels_o1,
            in_channels_o2=in_channels_o2,
            shared_param=shared_param,
            loss_rel=loss_rel,
            loss_ll_l1_weight=loss_ll_l1_weight,
            add_lane_pred=add_lane_pred,
            lane_pred_dimension=lane_pred_dimension,
            is_detach=is_detach,
        )
        self.init_custom_modules(
            *args, o1_type='lane', o2_type='lane', **kwargs)

        self.only_use_septs = only_use_septs
        if lane_pos_embed is not None:
            self.lane_pos_embed = build_pos_embed(**lane_pos_embed)
        else:
            self.lane_pos_embed = None

        self.only_use_xy = only_use_xy

        self.use_espt_diff = use_espt_diff
        if self.use_espt_diff:
            self.espt_diff_layer = nn.Linear(1, 256)

    def forward(self, o1_feats, o2_feats,
                all_o1_pos, all_o2_pos,
                img_metas=None,
                all_lc_cls_scores_list=None,
                **kwargs):

        layer_idx = [len(o1_feats) - 1]

        all_relation_preds = []
        all_relationship_tensors = []

        for lidx in layer_idx:
            o1_feat = o1_feats[lidx]
            o2_feat = o2_feats[lidx]
            o1_pos = all_o1_pos[lidx]
            o2_pos = all_o2_pos[lidx]

            if self.only_use_septs:
                pt_dim = 2 if self.only_use_xy else 3
                o1_pos = torch.cat(
                    (o1_pos[..., :pt_dim], o1_pos[..., -pt_dim:]), dim=-1)
                o2_pos = torch.cat(
                    (o2_pos[..., :pt_dim], o2_pos[..., -pt_dim:]), dim=-1)

            if self.is_detach:
                o1_feat = o1_feat.detach()
                o2_feat = o2_feat.detach()

            o1_pos = o1_pos.detach()
            o2_pos = o2_pos.detach()

            if self.use_espt_diff:
                pt_dim = 2 if self.only_use_xy else 3
                o1_end_pt = o1_pos[..., -pt_dim:]
                o2_sta_pt = o2_pos[..., :pt_dim]
                o1o2_dist = torch.cdist(o1_end_pt, o2_sta_pt, p=2).unsqueeze(-1)
                o1o2_dist = self.espt_diff_layer(o1o2_dist)

            o1_embeds = self.MLP_o1(o1_feat)
            o2_embeds = self.MLP_o2(o2_feat)

            if self.add_lane_pred:
                if self.lane_pos_embed is not None:
                    o1_pos = self.lane_pos_embed(o1_pos)
                    o2_pos = self.lane_pos_embed(o2_pos)

                o1_embeds = o1_embeds + self.lane_mlp1(o1_pos)
                o2_embeds = o2_embeds + self.lane_mlp2(o2_pos)

            num_query_o1 = o1_embeds.size(1)
            num_query_o2 = o2_embeds.size(1)
            o1_tensor = o1_embeds.unsqueeze(2).repeat(1, 1, num_query_o2, 1)
            o2_tensor = o2_embeds.unsqueeze(1).repeat(1, num_query_o1, 1, 1)

            relationship_tensor = torch.cat([o1_tensor, o2_tensor], dim=-1)

            if self.use_espt_diff:
                relationship_tensor = relationship_tensor + o1o2_dist

            relationship_tensor = \
                self.update_relation_feat(
                    o1_feat, dict(all_lanes_preds=o1_pos, all_cls_scores=all_lc_cls_scores_list[lidx] if all_lc_cls_scores_list is not None else None),
                    o2_feat, dict(all_lanes_preds=o2_pos, all_cls_scores=all_lc_cls_scores_list[lidx] if all_lc_cls_scores_list is not None else None),
                    relationship_tensor,
                    **kwargs
                )

            relationship_pred = self.classifier(relationship_tensor)

            all_relationship_tensors.append(relationship_tensor)
            all_relation_preds.append(relationship_pred)

        if self.training:
            return all_relation_preds, all_relationship_tensors
        else:
            return all_relation_preds[-1], all_relationship_tensors[-1]

    def loss(self, rel_preds, o1_pos, o2_pos, o1_assign_results, o2_assign_results, gt_adjs, **kwargs):
        all_layer_losses = {}
        for lidx, rel_pred in enumerate(rel_preds):

            losses = self.full_loss(
                rel_preds=rel_pred,
                o1_pos=[o1_pos[lidx]],
                o2_pos=[o2_pos[lidx]],
                o1_assign_results=[o1_assign_results[lidx]],
                o2_assign_results=[o2_assign_results[lidx]],
                gt_adjs=gt_adjs,
                **kwargs,
            )
            for k, v in losses.items():
                all_layer_losses[f'{k}_{lidx}'] = v
        return all_layer_losses

    def loss_ll_l1(
        self,
        o1_pos,
        o2_pos,
        xs_new,
        ys_new,
        targets
    ):

        o1_pos = o1_pos[-1]
        o2_pos = o2_pos[-1]

        batch_size = o1_pos.shape[0]
        all_preds = []
        for bidx in range(batch_size):

            o1 = o1_pos[bidx].clone()
            o2 = o2_pos[bidx].clone()

            o1 = self.control_points_to_lane_points(o1)
            o2 = self.control_points_to_lane_points(o2)

            o1 = o1[..., -3:].unsqueeze(1).repeat(1, o1.size(0), 1)
            o2 = o2[..., :3].unsqueeze(0).repeat(o2.size(0), 1, 1)

            xnew = xs_new[bidx]
            ynew = ys_new[bidx]
            pred = torch.abs((o1 - o2)).mean(-1)[xnew][:, ynew]
            all_preds.append(pred.flatten())

        loss_dense = (torch.cat(all_preds, dim=0) * targets).mean()
        loss_dense = self.loss_ll_l1_weight * loss_dense

        return loss_dense
