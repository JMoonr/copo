import torch
import torch.nn as nn
from einops import rearrange, einsum
import numpy as np

from mmdet3d.models import DETECTORS, build_head
from mmdet3d.models.detectors import MVXTwoStageDetector

import torch.nn.functional as F
from mmcv.runner import force_fp32, auto_fp16

from projects.topomlp.models.utils.grid_mask import GridMask

from .bevformer_constructer import BEVFormerConstructer
from .relation_head import CustomTopoLLHead, CustomTopoLTHead

from .te_adapter import MSAdapter



@DETECTORS.register_module()
class TopoDV(MVXTwoStageDetector):
    def __init__(self,
                 use_grid_mask=False,
                 bev_constructor=None,
                 lc_head=None,
                 lclc_head=None,
                 te_head=None,
                 lcte_head=None,
                 te_feat_adapter=None,
                 **kwargs):

        super().__init__(**kwargs)

        self.bev_constructor = BEVFormerConstructer(**bev_constructor)
        self.lc_head = build_head(lc_head)
        self.te_head = build_head(te_head)
        self.lclc_head = build_head(lclc_head)
        self.lcte_head = build_head(lcte_head)

        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.8, mode=1, prob=0.7)
        self.use_grid_mask = use_grid_mask

        assert te_feat_adapter is not None
        self.te_feat_adapter = MSAdapter(**te_feat_adapter)

    @auto_fp16(apply_to=('img'), out_fp32=True)
    def extract_img_feat(self, img):
        """Extract features of images."""
        B, N, C, imH, imW = img.shape
        img = img.view(B * N, C, imH, imW)
        if self.use_grid_mask:
            img = self.grid_mask(img)
        x = self.img_backbone(img)
        if self.with_img_neck:
            x = self.img_neck(x)
        else:
            x = x[0]
        return x

    @force_fp32(apply_to=('img'))
    def simple_forward(self, img, img_metas, gt_lc_bev_idx_label=None, **kwargs):

        B, N, C, imH, imW = img.shape
        img_feats = self.extract_img_feat(img)

        bev_feats = self.bev_constructor(img_feats, img_metas, None)

        # Extract front-view features from shared backbone output
        x = img_feats[2]
        _, output_dim, ouput_H, output_W = x.shape
        x = x.view(B, N, output_dim, ouput_H, output_W)
        pv_feat = []
        for img_feat in img_feats:
            _, output_dim, ouput_H, output_W = img_feat.shape
            img_feat = img_feat.view(B, N, output_dim, ouput_H, output_W)
            pv_feat.append(img_feat[:, 0, ...])

        # Apply TE feature adapter and fuse (add) with original pv features
        te_pv_feat = self.te_feat_adapter(pv_feat)
        pv_feat = [a + b for a, b in zip(te_pv_feat, pv_feat)]

        # lc
        lc_img_metas = [{
            'batch_input_shape': (x.shape[-2], x.shape[-1]),
            'img_shape': img_metas[bidx]['img_shape'],
            'scale_factor': None,  # dummy
            'lidar2img': img_metas[bidx]['lidar2img'],
        } for bidx in range(B)]

        all_lc_cls_scores_list, all_lc_preds_list, lc_outs_dec_list,\
         all_lc_cls_scores_one2many_list, all_lc_preds_one2many_list, lc_outs_dec_one2many_list, sparse_output, all_lc_attrs_o2o, all_lc_attrs_o2m, inter_lclc_pred = self.lc_head(
            [rearrange(bev_feats, 'b (h w) c -> b c h w',
                       h=self.bev_constructor.bev_h, w=self.bev_constructor.bev_w)],
            lc_img_metas,
            gt_idx_label=gt_lc_bev_idx_label,
            pv_feat=pv_feat,
            img_feats=img_feats,
            lclc_head=self.lclc_head,
        )

        # te
        te_img_metas = [{
            'batch_input_shape': (img_metas[b]['pad_shape'][0][0], img_metas[b]['pad_shape'][0][1]),
            'img_shape': (img_metas[b]['img_shape'][0][0], img_metas[b]['img_shape'][0][1], None),
            'scale_factor': img_metas[b]['scale_factor'],
            'te_yolov8': img_metas[b]['te_yolov8'],
            'lidar2img': img_metas[b]['lidar2img'][0],
        } for b in range(B)]

        all_te_cls_scores_list, all_te_preds_list, te_outs_dec_list, te_inter_depths, te_enc_outputs_class, te_enc_outputs_coord = self.te_head(
            pv_feat, te_img_metas,
            transformer_kwargs={},
            **kwargs
        )

        # topology_lclc
        all_lclc_preds_list = self.lclc_head(
            lc_outs_dec_list,
            lc_outs_dec_list,
            all_lc_preds_list,
            all_lc_preds_list,
            all_lc_cls_scores_list=all_lc_attrs_o2o,
        )
        if isinstance(self.lclc_head, CustomTopoLLHead):
            all_lclc_preds_list, lclc_edge_feat = all_lclc_preds_list

        # topology_lcte
        all_lcte_preds_list = self.lcte_head(
            lc_outs_dec_list,
            te_outs_dec_list,
            img_metas,
            all_lc_preds_list=all_lc_preds_list,
            all_te_preds_list=all_te_preds_list,
            all_lc_cls_scores_list=all_lc_attrs_o2o,
            all_te_cls_scores_list=all_te_cls_scores_list,
            lc_pv_feat=rearrange(img_feats[0], '(b n) c h w -> b n c h w', b=B)[:, 0]
        )
        if isinstance(self.lcte_head, CustomTopoLTHead):
            all_lcte_preds_list, lcte_edge_feat = all_lcte_preds_list

        output_dict = {
            'all_lc_cls_scores_list': all_lc_cls_scores_list,
            'all_lc_preds_list': all_lc_preds_list,
            'lc_img_metas': lc_img_metas,
            'all_te_cls_scores_list': all_te_cls_scores_list,
            'all_te_preds_list': all_te_preds_list,
            'te_img_metas': te_img_metas,
            'all_lclc_preds_list': all_lclc_preds_list,
            'all_lcte_preds_list': all_lcte_preds_list,
            'all_lc_cls_scores_one2many_list': all_lc_cls_scores_one2many_list,
            'all_lc_preds_one2many_list': all_lc_preds_one2many_list,
            'lc_outs_dec_one2many_list': lc_outs_dec_one2many_list,
            'sparse_output': sparse_output,
            'te_inter_depths': te_inter_depths,

            'all_lc_attrs_o2o': all_lc_attrs_o2o,
            'all_lc_attrs_o2m': all_lc_attrs_o2m,
            'te_enc_outputs_class': te_enc_outputs_class,
            'te_enc_outputs_coord': te_enc_outputs_coord,
            'inter_lclc_pred': inter_lclc_pred
        }

        return output_dict

    def forward_train(self,
                      img,
                      img_metas,
                      gt_lc=None,
                      gt_lc_labels=None,
                      gt_lc_attrs=None,
                      gt_te=None,
                      gt_te_labels=None,
                      gt_topology_lclc=None,
                      gt_topology_lcte=None,
                      gt_lc_bev_idx_label=None,
                      **kwargs):

        outs = self.simple_forward(img, img_metas, gt_lc_bev_idx_label=gt_lc_bev_idx_label,
        gt_bboxes_list=gt_te,
        gt_labels_list=gt_te_labels
        )

        losses = dict()

        sparse_output = outs['sparse_output']
        for k, v in sparse_output.items():
            if 'loss' in k:
                losses[k] = v

        o2o_match_result = o2m_match_result = None

        # lc
        lc_loss_dict, lc_assign_results = self.lc_head.loss(
            outs['all_lc_cls_scores_list'],
            outs['all_lc_preds_list'],
            outs['all_lc_cls_scores_one2many_list'],
            outs['all_lc_preds_one2many_list'],
            outs['all_lc_attrs_o2o'],
            outs['all_lc_attrs_o2m'],
            gt_lc,
            gt_lc_labels,
            gt_lc_attrs,
            outs['lc_img_metas'],
            o2o_match_result=o2o_match_result,
            o2m_match_result=o2m_match_result,
        )
        losses.update({
            f'lc_{key}': val for key, val in lc_loss_dict.items()
        })

        # te
        te_loss_dict, te_assign_results = self.te_head.loss(
            outs['all_te_cls_scores_list'],
            outs['all_te_preds_list'],
            gt_te,
            gt_te_labels,
            outs['te_img_metas'],
            te_inter_depths=None,
            fv_depth_map=None,
            enc_cls_scores=outs['te_enc_outputs_class'],
            enc_bbox_preds=outs['te_enc_outputs_coord'],
        )
        losses.update({
            f'te_{key}': val for key, val in te_loss_dict.items()
        })

        # topology_lclc
        topology_lclc_loss_dict = self.lclc_head.loss(
            outs['all_lclc_preds_list'],
            outs['all_lc_preds_list'],
            outs['all_lc_preds_list'],
            lc_assign_results,
            lc_assign_results,
            gt_topology_lclc,
        )
        losses.update({
            f'topology_lclc_{key}': val for key, val in topology_lclc_loss_dict.items()
        })

        # topology_lcte
        topology_lcte_loss_dict = self.lcte_head.loss(
            outs['all_lcte_preds_list'],
            lc_assign_results,
            te_assign_results,
            gt_topology_lcte,
        )
        losses.update({
            f'topology_lcte_{key}': val for key, val in topology_lcte_loss_dict.items()
        })

        return losses

    def forward_test(self, img, img_metas, **kwargs):

        outs = self.simple_forward(img, img_metas)

        index_lc = torch.sigmoid(outs['all_lc_cls_scores_list'][-1]) > 0.0
        index_lc = index_lc.squeeze()
        outs['all_lc_cls_scores_list'] = outs['all_lc_cls_scores_list'][:, :, index_lc, :]
        outs['all_lc_preds_list'] = outs['all_lc_preds_list'][:, :, index_lc, :]
        outs['all_lclc_preds_list'] = outs['all_lclc_preds_list'][:, index_lc][:,:,index_lc]
        outs['all_lcte_preds_list'] = outs['all_lcte_preds_list'][:, index_lc]

        pred_lc = self.lc_head.get_bboxes(
            outs['all_lc_cls_scores_list'],
            outs['all_lc_preds_list'],
            outs['lc_img_metas'],
        )
        pred_te = self.te_head.get_bboxes(
            outs['all_te_cls_scores_list'],
            outs['all_te_preds_list'],
            outs['te_img_metas'],
            rescale=True,
        )

        pred_topology_lclc = self.lclc_head.get_topology(outs['all_lclc_preds_list'])

        pred_topology_lcte = self.lcte_head.get_topology(outs['all_lcte_preds_list'])

        assert len(pred_lc) == len(pred_te) == 1, \
            'evaluation implemented for bs=1'
        return [{
            'pred_lc': pred_lc[0],
            'pred_te': pred_te[0],
            'pred_topology_lclc': pred_topology_lclc[0],
            'pred_topology_lcte': pred_topology_lcte[0],
        }]
