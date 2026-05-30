import torch
import torch.nn as nn

from mmdet.models.builder import LOSSES
from mmdet.models.losses.utils import weight_reduce_loss
from mmdet.models.losses.focal_loss import *

from .misc import bezier_curve_sample, bezier_length_pytorch, control_points_to_lane_points


class SampleBezierLossBase(nn.Module):
    def __init__(
        self,
        reduction='mean',
        loss_weight=1.0,
        num_samples=11,
        length_method='polyline',
        length_sample_points=None,
        length_constraint_weight=0.,
        endpoint_constraint_weight=0.
    ):
        super().__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.num_samples = num_samples

        if length_sample_points is None:
            length_sample_points = num_samples
        self.length_sample_points = length_sample_points
        self.length_method = length_method
        self.length_constraint_weight = length_constraint_weight
        self.endpoint_constraint_weight = endpoint_constraint_weight

    def sample_points(self, control_point):
        if control_point.shape[-1] != 3:
            control_point = control_point.unflatten(-1, (-1, 3))
        return bezier_curve_sample(control_point, self.num_samples)

    def _length_constraint(self, pred, target):
        pred_length = torch.norm(pred[:, 1:] - pred[:, :-1], dim=-1)
        target_length = torch.norm(target[:, 1:] - target[:, :-1], dim=-1)
        return torch.abs(pred_length.sum(-1) - target_length.sum(-1))

    def _endpoint_constraint(self, pred, target):
        pred_start = pred[:, 0]
        pred_end = pred[:, -1]
        target_start = target[:, 0]
        target_end = target[:, -1]
        return torch.norm(pred_start - target_start, dim=-1, p=self.p) \
             + torch.norm(pred_end - target_end, dim=-1, p=self.p)

    def align_weight_shape(self, weight, pred):
        if weight.shape[-1] != pred.shape[-1]:
            weight = weight.mean(-1).unsqueeze(-1).repeat(1, pred.shape[-1])
        return weight

    def forward(self, pred, target, weight=None, avg_factor=None):
        loss, sampled_pred, sampled_target = self._forward(
            pred, target, weight, avg_factor)

        if self.length_constraint_weight > 0:
            if self.length_method == 'polyline':
                length_loss = weight_reduce_loss(
                    self._length_constraint(sampled_pred, sampled_target),
                    weight.mean(1),
                    reduction=self.reduction,
                    avg_factor=avg_factor)
            elif self.length_method == 'bezier':
                pred_length = bezier_length_pytorch(
                    *torch.split(pred.unflatten(-1, (-1, 3)), 1, dim=1),
                    num_points=self.num_samples)
                gt_length = bezier_length_pytorch(
                    *torch.split(target.unflatten(-1, (-1, 3)), 1, dim=1),
                    num_points=self.num_samples)
                length_loss = torch.abs(pred_length - gt_length)
                length_loss = weight_reduce_loss(
                    length_loss,
                    weight.mean(1),
                    reduction=self.reduction,
                    avg_factor=avg_factor)
            else:
                raise ValueError(f"Invalid length method: {self.length_method}")
            loss += length_loss * self.length_constraint_weight

        if self.endpoint_constraint_weight > 0:
            endpoint_loss = weight_reduce_loss(
                self._endpoint_constraint(sampled_pred, sampled_target),
                weight.mean(1),
                reduction=self.reduction,
                avg_factor=avg_factor)
            loss += endpoint_loss * self.endpoint_constraint_weight
        return loss



@LOSSES.register_module()
class SampleBezierL1Loss(SampleBezierLossBase):
    def __init__(self, p=1, **kwargs):
        super().__init__(**kwargs)
        self.p = p

    def _forward(self, pred, target, weight=None, avg_factor=None):
        pred = self.sample_points(pred)
        target = self.sample_points(target)

        loss = torch.abs(pred - target).flatten(1)
        weight = self.align_weight_shape(weight, loss)
        loss = weight_reduce_loss(loss, weight, reduction=self.reduction, avg_factor=avg_factor)
        return loss * self.loss_weight, pred, target


@LOSSES.register_module()
class SampleBezierChamferLoss(SampleBezierLossBase):
    def __init__(
        self,
        p=2,
        mean_bidirect=False,
        with_sqr_dist=False,
        **kwargs):
        super().__init__(**kwargs)
        self.p = p
        self.mean_bidirect = mean_bidirect
        self.with_sqr_dist = with_sqr_dist

    def chamfer_loss(self, pred, target):
        # pred: (B, N, 3), target: (B, M, 3)
        B, N, _ = pred.shape
        M = target.shape[1]

        # Expand and compute pairwise squared distances
        pred_expanded = pred.unsqueeze(2).expand(B, N, M, 3)  # (B, N, M, 3)
        target_expanded = target.unsqueeze(1).expand(B, N, M, 3)  # (B, N, M, 3)
        
        if self.with_sqr_dist:
            dist_matrix = torch.norm(pred_expanded - target_expanded, dim=-1, p=2) ** 2
        else:
            dist_matrix = torch.norm(pred_expanded - target_expanded, dim=-1, p=self.p)  # (B, N, M)

        # Chamfer Loss: sum of nearest distances from both sides
        dist_pred_to_target, _ = torch.min(dist_matrix, dim=2)  # (B, N)
        dist_target_to_pred, _ = torch.min(dist_matrix, dim=1)  # (B, M)

        dist_pred_to_target = dist_pred_to_target.mean(-1, keepdim=True)
        dist_target_to_pred = dist_target_to_pred.mean(-1, keepdim=True)
        
        if self.mean_bidirect:
            return (dist_pred_to_target + dist_target_to_pred) * 0.5
        else:
            return dist_pred_to_target + dist_target_to_pred

    def _forward(self, pred, target, weight=None, avg_factor=None):
        # Sample points from predicted and target Bezier curves
        pred = self.sample_points(pred)
        target = self.sample_points(target)

        # Compute Chamfer Loss
        loss = self.chamfer_loss(pred, target)
        
        weight = self.align_weight_shape(weight, loss)
        # norm w.r.t. the num of positive predictions.
        loss = weight_reduce_loss(loss, weight, reduction=self.reduction, avg_factor=avg_factor)

        # # Apply reduction (mean or sum)
        # if self.reduction == 'mean':
        #     loss = loss.mean()
        # elif self.reduction == 'sum':
        #     loss = loss.sum()
        # else:
        #     raise ValueError(f"Invalid reduction: {self.reduction}")
        return loss * self.loss_weight, pred, target


@LOSSES.register_module()
class SampleBezierChamferMixLoss(SampleBezierChamferLoss):
    def __init__(
        self,
        *args,
        pts_l1_weight=1.,
        chamfer_weight=0.01,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.pts_l1_weight = pts_l1_weight
        self.chamfer_weight = chamfer_weight

    # def _geo_loss(self, pred, target):
    #     pass

    def _forward(self, pred, target, weight=None, avg_factor=None):
        pred = self.sample_points(pred)
        target = self.sample_points(target)
        # Compute Chamfer Loss
        loss = self.chamfer_loss(pred, target)

        weight = self.align_weight_shape(weight, loss)
        loss = weight_reduce_loss(loss, weight, reduction=self.reduction, avg_factor=avg_factor)

        if self.pts_l1_weight > 0:
            l1_loss = torch.abs(pred - target).mean(-2)
            weight = self.align_weight_shape(weight, l1_loss)
            l1_loss = weight_reduce_loss(l1_loss, weight, reduction=self.reduction, avg_factor=avg_factor)
        else:
            l1_loss = 0.
        # return loss * self.loss_weight + l1_loss * self.pts_l1_weight, pred, target
        return loss * self.chamfer_weight + l1_loss * self.pts_l1_weight, pred, target



import torch
import torch.nn.functional as F

from mmdet.core.bbox.iou_calculators import bbox_overlaps
from mmdet.core.bbox.transforms import bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh
from mmdet.core.bbox.match_costs.builder import MATCH_COST



class SampleBezierCostBase(object):
    def __init__(self, num_samples=11, weight=1.,
                 length_method='polyline',
                 length_constraint_weight=0.,
                 endpoint_constraint_weight=0.):
        super().__init__()
        self.num_samples = num_samples
        self.weight = weight
        self.length_method = length_method

        self.length_constraint_weight = length_constraint_weight
        self.endpoint_constraint_weight = endpoint_constraint_weight

    def sample_points(self, control_point):
        if control_point.shape[-1] != 3:
            control_point = control_point.unflatten(-1, (-1, 3))
        return bezier_curve_sample(control_point, self.num_samples)

    def _length_constraint(self, pred, target):
        pred_length = torch.norm(pred[:, 1:] - pred[:, :-1], dim=-1)
        target_length = torch.norm(target[:, 1:] - target[:, :-1], dim=-1)
        return torch.abs(pred_length[:, None] / target_length[None] - 1).sum(dim=-1)

    def _endpoint_constraint(self, pred, target):
        pred_start = pred[:, None, 0]
        pred_end = pred[:, None, -1]
        target_start = target[None, :, 0]
        target_end = target[None, :, -1]
        return torch.norm(pred_start - target_start, dim=-1, p=self.p).mean() \
             + torch.norm(pred_end - target_end, dim=-1, p=self.p)

    def __call__(self, bezier_pred, gt_bezier):
        cost, sampled_pred, sampled_gt = self._cost(bezier_pred, gt_bezier)

        if self.length_constraint_weight > 0:
            if self.length_method == 'polyline':
                length_cost = self._length_constraint(sampled_pred, sampled_gt)
            elif self.length_method == 'bezier':
                pred_length = bezier_length_pytorch(
                    *torch.split(bezier_pred.unflatten(-1, (-1, 3)), 1, dim=1),
                    num_points=self.num_samples)
                gt_length = bezier_length_pytorch(
                    *torch.split(gt_bezier.unflatten(-1, (-1, 3)), 1, dim=1),
                    num_points=self.num_samples)
                length_cost = torch.abs(pred_length[:, None] - gt_length[None, :])
            else:
                raise ValueError(f'length_method: {self.length_method} not supported.')
            cost += length_cost * self.length_constraint_weight

        if self.endpoint_constraint_weight > 0:
            endpoint_cost = self._endpoint_constraint(sampled_pred, sampled_gt)
            cost += endpoint_cost * self.endpoint_constraint_weight

        return cost


@MATCH_COST.register_module()
class SampleBezierL1Cost(SampleBezierCostBase):
    def __init__(self, **kwargs):     
        super().__init__(**kwargs)
        self.p = 1

    def _cost(self, bezier_pred, gt_bezier):
        pred_points = self.sample_points(bezier_pred).flatten(1)
        gt_points = self.sample_points(gt_bezier).flatten(1)
        # l1_cost = torch.abs(pred_points[:, None] - gt_points[None])
        # l1_cost = l1_cost.mean(-1)
        # cdist use sum
        l1_cost = torch.cdist(pred_points, gt_points, p=1)
        return l1_cost * self.weight, pred_points, gt_points


@MATCH_COST.register_module()
class SampleBezierChamferCost(SampleBezierCostBase):
    def __init__(
        self,
        p=2,
        mean_bidirect=False,
        with_sqr_dist=False,
        **kwargs):
        super().__init__(**kwargs)
        self.p = p
        self.mean_bidirect = mean_bidirect
        self.with_sqr_dist = with_sqr_dist

    def chamfer_distance(self, pred, target):
        n, k, _ = pred.shape
        m = target.shape[0]
        pred_expanded = pred.unsqueeze(1).unsqueeze(-2).expand(n, m, k, k, 3)
        target_expanded = target.unsqueeze(0).unsqueeze(-2).expand(n, m, k, k, 3)

        if self.with_sqr_dist:
            dist_matrix = torch.norm(pred_expanded - target_expanded, dim=-1, p=2) ** 2
        else:
            dist_matrix = torch.norm(pred_expanded - target_expanded, dim=-1, p=self.p)

        dist_pred_to_target, _ = torch.min(dist_matrix, dim=3)
        dist_target_to_pred, _ = torch.min(dist_matrix, dim=2)

        dist_pred_to_target = dist_pred_to_target.mean(-1)
        dist_target_to_pred = dist_target_to_pred.mean(-1)
        
        if self.mean_bidirect:
            return (dist_pred_to_target + dist_target_to_pred) * 0.5
        else:
            return dist_pred_to_target + dist_target_to_pred

    def _cost(self, bezier_pred, gt_bezier):
        pred_points = self.sample_points(bezier_pred)
        gt_points = self.sample_points(gt_bezier)

        chamfer_cost = self.chamfer_distance(pred_points, gt_points)
        return chamfer_cost * self.weight, pred_points, gt_points


@MATCH_COST.register_module()
class SampleBezierChamferMixCost(SampleBezierChamferCost):
    def __init__(
        self,
        *args,
        pts_l1_weight=1.,
        chamfer_weight=0.01,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.pts_l1_weight = pts_l1_weight
        self.chamfer_weight = chamfer_weight

    def _cost(self, bezier_pred, gt_bezier):

        pred_points = self.sample_points(bezier_pred)
        gt_points = self.sample_points(gt_bezier)

        chamfer_cost = self.chamfer_distance(pred_points, gt_points)
        
        if self.pts_l1_weight > 0:
            l1_cost = torch.abs(pred_points[:, None] - gt_points[None]).sum(-1).mean(-1)
        else:
            l1_cost = 0.

        # return chamfer_cost * self.weight + l1_cost * self.pts_l1_weight, pred_points, gt_points
        return chamfer_cost * self.chamfer_weight + l1_cost * self.pts_l1_weight, pred_points, gt_points


@LOSSES.register_module()
class CustomFocalLoss(nn.Module):
    # Modify to support onehot target

    def __init__(self,
                 use_sigmoid=True,
                 gamma=2.0,
                 alpha=0.25,
                 reduction='mean',
                 loss_weight=1.0,
                 activated=False):
        """`Focal Loss <https://arxiv.org/abs/1708.02002>`_

        Args:
            use_sigmoid (bool, optional): Whether to the prediction is
                used for sigmoid or softmax. Defaults to True.
            gamma (float, optional): The gamma for calculating the modulating
                factor. Defaults to 2.0.
            alpha (float, optional): A balanced form for Focal Loss.
                Defaults to 0.25.
            reduction (str, optional): The method used to reduce the loss into
                a scalar. Defaults to 'mean'. Options are "none", "mean" and
                "sum".
            loss_weight (float, optional): Weight of loss. Defaults to 1.0.
            activated (bool, optional): Whether the input is activated.
                If True, it means the input has been activated and can be
                treated as probabilities. Else, it should be treated as logits.
                Defaults to False.
        """
        super().__init__()
        assert use_sigmoid is True, 'Only sigmoid focal loss supported now.'
        self.use_sigmoid = use_sigmoid
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.activated = activated

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None):
        """Forward function.

        Args:
            pred (torch.Tensor): The prediction.
            target (torch.Tensor): The learning label of the prediction.
            weight (torch.Tensor, optional): The weight of loss for each
                prediction. Defaults to None.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            reduction_override (str, optional): The reduction method used to
                override the original reduction method of the loss.
                Options are "none", "mean" and "sum".

        Returns:
            torch.Tensor: The calculated loss
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if self.use_sigmoid:
            if self.activated:
                calculate_loss_func = py_focal_loss_with_prob
            else:
                if torch.cuda.is_available() and pred.is_cuda and target.ndim == 1:
                    calculate_loss_func = sigmoid_focal_loss
                else:
                    num_classes = pred.size(1)
                    if target.ndim != pred.ndim:
                        target = F.one_hot(target, num_classes=num_classes + 1)
                        target = target[:, :num_classes]
                    calculate_loss_func = py_sigmoid_focal_loss

            loss_cls = self.loss_weight * calculate_loss_func(
                pred,
                target,
                weight,
                gamma=self.gamma,
                alpha=self.alpha,
                reduction=reduction,
                avg_factor=avg_factor)

        else:
            raise NotImplementedError
        return loss_cls


