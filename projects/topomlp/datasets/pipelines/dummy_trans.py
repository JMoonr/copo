import copy

import numpy as np
from numpy import random
from math import factorial
import torch
from PIL import Image


import mmcv
from mmdet.datasets import PIPELINES
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.pipelines import to_tensor
import cv2


@PIPELINES.register_module()
class DumCustomDefaultFormatBundle(object):
    def __init__(self):
        pass

    def __call__(self, results):
        if 'gt_lc' in results:
            results['gt_lc'] = DC(to_tensor(results['gt_lc']))
        if 'gt_lc_labels' in results:
            results['gt_lc_labels'] = DC(to_tensor(results['gt_lc_labels']))
        if 'gt_te' in results:
            results['gt_te'] = DC(to_tensor(results['gt_te']))
        if 'gt_te_labels' in results:
            results['gt_te_labels'] = DC(to_tensor(results['gt_te_labels']))
        if 'gt_topology_lclc' in results:
            results['gt_topology_lclc'] = DC(to_tensor(results['gt_topology_lclc']))
        if 'gt_topology_lcte' in results:
            results['gt_topology_lcte'] = DC(to_tensor(results['gt_topology_lcte']))
        
        if 'fv_depth_map' in results:
            results['fv_depth_map'] = DC(to_tensor(results['fv_depth_map']))
        if 'gt_lc_attrs' in results:
            results['gt_lc_attrs'] = DC(to_tensor(results['gt_lc_attrs']))
        return results

        
        


@PIPELINES.register_module()
class DummyResizeMultiview3D(object):
    def __init__(self,
                img_scale=None,
                multiscale_mode='range',
                ratio_range=None,
                keep_ratio=True,
                bbox_clip_border=True,
                backend='cv2',
                override=False):
        if img_scale is None:
            self.img_scale = None
        else:
            if isinstance(img_scale, list):
                self.img_scale = img_scale
            else:
                self.img_scale = [img_scale]
            assert mmcv.is_list_of(self.img_scale, tuple)

        if ratio_range is not None:
            # mode 1: given a scale and a range of image ratio
            assert len(self.img_scale) == 1
        else:
            # mode 2: given multiple scales or a range of scales
            assert multiscale_mode in ['value', 'range']

        self.backend = backend
        self.multiscale_mode = multiscale_mode
        self.ratio_range = ratio_range
        self.keep_ratio = keep_ratio
        # TODO: refactor the override option in Resize
        self.override = override
        self.bbox_clip_border = bbox_clip_border

    @staticmethod
    def random_select(img_scales):
        """Randomly select an img_scale from given candidates.
        Args:
            img_scales (list[tuple]): Images scales for selection.
        Returns:
            (tuple, int): Returns a tuple ``(img_scale, scale_dix)``, \
                where ``img_scale`` is the selected image scale and \
                ``scale_idx`` is the selected index in the given candidates.
        """

        assert mmcv.is_list_of(img_scales, tuple)
        scale_idx = np.random.randint(len(img_scales))
        img_scale = img_scales[scale_idx]
        return img_scale, scale_idx

    @staticmethod
    def random_sample(img_scales):
        """Randomly sample an img_scale when ``multiscale_mode=='range'``.
        Args:
            img_scales (list[tuple]): Images scale range for sampling.
                There must be two tuples in img_scales, which specify the lower
                and upper bound of image scales.
        Returns:
            (tuple, None): Returns a tuple ``(img_scale, None)``, where \
                ``img_scale`` is sampled scale and None is just a placeholder \
                to be consistent with :func:`random_select`.
        """

        # assert mmcv.is_list_of(img_scales, tuple) and len(img_scales) == 2
        assert mmcv.is_list_of(img_scales, tuple)
        img_scale_long = [max(s) for s in img_scales]
        img_scale_short = [min(s) for s in img_scales]
        long_edge = np.random.randint(
            min(img_scale_long),
            max(img_scale_long) + 1)
        short_edge = np.random.randint(
            min(img_scale_short),
            max(img_scale_short) + 1)
        img_scale = (long_edge, short_edge)
        return img_scale, None

    @staticmethod
    def random_sample_ratio(img_scale, ratio_range):
        """Randomly sample an img_scale when ``ratio_range`` is specified.
        A ratio will be randomly sampled from the range specified by
        ``ratio_range``. Then it would be multiplied with ``img_scale`` to
        generate sampled scale.
        Args:
            img_scale (tuple): Images scale base to multiply with ratio.
            ratio_range (tuple[float]): The minimum and maximum ratio to scale
                the ``img_scale``.
        Returns:
            (tuple, None): Returns a tuple ``(scale, None)``, where \
                ``scale`` is sampled ratio multiplied with ``img_scale`` and \
                None is just a placeholder to be consistent with \
                :func:`random_select`.
        """

        assert isinstance(img_scale, tuple) and len(img_scale) == 2
        min_ratio, max_ratio = ratio_range
        assert min_ratio <= max_ratio
        ratio = np.random.random_sample() * (max_ratio - min_ratio) + min_ratio
        scale = int(img_scale[0] * ratio), int(img_scale[1] * ratio)
        return scale, None

    def _random_scale(self, results):
        """Randomly sample an img_scale according to ``ratio_range`` and
        ``multiscale_mode``.
        If ``ratio_range`` is specified, a ratio will be sampled and be
        multiplied with ``img_scale``.
        If multiple scales are specified by ``img_scale``, a scale will be
        sampled according to ``multiscale_mode``.
        Otherwise, single scale will be used.
        Args:
            results (dict): Result dict from :obj:`dataset`.
        Returns:
            dict: Two new keys 'scale` and 'scale_idx` are added into \
                ``results``, which would be used by subsequent pipelines.
        """

        if self.ratio_range is not None:
            scale, scale_idx = self.random_sample_ratio(
                self.img_scale[0], self.ratio_range)
        elif len(self.img_scale) == 1:
            scale, scale_idx = self.img_scale[0], 0
        elif self.multiscale_mode == 'range':
            scale, scale_idx = self.random_sample(self.img_scale)
        elif self.multiscale_mode == 'value':
            scale, scale_idx = self.random_select(self.img_scale)
        else:
            raise NotImplementedError

        results['scale'] = scale
        results['scale_idx'] = scale_idx

    def _resize_img(self, results):
        """Resize images with ``results['scale']``."""
        # results['scale'] = (1280, 720)
        img_shapes = []
        pad_shapes = []
        scale_factors = []
        keep_ratios = []
        # import ipdb;ipdb.set_trace()

        def process():
            img, w_scale, h_scale = mmcv.imresize(
                results['img'][0],
                results['scale'],
                return_scale=True,
                backend=self.backend)
            
            scale_factor = np.array(
                [w_scale, h_scale, w_scale, h_scale],
                dtype=np.float32)
            return img, scale_factor
        
        img, scale_factor = process()

        results['img'] = [img for _ in range(len(results['img']))]
        img_shapes = [img.shape for _ in range(len(results['img']))]
        pad_shapes = [img.shape for _ in range(len(results['img']))]
           
        scale_factors = [scale_factor for _ in range(len(results['img']))]
           
        if 'gt_te' in results:
            results['gt_te'] = results['gt_te'] * scale_factors[0]
        if 'scale_factor' in results.keys():
            results['scale_factor'] = results['scale_factor'] * scale_factors[0]
        else:
            results['scale_factor'] = scale_factors[0]
        results['img_shape'] = img_shapes
        results['pad_shape'] = pad_shapes
        # results['scale_factor'] = scale_factors[0]
        # results['keep_ratio'] = keep_ratios

        

    def __call__(self, results):
        """Call function to resize images, bounding boxes, masks, semantic
        segmentation map.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Resized results, 'img_shape', 'pad_shape', 'scale_factor', \
                'keep_ratio' keys are added into result dict.
        """
        if 'scale' not in results:
            self._random_scale(results)
        else:
            if not self.override:
                assert 'scale_factor' not in results, (
                    'scale and scale_factor cannot be both set.')
            else:
                results.pop('scale')
                # if 'scale_factor' in results:
                #     results.pop('scale_factor')
                self._random_scale(results)

        self._resize_img(results)

        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(img_scale={self.img_scale}, '
        repr_str += f'multiscale_mode={self.multiscale_mode}, '
        repr_str += f'ratio_range={self.ratio_range}, '
        repr_str += f'keep_ratio={self.keep_ratio}, '
        return repr_str

