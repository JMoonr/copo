import numpy as np

from mmdet.datasets import PIPELINES


@PIPELINES.register_module()
class AggregateLaneAttrs:
    def __init__(self, num_te_classes=13, add_extra_lc=False):
        self.num_te_classes = num_te_classes
        self.add_extra_lc = add_extra_lc
        self.num_attrs = self.num_te_classes + int(add_extra_lc)

    def __call__(self, results):
        gt_topology_lcte = results['gt_topology_lcte']
        gt_te_labels = results['gt_te_labels']

        gt_lc_attrs = []
        for i in range(gt_topology_lcte.shape[0]):
            cls_idx = gt_te_labels[gt_topology_lcte[i] > 0]
            cls_onehot = np.zeros(self.num_attrs, dtype=np.int32)
            cls_onehot[cls_idx] = 1

            if self.add_extra_lc and cls_onehot.sum() == 0:
                cls_onehot[-1] = 1

            gt_lc_attrs.append(cls_onehot)

        results['gt_lc_attrs'] = np.stack(gt_lc_attrs)
        return results
