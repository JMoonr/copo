import numpy as np

def filter_abnormal_bboxes(bboxes):

    if len(bboxes) == 0:
        return np.array([])
    
    invalid_width = bboxes[:, 2] - bboxes[:, 0] < 0
    invalid_height = bboxes[:, 3] - bboxes[:, 1] < 0

    invalid_mask = np.logical_or(invalid_width, invalid_height)
    valid_mask = ~invalid_mask

    return valid_mask


def filter_duplicated_bboxes(bboxes, threshold_cxy=2, threshold_wh=2):
    if len(bboxes) == 0:
        return np.array([])

    centers = (bboxes[:, :2] + bboxes[:, 2:]) / 2

    c_diffs = np.linalg.norm(centers[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=-1)

    w = bboxes[:, 2] - bboxes[:, 0]
    h = bboxes[:, 3] - bboxes[:, 1]
    w_diffs = np.abs(w[:, np.newaxis] - w[np.newaxis, :])
    h_diffs = np.abs(h[:, np.newaxis] - h[np.newaxis, :])

    close_cxy = c_diffs <= threshold_cxy
    close_wh = (w_diffs <= threshold_wh) & (h_diffs <= threshold_wh)

    close_indices = np.logical_and(close_cxy, close_wh)
    close_indices = np.triu(close_indices, k=1)

    keep_mask = np.ones(bboxes.shape[0], dtype=bool)

    duplicate_indices = np.any(close_indices, axis=0)
    
    keep_mask[duplicate_indices] = False

    return keep_mask


def clean_bbox_info(bbox_annos, threshold_cxy=2, threshold_wh=2):
    bboxes = bbox_annos['gt_te']

    if len(bboxes) == 0:
        return bbox_annos
    
    bbox_labels = bbox_annos['gt_te_labels']
    topo_lcte = bbox_annos['gt_topology_lcte']

    normal_mask = filter_abnormal_bboxes(bboxes)
    unique_mask = filter_duplicated_bboxes(bboxes, threshold_cxy, threshold_wh)
    
    clean_mask = normal_mask & unique_mask
    
    bbox_annos['gt_te'] = bboxes[clean_mask]
    bbox_annos['gt_te_labels'] = bbox_labels[clean_mask]
    bbox_annos['gt_topology_lcte'] = topo_lcte[:, clean_mask]

    return bbox_annos
