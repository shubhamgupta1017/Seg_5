models/criterion.py 
import torch
import torch.nn.functional as F
from torch import nn

from util import box_ops
from misc import (nested_tensor_from_tensor_list,
                  get_world_size, is_dist_avail_and_initialized)

from models.GroundingDINO.segmentation import (dice_loss, sigmoid_focal_loss)

from einops import rearrange
import math

# -----------------------
# Helper functions: elementwise IoU, DIoU, CIoU
# -----------------------
def _area(boxes):
    # boxes: (..., 4) in xyxy
    w = (boxes[..., 2] - boxes[..., 0]).clamp(min=0)
    h = (boxes[..., 3] - boxes[..., 1]).clamp(min=0)
    return w * h

def _intersection_and_union(boxes1, boxes2, eps=1e-7):
    # boxes1, boxes2: (N,4) in xyxy, compute intersection area and union area elementwise
    x1 = torch.max(boxes1[..., 0], boxes2[..., 0])
    y1 = torch.max(boxes1[..., 1], boxes2[..., 1])
    x2 = torch.min(boxes1[..., 2], boxes2[..., 2])
    y2 = torch.min(boxes1[..., 3], boxes2[..., 3])

    inter_w = (x2 - x1).clamp(min=0)
    inter_h = (y2 - y1).clamp(min=0)
    inter = inter_w * inter_h

    area1 = _area(boxes1)
    area2 = _area(boxes2)
    union = area1 + area2 - inter
    union = union.clamp(min=eps)
    return inter, union

def elementwise_iou(boxes1, boxes2, eps=1e-7):
    inter, union = _intersection_and_union(boxes1, boxes2, eps=eps)
    return inter / union

def elementwise_diou(boxes1, boxes2, eps=1e-7):
    """
    DIoU for elementwise pairs (boxes1[i] vs boxes2[i]).
    Returns DIoU value in [ -inf, 1 ] per element.
    """
    iou = elementwise_iou(boxes1, boxes2, eps=eps)

    # centers
    cx1 = (boxes1[..., 0] + boxes1[..., 2]) * 0.5
    cy1 = (boxes1[..., 1] + boxes1[..., 3]) * 0.5
    cx2 = (boxes2[..., 0] + boxes2[..., 2]) * 0.5
    cy2 = (boxes2[..., 1] + boxes2[..., 3]) * 0.5

    center_dist_sq = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2

    # smallest enclosing box C
    x1 = torch.min(boxes1[..., 0], boxes2[..., 0])
    y1 = torch.min(boxes1[..., 1], boxes2[..., 1])
    x2 = torch.max(boxes1[..., 2], boxes2[..., 2])
    y2 = torch.max(boxes1[..., 3], boxes2[..., 3])

    c_w = (x2 - x1).clamp(min=eps)
    c_h = (y2 - y1).clamp(min=eps)
    c_diag_sq = c_w ** 2 + c_h ** 2

    # DIoU
    diou = iou - (center_dist_sq / c_diag_sq).clamp(min=0)
    return diou

def elementwise_ciou(boxes1, boxes2, eps=1e-7):
    """
    CIoU for elementwise pairs (boxes1[i] vs boxes2[i]).
    CIoU = IoU - (center_dist_sq / c_diag_sq) - alpha * v
    where v measures aspect ratio consistency and alpha is a positive weight.
    """
    iou = elementwise_iou(boxes1, boxes2, eps=eps)

    # centers
    cx1 = (boxes1[..., 0] + boxes1[..., 2]) * 0.5
    cy1 = (boxes1[..., 1] + boxes1[..., 3]) * 0.5
    cx2 = (boxes2[..., 0] + boxes2[..., 2]) * 0.5
    cy2 = (boxes2[..., 1] + boxes2[..., 3]) * 0.5

    center_dist_sq = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2

    # smallest enclosing box C
    x1 = torch.min(boxes1[..., 0], boxes2[..., 0])
    y1 = torch.min(boxes1[..., 1], boxes2[..., 1])
    x2 = torch.max(boxes1[..., 2], boxes2[..., 2])
    y2 = torch.max(boxes1[..., 3], boxes2[..., 3])

    c_w = (x2 - x1).clamp(min=eps)
    c_h = (y2 - y1).clamp(min=eps)
    c_diag_sq = c_w ** 2 + c_h ** 2

    # DIoU base term
    diou_term = (center_dist_sq / c_diag_sq).clamp(min=0)

    # aspect ratio consistency term v
    w1 = (boxes1[..., 2] - boxes1[..., 0]).clamp(min=eps)
    h1 = (boxes1[..., 3] - boxes1[..., 1]).clamp(min=eps)
    w2 = (boxes2[..., 2] - boxes2[..., 0]).clamp(min=eps)
    h2 = (boxes2[..., 3] - boxes2[..., 1]).clamp(min=eps)

    # avoid division by zero and numerically unsafe arctan by clamping
    atan1 = torch.atan(w1 / h1)
    atan2 = torch.atan(w2 / h2)
    v = (4.0 / (math.pi ** 2)) * (atan1 - atan2) ** 2

    # alpha weight
    with torch.no_grad():
        alpha = v / ((1.0 - iou).clamp(min=eps) + v)
    ciou = iou - diou_term - alpha * v
    return ciou

# -----------------------
# SetCriterion class
# -----------------------
class SetCriterion(nn.Module):
    """ This class computes the loss for ReferFormer.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses, focal_alpha=0.25):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)
        self.focal_alpha = focal_alpha
        self.mask_out_stride = 4

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']
        _, nf, nq = src_logits.shape[:3]
        src_logits = rearrange(src_logits, 'b t q k -> b (t q) k')

        # judge the valid frames
        valid_indices = []
        valids = [target['valid'] for target in targets]
        for valid, (indice_i, indice_j) in zip(valids, indices):
            valid_ind = valid.nonzero().flatten()   # vilid frame ids
            valid_i = valid_ind * nq + indice_i
            valid_j = valid_ind + indice_j * nf
            valid_indices.append((valid_i, valid_j))
        idx = self._get_src_permutation_idx(valid_indices) # NOTE: use valid indices
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, valid_indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        if self.num_classes == 1: # binary referred
            target_classes[idx] = 0
        else:
            target_classes[idx] = target_classes_o

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1],
                                            dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

        target_classes_onehot = target_classes_onehot[:, :, :-1]
        loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        losses = {'loss_ce': loss_ce}

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            pass
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        src_boxes = outputs['pred_boxes']
        bs, nf, nq = src_boxes.shape[:3]
        src_boxes = src_boxes.transpose(1, 2)

        idx = self._get_src_permutation_idx(indices)
        src_boxes = src_boxes[idx]
        src_boxes = src_boxes.flatten(0, 1)  # [b*t, 4]

        target_boxes = torch.cat([t['boxes'] for t in targets], dim=0)  # [b*t, 4]

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        # convert to xyxy for IoU variants
        src_xyxy = box_ops.box_cxcywh_to_xyxy(src_boxes)
        tgt_xyxy = box_ops.box_cxcywh_to_xyxy(target_boxes)

        # DIoU (used as replacement for previous GIoU by default)
        diou_vals = elementwise_diou(src_xyxy, tgt_xyxy)
        loss_diou = (1.0 - diou_vals).sum() / num_boxes
        # Keep the same logging key 'loss_giou' so existing training configs remain compatible.
        losses['loss_giou'] = loss_diou

        # Optionally compute CIoU if user provided a weight for it in weight_dict
        if 'loss_ciou' in self.weight_dict:
            ciou_vals = elementwise_ciou(src_xyxy, tgt_xyxy)
            loss_ciou = (1.0 - ciou_vals).sum() / num_boxes
            losses['loss_ciou'] = loss_ciou

        return losses


    def loss_masks(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the masks: the focal loss and the dice loss.
           targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        # tgt_idx = self._get_tgt_permutation_idx(indices)

        src_masks = outputs["pred_masks"]
        src_masks = src_masks.transpose(1, 2)
        src_masks = src_masks[src_idx]

        target_masks, valid = nested_tensor_from_tensor_list([t["masks"] for t in targets],
                                                             size_divisibility=32, split=False).decompose()
        target_masks = target_masks.to(src_masks)

        # downsample ground truth masks with ratio mask_out_stride
        start = int(self.mask_out_stride // 2)
        im_h, im_w = target_masks.shape[-2:]
        nf = target_masks.shape[1]

        target_masks = target_masks[:, :, start::self.mask_out_stride, start::self.mask_out_stride]
        valid = valid[:, start::self.mask_out_stride, start::self.mask_out_stride]
        valid = valid[:, None].expand(-1, nf, -1, -1)
        assert target_masks.size(2) * self.mask_out_stride == im_h
        assert target_masks.size(3) * self.mask_out_stride == im_w

        src_y = src_masks.max(dim=2)[0].flatten(1)
        src_x = src_masks.max(dim=3)[0].flatten(1)
        tgt_y = target_masks.max(dim=2)[0].flatten(1)
        tgt_x = target_masks.max(dim=3)[0].flatten(1)

        src_masks = src_masks.flatten(1) # [b, thw]
        target_masks = target_masks.flatten(1) # [b, thw]
        valid = valid.flatten(1) # [b, thw]

        losses = {
            "loss_mask": sigmoid_focal_loss(src_masks, target_masks, num_boxes, valid=valid),
            "loss_dice": dice_loss(src_masks, target_masks, num_boxes, valid=valid),
            "loss_proj": (dice_loss(src_y, tgt_y, num_boxes) + dice_loss(src_x, tgt_x, num_boxes)) / 2
        }
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'boxes': self.loss_boxes,
            'masks': self.loss_masks
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """

        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}
        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        target_valid = torch.stack([t["valid"] for t in targets], dim=0).reshape(-1) # [B, T] -> [B*T]
        num_boxes = target_valid.sum().item()
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    kwargs = {}
                    if loss == 'labels':
                        # Logging is enabled only for the last layer
                        kwargs = {'log': False}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # interm_outputs loss
        if 'interm_outputs' in outputs:
            indices = self.matcher(outputs['interm_outputs_for_matching_pre'], targets)
            for loss in self.losses:
                kwargs = {}
                if loss == 'labels':
                    # Logging is enabled only for the last layer
                    kwargs = {'log': False}
                l_dict = self.get_loss(loss, outputs['interm_outputs'], targets, indices, num_boxes, **kwargs)
                l_dict = {k + f'_interm': v for k, v in l_dict.items()}
                losses.update(l_dict)

        return losses