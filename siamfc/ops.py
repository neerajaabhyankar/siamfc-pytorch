from __future__ import absolute_import, division

import torch.nn as nn
import cv2
import numpy as np


def init_weights(model, gain=1):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight, gain)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


def read_image(img_file, cvt_code=cv2.COLOR_BGR2RGB):
    img = cv2.imread(img_file, cv2.IMREAD_COLOR)
    if cvt_code is not None:
        img = cv2.cvtColor(img, cvt_code)
    return img


def show_image(img, boxes=None, box_fmt='ltwh', colors=None,
               thickness=3, fig_n=1, delay=1, visualize=True,
               cvt_code=cv2.COLOR_RGB2BGR):
    if cvt_code is not None:
        img = cv2.cvtColor(img, cvt_code)
    
    # resize img if necessary
    max_size = 960
    if max(img.shape[:2]) > max_size:
        scale = max_size / max(img.shape[:2])
        out_size = (
            int(img.shape[1] * scale),
            int(img.shape[0] * scale))
        img = cv2.resize(img, out_size)
        if boxes is not None:
            boxes = np.array(boxes, dtype=np.float32) * scale
    
    if boxes is not None:
        assert box_fmt in ['ltwh', 'ltrb']
        boxes = np.array(boxes, dtype=np.int32)
        if boxes.ndim == 1:
            boxes = np.expand_dims(boxes, axis=0)
        if box_fmt == 'ltrb':
            boxes[:, 2:] -= boxes[:, :2]
        
        # clip bounding boxes
        bound = np.array(img.shape[1::-1])[None, :]
        boxes[:, :2] = np.clip(boxes[:, :2], 0, bound)
        boxes[:, 2:] = np.clip(boxes[:, 2:], 0, bound - boxes[:, :2])
        
        if colors is None:
            colors = [
                (0, 0, 255),
                (0, 255, 0),
                (255, 0, 0),
                (0, 255, 255),
                (255, 0, 255),
                (255, 255, 0),
                (0, 0, 128),
                (0, 128, 0),
                (128, 0, 0),
                (0, 128, 128),
                (128, 0, 128),
                (128, 128, 0)]
        colors = np.array(colors, dtype=np.int32)
        if colors.ndim == 1:
            colors = np.expand_dims(colors, axis=0)
        
        for i, box in enumerate(boxes):
            color = colors[i % len(colors)]
            pt1 = (box[0], box[1])
            pt2 = (box[0] + box[2], box[1] + box[3])
            img = cv2.rectangle(img, pt1, pt2, color.tolist(), thickness)
    
    if visualize:
        winname = 'window_{}'.format(fig_n)
        cv2.imshow(winname, img)
        cv2.waitKey(delay)

    return img


def crop_and_resize(img, center, size, out_size,
                    border_type=cv2.BORDER_CONSTANT,
                    border_value=(0, 0, 0),
                    interp=cv2.INTER_LINEAR):
    # convert box to corners (0-indexed)
    size = round(size)
    corners = np.concatenate((
        np.round(center - (size - 1) / 2),
        np.round(center - (size - 1) / 2) + size))
    corners = np.round(corners).astype(int)

    # pad image if necessary
    pads = np.concatenate((
        -corners[:2], corners[2:] - img.shape[:2]))
    npad = max(0, int(pads.max()))
    if npad > 0:
        img = cv2.copyMakeBorder(
            img, npad, npad, npad, npad,
            border_type, value=border_value)

    # crop image patch
    corners = (corners + npad).astype(int)
    patch = img[corners[0]:corners[2], corners[1]:corners[3]]

    # resize to out_size
    patch = cv2.resize(patch, (out_size, out_size),
                       interpolation=interp)

    return patch


def crop_and_resize_with_aspect(img, center, base_size, aspect_ratio, out_size,
                                border_type=cv2.BORDER_CONSTANT,
                                border_value=(0, 0, 0),
                                interp=cv2.INTER_LINEAR):
    """
    Crop a rectangular region with specified aspect ratio and resize to out_size.
    
    Args:
        img: Input image
        center: Center point [y, x]
        base_size: Base size (maintains area = base_size^2)
        aspect_ratio: Width/height ratio (ar > 1 means wider, ar < 1 means taller)
        out_size: Output size (will be square)
        border_type: Border type for padding
        border_value: Border value for padding
        interp: Interpolation method
    
    Returns:
        Resized patch (out_size x out_size)
    """
    # Compute width and height maintaining area = base_size^2
    # If aspect_ratio = w/h, then w = h * ar
    # Area = w * h = h^2 * ar = base_size^2
    # So: h = base_size / sqrt(ar), w = base_size * sqrt(ar)
    height = base_size / np.sqrt(aspect_ratio)
    width = base_size * np.sqrt(aspect_ratio)
    
    # Convert to corners (0-indexed)
    height = round(height)
    width = round(width)
    corners = np.array([
        np.round(center[0] - (height - 1) / 2),  # top
        np.round(center[1] - (width - 1) / 2),   # left
        np.round(center[0] - (height - 1) / 2) + height,  # bottom
        np.round(center[1] - (width - 1) / 2) + width      # right
    ]).astype(int)
    
    # Pad image if necessary
    pads = np.array([
        -corners[0],  # top pad
        -corners[1],  # left pad
        corners[2] - img.shape[0],  # bottom pad
        corners[3] - img.shape[1]   # right pad
    ])
    npad_top = max(0, int(pads[0]))
    npad_left = max(0, int(pads[1]))
    npad_bottom = max(0, int(pads[2]))
    npad_right = max(0, int(pads[3]))
    
    if npad_top > 0 or npad_left > 0 or npad_bottom > 0 or npad_right > 0:
        img = cv2.copyMakeBorder(
            img, npad_top, npad_bottom, npad_left, npad_right,
            border_type, value=border_value)
    
    # Crop image patch
    corners = corners + np.array([npad_top, npad_left, npad_top, npad_left])
    patch = img[corners[0]:corners[2], corners[1]:corners[3]]
    
    # Resize to out_size (square)
    patch = cv2.resize(patch, (out_size, out_size),
                       interpolation=interp)
    
    return patch
