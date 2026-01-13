from __future__ import absolute_import, division, print_function

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import time
import cv2
import sys
import os
from collections import namedtuple
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from got10k.trackers import Tracker

from . import ops
from .backbones import AlexNetV1
from .heads import SiamFC
from .losses import BalancedLoss
from .datasets import Pair
from .transforms import SiamFCTransforms


__all__ = ['TrackerSiamFC']


class Net(nn.Module):

    def __init__(self, backbone, head):
        super(Net, self).__init__()
        self.backbone = backbone
        self.head = head
    
    def forward(self, z, x):
        z = self.backbone(z)
        x = self.backbone(x)
        return self.head(z, x)


class TrackerSiamFC(Tracker):

    def __init__(self, net_path=None, **kwargs):
        super(TrackerSiamFC, self).__init__('SiamFC', True)
        self.cfg = self.parse_args(**kwargs)

        # setup GPU device if available
        self.cuda = torch.cuda.is_available()
        self.device = torch.device('cuda:0' if self.cuda else 'cpu')

        # setup model
        self.net = Net(
            backbone=AlexNetV1(),
            head=SiamFC(self.cfg.out_scale))
        ops.init_weights(self.net)
        
        # load checkpoint if provided
        if net_path is not None:
            self.net.load_state_dict(torch.load(
                net_path, map_location=lambda storage, loc: storage))
        self.net = self.net.to(self.device)

        # setup criterion
        self.criterion = BalancedLoss()

        # setup optimizer
        self.optimizer = optim.SGD(
            self.net.parameters(),
            lr=self.cfg.initial_lr,
            weight_decay=self.cfg.weight_decay,
            momentum=self.cfg.momentum)
        
        # setup lr scheduler
        gamma = np.power(
            self.cfg.ultimate_lr / self.cfg.initial_lr,
            1.0 / self.cfg.epoch_num)
        self.lr_scheduler = ExponentialLR(self.optimizer, gamma)

    def parse_args(self, **kwargs):
        # default parameters
        cfg = {
            # basic parameters
            'out_scale': 0.001,
            'exemplar_sz': 127,
            'instance_sz': 255,
            'context': 0.5,
            # inference parameters
            'scale_num': 3,
            'scale_step': 1.05,
            'scale_lr': 0.59,
            'scale_penalty': 0.975,
            # aspect ratio parameters (set aspect_num=1 to disable aspect ratio search)
            'aspect_num': 3,
            'aspect_step': 1.2,
            'aspect_lr': 0.59,
            'aspect_penalty': 0.875,
            'window_influence': 0.176,
            'response_sz': 17,
            'response_up': 16,
            'total_stride': 8,
            # train parameters
            'epoch_num': 50,
            'batch_size': 8,
            'num_workers': 32,
            'initial_lr': 1e-2,
            'ultimate_lr': 1e-5,
            'weight_decay': 5e-4,
            'momentum': 0.9,
            'r_pos': 16,
            'r_neg': 0
        }
        
        for key, val in kwargs.items():
            if key in cfg:
                cfg.update({key: val})
        return namedtuple('Config', cfg.keys())(**cfg)
    
    @torch.no_grad()
    def init(self, img, box):
        # set to evaluation mode
        self.net.eval()

        # convert box to 0-indexed and center based [y, x, h, w]
        box = np.array([
            box[1] - 1 + (box[3] - 1) / 2,
            box[0] - 1 + (box[2] - 1) / 2,
            box[3], box[2]], dtype=np.float32)
        self.center, self.target_sz = box[:2], box[2:]

        # create hanning window
        self.upscale_sz = self.cfg.response_up * self.cfg.response_sz
        self.hann_window = np.outer(
            np.hanning(self.upscale_sz),
            np.hanning(self.upscale_sz))
        self.hann_window /= self.hann_window.sum()

        # search scale factors
        self.scale_factors = self.cfg.scale_step ** np.linspace(
            -(self.cfg.scale_num // 2),
            self.cfg.scale_num // 2, self.cfg.scale_num)

        # search aspect ratio factors (width/height)
        # aspect_ratio > 1 means wider, < 1 means taller
        # If aspect_num == 1, aspect ratio search is disabled
        if self.cfg.aspect_num == 1:
            self.aspect_ratio_factors = np.array([1.0])
        else:
            self.aspect_ratio_factors = self.cfg.aspect_step ** np.linspace(
                -(self.cfg.aspect_num // 2),
                self.cfg.aspect_num // 2, self.cfg.aspect_num)
        
        # store current aspect ratio (width/height)
        self.current_aspect_ratio = self.target_sz[1] / self.target_sz[0]  # w/h

        # exemplar and search sizes
        context = self.cfg.context * np.sum(self.target_sz)
        self.z_sz = np.sqrt(np.prod(self.target_sz + context))
        self.x_sz = self.z_sz * \
            self.cfg.instance_sz / self.cfg.exemplar_sz
        
        # exemplar image
        self.avg_color = np.mean(img, axis=(0, 1))
        z = ops.crop_and_resize(
            img, self.center, self.z_sz,
            out_size=self.cfg.exemplar_sz,
            border_value=self.avg_color)
        
        # exemplar features
        z = torch.from_numpy(z).to(
            self.device).permute(2, 0, 1).unsqueeze(0).float()
        self.kernel = self.net.backbone(z)
    
    @torch.no_grad()
    def update(self, img):
        # set to evaluation mode
        self.net.eval()

        # search images: generate crops for all (scale, aspect_ratio) combinations
        # aspect_ratio is relative to current aspect ratio
        search_crops = []
        for scale_factor in self.scale_factors:
            for aspect_factor in self.aspect_ratio_factors:
                # Compute absolute aspect ratio for this search
                search_aspect_ratio = self.current_aspect_ratio * aspect_factor
                crop = ops.crop_and_resize_with_aspect(
                    img, self.center, self.x_sz * scale_factor, search_aspect_ratio,
                    out_size=self.cfg.instance_sz,
                    border_value=self.avg_color)
                search_crops.append(crop)
        
        x = np.stack(search_crops, axis=0)
        x = torch.from_numpy(x).to(
            self.device).permute(0, 3, 1, 2).float()
        
        # responses
        x = self.net.backbone(x)
        responses = self.net.head(self.kernel, x)
        responses = responses.squeeze(1).cpu().numpy()

        # Reshape to (aspect_num, scale_num, h, w)
        responses = responses.reshape(
            self.cfg.aspect_num, self.cfg.scale_num,
            responses.shape[1], responses.shape[2])

        # upsample responses and penalize scale/aspect changes
        upsampled_responses = []
        for aspect_id in range(self.cfg.aspect_num):
            for scale_id in range(self.cfg.scale_num):
                upsampled = cv2.resize(
                    responses[aspect_id, scale_id],
                    (self.upscale_sz, self.upscale_sz),
                    interpolation=cv2.INTER_CUBIC)
                # Apply penalties for non-central scales
                if scale_id < self.cfg.scale_num // 2:
                    upsampled *= self.cfg.scale_penalty
                elif scale_id > self.cfg.scale_num // 2:
                    upsampled *= self.cfg.scale_penalty
                # Apply penalties for non-central aspect ratios (if aspect search enabled)
                if self.cfg.aspect_num > 1:
                    if aspect_id < self.cfg.aspect_num // 2:
                        upsampled *= self.cfg.aspect_penalty
                    elif aspect_id > self.cfg.aspect_num // 2:
                        upsampled *= self.cfg.aspect_penalty
                upsampled_responses.append(upsampled)
        
        responses = np.stack(upsampled_responses, axis=0)
        responses = responses.reshape(
            self.cfg.aspect_num, self.cfg.scale_num,
            self.upscale_sz, self.upscale_sz)

        # find best (aspect_id, scale_id, h, w)
        best_idx = np.unravel_index(
            np.argmax(responses),
            responses.shape)
        aspect_id, scale_id, peak_y, peak_x = best_idx

        # peak location
        response = responses[aspect_id, scale_id]
        response -= response.min()
        response /= response.sum() + 1e-16
        response = (1 - self.cfg.window_influence) * response + \
            self.cfg.window_influence * self.hann_window
        loc = np.unravel_index(response.argmax(), response.shape)

        # locate target center
        disp_in_response = np.array(loc) - (self.upscale_sz - 1) / 2
        disp_in_instance = disp_in_response * \
            self.cfg.total_stride / self.cfg.response_up
        # Use the detected scale for coordinate conversion
        detected_scale = self.scale_factors[scale_id]
        effective_x_sz = self.x_sz * detected_scale
        disp_in_image = disp_in_instance * effective_x_sz / self.cfg.instance_sz
        self.center += disp_in_image

        # update target size: scale and aspect ratio separately
        scale = (1 - self.cfg.scale_lr) * 1.0 + \
            self.cfg.scale_lr * self.scale_factors[scale_id]
        
        # Update aspect ratio with learning rate (if aspect search enabled)
        if self.cfg.aspect_num > 1:
            detected_aspect_ratio = self.current_aspect_ratio * self.aspect_ratio_factors[aspect_id]
            aspect_ratio_update = (1 - self.cfg.aspect_lr) * self.current_aspect_ratio + \
                self.cfg.aspect_lr * detected_aspect_ratio
        else:
            # Aspect ratio search disabled: keep current aspect ratio
            aspect_ratio_update = self.current_aspect_ratio
        
        # Update target size maintaining area
        # target_sz = [height, width]
        # area = height * width
        # aspect_ratio = width / height
        # So: height = sqrt(area / aspect_ratio), width = sqrt(area * aspect_ratio)
        current_area = np.prod(self.target_sz) * scale * scale
        self.target_sz[0] = np.sqrt(current_area / aspect_ratio_update)  # height
        self.target_sz[1] = np.sqrt(current_area * aspect_ratio_update)  # width
        self.current_aspect_ratio = aspect_ratio_update
        
        # Update search sizes
        self.z_sz *= scale
        self.x_sz *= scale

        # return 1-indexed and left-top based bounding box
        box = np.array([
            self.center[1] + 1 - (self.target_sz[1] - 1) / 2,
            self.center[0] + 1 - (self.target_sz[0] - 1) / 2,
            self.target_sz[1], self.target_sz[0]])

        return box
    
    def track(self, img_files, box, visualize=False):
        frame_num = len(img_files)
        boxes = np.zeros((frame_num, 4))
        boxes[0] = box
        times = np.zeros(frame_num)

        for f, img_file in enumerate(img_files):
            img = ops.read_image(img_file)

            begin = time.time()
            if f == 0:
                self.init(img, box)
            else:
                boxes[f, :] = self.update(img)
            times[f] = time.time() - begin

            if visualize:
                ops.show_image(img, boxes[f, :])

        return boxes, times
    
    def train_step(self, batch, backward=True):
        # set network mode
        self.net.train(backward)

        # parse batch data
        z = batch[0].to(self.device, non_blocking=self.cuda)
        x = batch[1].to(self.device, non_blocking=self.cuda)

        with torch.set_grad_enabled(backward):
            # inference
            responses = self.net(z, x)

            # calculate loss
            labels = self._create_labels(responses.size())
            loss = self.criterion(responses, labels)
            
            if backward:
                # back propagation
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        
        return loss.item()

    @torch.enable_grad()
    def train_over(self, seqs, val_seqs=None,
                   save_dir='pretrained'):
        # set to train mode
        self.net.train()

        # create save_dir folder
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        # setup dataset
        transforms = SiamFCTransforms(
            exemplar_sz=self.cfg.exemplar_sz,
            instance_sz=self.cfg.instance_sz,
            context=self.cfg.context)
        dataset = Pair(
            seqs=seqs,
            transforms=transforms)
        
        # setup dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cuda,
            drop_last=True)
        
        # loop over epochs
        for epoch in range(self.cfg.epoch_num):
            # update lr at each epoch
            self.lr_scheduler.step(epoch=epoch)

            # loop over dataloader
            for it, batch in enumerate(dataloader):
                loss = self.train_step(batch, backward=True)
                print('Epoch: {} [{}/{}] Loss: {:.5f}'.format(
                    epoch + 1, it + 1, len(dataloader), loss))
                sys.stdout.flush()
            
            # save checkpoint
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            net_path = os.path.join(
                save_dir, 'siamfc_alexnet_e%d.pth' % (epoch + 1))
            torch.save(self.net.state_dict(), net_path)
    
    def _create_labels(self, size):
        # skip if same sized labels already created
        if hasattr(self, 'labels') and self.labels.size() == size:
            return self.labels

        def logistic_labels(x, y, r_pos, r_neg):
            dist = np.abs(x) + np.abs(y)  # block distance
            labels = np.where(dist <= r_pos,
                              np.ones_like(x),
                              np.where(dist < r_neg,
                                       np.ones_like(x) * 0.5,
                                       np.zeros_like(x)))
            return labels

        # distances along x- and y-axis
        n, c, h, w = size
        x = np.arange(w) - (w - 1) / 2
        y = np.arange(h) - (h - 1) / 2
        x, y = np.meshgrid(x, y)

        # create logistic labels
        r_pos = self.cfg.r_pos / self.cfg.total_stride
        r_neg = self.cfg.r_neg / self.cfg.total_stride
        labels = logistic_labels(x, y, r_pos, r_neg)

        # repeat to size
        labels = labels.reshape((1, 1, h, w))
        labels = np.tile(labels, (n, c, 1, 1))

        # convert to tensors
        self.labels = torch.from_numpy(labels).to(self.device).float()
        
        return self.labels
