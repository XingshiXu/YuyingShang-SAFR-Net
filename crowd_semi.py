from PIL import Image
import torch.utils.data as data
import os
from glob import glob
import torch
import torchvision.transforms.functional as F
from torchvision import transforms
import random
import numpy as np
import logging


def random_crop(im_h, im_w, crop_h, crop_w):
    res_h = im_h - crop_h
    res_w = im_w - crop_w
    i = random.randint(0, res_h)
    j = random.randint(0, res_w)
    return i, j, crop_h, crop_w


def cal_innner_area(c_left, c_up, c_right, c_down, bbox):
    inner_left = np.maximum(c_left, bbox[:, 0])
    inner_up = np.maximum(c_up, bbox[:, 1])
    inner_right = np.minimum(c_right, bbox[:, 2])
    inner_down = np.minimum(c_down, bbox[:, 3])
    inner_area = np.maximum(inner_right-inner_left, 0.0) * np.maximum(inner_down-inner_up, 0.0)
    return inner_area


class Crowd(data.Dataset):
    def __init__(self, root_path, crop_size,
                 downsample_ratio, is_gray=False,
                 method='train', info=None, point_noise_ratio=0.0, point_noise_seed=2026):

        self.root_path = root_path
        self.im_list = sorted(glob(os.path.join(self.root_path, '*.jpg')))
        if method not in ['train', 'val']:
            raise Exception("not implement")  
        self.label_list = []         
        if method in ['train']:
            try:
                with open(os.path.join('label_list', info+'.txt')) as f:
                    for i in f:
                        self.label_list.append(i.strip())
            except:
                raise Exception("please give right info")


        self.method = method
        self.point_noise = {}
        if method == 'train':
            labeled = [
                path for path in self.im_list if os.path.basename(path) in self.label_list
            ]
            logging.info('Matched labeled images: %d/%d', len(labeled), len(self.im_list))
            if point_noise_ratio > 0:
                counts = [
                    len(np.load(os.path.splitext(path)[0] + '.npy', mmap_mode='r'))
                    for path in labeled
                ]
                total = sum(counts)
                rng = np.random.default_rng(point_noise_seed)
                selected = np.sort(rng.choice(total, round(total * point_noise_ratio), replace=False))
                offsets = rng.uniform(-1.0, 1.0, size=(len(selected), 2))
                boundaries = np.cumsum([0] + counts)
                cuts = np.searchsorted(selected, boundaries)
                for i, path in enumerate(labeled):
                    start, end = cuts[i:i + 2]
                    if start != end:
                        self.point_noise[path] = (
                            selected[start:end] - boundaries[i], offsets[start:end]
                        )
                logging.info('Selected %d/%d points for location noise, seed=%d, max per axis=1%% of shorter image side',
                             len(selected), total, point_noise_seed)

        self.c_size = crop_size
        self.d_ratio = downsample_ratio
        assert self.c_size % self.d_ratio == 0
        self.dc_size = self.c_size // self.d_ratio
        if is_gray:
            self.trans = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
        else:
            self.trans = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.im_list)

    def __getitem__(self, item):
        img_path = self.im_list[item]
        gd_path = os.path.splitext(img_path)[0] + '.npy'
        img = Image.open(img_path).convert('RGB')
        if self.method == 'train':
            keypoints = np.load(gd_path)
            label = (os.path.basename(img_path) in self.label_list)
            if img_path in self.point_noise:
                indices, offsets = self.point_noise[img_path]
                keypoints = keypoints.astype(np.float64, copy=True)
                limit = np.asarray(img.size) - 1
                moved = keypoints[indices, :2] + offsets * (0.01 * min(img.size))
                moved = np.abs(moved)
                keypoints[indices, :2] = np.clip(np.minimum(moved, 2 * limit - moved), 0, limit)
            return self.train_transform(img, keypoints, label)
        elif self.method == 'val':
            keypoints = np.load(gd_path)
            img = self.trans(img)
            name = os.path.basename(img_path).split('.')[0]
            return img, len(keypoints), name

    def train_transform(self, img, keypoints, label):
        """random crop image patch and find people in it"""
        wd, ht = img.size
        # assert len(keypoints) > 0
        if random.random() > 0.88:
            img = img.convert('L').convert('RGB')
        re_size = random.random() * 0.5 + 0.75
        wdd = (int)(wd * re_size)
        htt = (int)(ht * re_size)
        if min(wdd, htt) >= self.c_size:
            wd = wdd
            ht = htt
            img = img.resize((wd, ht))
            keypoints = keypoints * re_size
        st_size = min(wd, ht)
        assert st_size >= self.c_size
        i, j, h, w = random_crop(ht, wd, self.c_size, self.c_size)
        img = F.crop(img, i, j, h, w)
        if len(keypoints) > 0:
            nearest_dis = np.clip(keypoints[:, 2], 4.0, 128.0)

            points_left_up = keypoints[:, :2] - nearest_dis[:, None] / 2.0
            points_right_down = keypoints[:, :2] + nearest_dis[:, None] / 2.0
            bbox = np.concatenate((points_left_up, points_right_down), axis=1)
            inner_area = cal_innner_area(j, i, j + w, i + h, bbox)
            origin_area = nearest_dis * nearest_dis
            ratio = np.clip(1.0 * inner_area / origin_area, 0.0, 1.0)
            mask = (ratio >= 0.3)

            target = ratio[mask]
            keypoints = keypoints[mask]
            keypoints = keypoints[:, :2] - [j, i]

        if len(keypoints) > 0:
            if random.random() > 0.5:
                img = F.hflip(img)
                keypoints[:, 0] = w - keypoints[:, 0]
        else:
            target = np.array([])
            if random.random() > 0.5:
                img = F.hflip(img)
        return self.trans(img), torch.from_numpy(keypoints.copy()).float(), \
               torch.from_numpy(target.copy()).float(), st_size, label
