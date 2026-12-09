import csv
from utils.trainer import Trainer
from utils.helper import Save_Handle, AverageMeter
import os
import sys
import time
import torch
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate
#from torch import nn
#from thop import profile
import logging
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.convnext import convnext_tiny
from datasets.crowd_semi import Crowd
from losses.bay_loss_focal import Bay_Loss
from losses.post_gau import Post_Prob
from math import ceil
import torch.nn.functional as F



def train_collate(batch):
    transposed_batch = list(zip(*batch))
    images = torch.stack(transposed_batch[0], 0)
    points = transposed_batch[1]  # the number of points is not fixed, keep it as a list of tensor
    targets = transposed_batch[2]
    st_sizes = torch.FloatTensor(transposed_batch[3])
    label = transposed_batch[4]
    return images, points, targets, st_sizes, label


class RegTrainer(Trainer):
    def setup(self):
        """initial the datasets, model, loss and optimizer"""
        args = self.args
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.device_count = torch.cuda.device_count()
            # for code conciseness, we release the single gpu version
            assert self.device_count == 1
            logging.info('using {} gpus'.format(self.device_count))
        else:
            raise Exception("gpu is not available")

        self.downsample_ratio = args.downsample_ratio
        self.datasets = {x: Crowd(os.path.join(args.data_dir, x),
                                  args.crop_size,
                                  args.downsample_ratio,
                                  args.is_gray, x, args.info,
                                  point_noise_ratio=args.point_noise_ratio if x == 'train' else 0.0,
                                  point_noise_seed=args.point_noise_seed) for x in ['train', 'val']}
        self.dataloaders = {x: DataLoader(self.datasets[x],
                                          collate_fn=(train_collate if x == 'train' else default_collate),
                                          batch_size=1,
                                          shuffle=(True if x == 'train' else False),
                                          num_workers=args.num_workers*self.device_count,
                                          pin_memory=False)
                            for x in ['train', 'val']}
        self.model = convnext_tiny(
            pretrained=not args.resume, in_22k=True,
            num_reference_vectors=args.num_reference_vectors,
        )
        self.model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        self.start_epoch = 0
        if args.resume:
            suf = args.resume.rsplit('.', 1)[-1]
            if suf == 'tar':
                checkpoint = torch.load(args.resume, self.device)
                weights = checkpoint['model_state_dict']
                for key in list(weights):
                    if key.rsplit('.', 1)[-1] in ('total_ops', 'total_params'):
                        del weights[key]
                self.model.load_state_dict(weights)
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.start_epoch = checkpoint['epoch'] + 1
            elif suf == 'pth':
                self.model.load_state_dict(torch.load(args.resume, self.device))



        self.post_prob = Post_Prob(args.sigma,
                                   args.crop_size,
                                   args.downsample_ratio,
                                   args.background_ratio,
                                   args.use_background,
                                   self.device)
        self.criterion = Bay_Loss(args.use_background, self.device, args.noise_suppression)
        self.criterion_mse = torch.nn.MSELoss(reduction='sum')
        self.save_list = Save_Handle(max_num=args.max_model_num)
        self.best_mae = np.inf
        self.best_mse = np.inf
        self.save_all = args.save_all
        self.best_count = 0

        label_count = torch.tensor([])

        if args.num_reference_vectors != len(label_count):
            # Reuse the original density range while varying only the number of levels.
            label_count = torch.as_tensor(
                np.geomspace(17 / (5568 * 3712), 202 / (1798 * 2500),
                             args.num_reference_vectors),
                dtype=label_count.dtype,
            )
        self.label_count = label_count.unsqueeze(1).to(self.device)
        logging.info('Density reference vectors: %d', self.model.memory_list.shape[0])
        self.mae=[]
        self.mse=[]

        self.shape_debug_done = False

    def train(self):
        """training process"""
        args = self.args
        previous_epoch = self.start_epoch - 1
        if (args.validate_resume_epoch and previous_epoch >= args.val_start
                and previous_epoch % args.val_epoch == 0):
            self.epoch = previous_epoch
            logging.info('Validating resumed checkpoint at epoch %d', self.epoch)
            self.val_epoch()
        for epoch in range(self.start_epoch, args.max_epoch):
            logging.info('-'*5 + 'Epoch {}/{}'.format(epoch, args.max_epoch - 1) + '-'*5)
            self.epoch = epoch


            self.train_epoch(epoch >= args.unlabel_start)

            if epoch % args.val_epoch == 0 and epoch >= args.val_start:
                self.val_epoch()


    def train_epoch(self, unlabel):
        # 与100%全监督版本一致的监督损失统计
        epoch_loss = AverageMeter()
        epoch_loss_m = AverageMeter()
        epoch_loss_count = AverageMeter()
        epoch_loss_bg = AverageMeter()
        epoch_loss_align = AverageMeter()
        epoch_loss_soft = AverageMeter()
        epoch_loss_reg_raw = AverageMeter()
        epoch_loss_reg_weighted = AverageMeter()


        epoch_loss_semi = AverageMeter()

        epoch_mae = AverageMeter()
        epoch_mse = AverageMeter()
        epoch_start = time.time()
        self.model.train()

        for step, (inputs, points, targets, st_sizes, label) in enumerate(self.dataloaders['train']):
            assert inputs.size(0) == 1, 'sorry, the code now only supports one batch'

            is_labeled = bool(label[0])


            if (not is_labeled) and (not unlabel):
                continue

            inputs = inputs.to(self.device)
            st_sizes = st_sizes.to(self.device)

            points = [p.to(self.device) for p in points]
            targets = [t.to(self.device) for t in targets]

            with torch.set_grad_enabled(True):
                N = inputs.size(0)
                outputs, mask, feature = self.model(inputs)


                if is_labeled:

                    prob_list, gau = self.post_prob(points, st_sizes)
                    gau = gau.flatten().unsqueeze(0).detach() - self.label_count
                    gaum = torch.sum(gau > 0, dim=0)
                    gt_bool = gaum.bool()
                else:

                    gau = outputs.flatten().unsqueeze(0).detach() - self.label_count
                    gaum = torch.sum(gau > 0, dim=0)
                    gt_bool = gaum.bool()


                if is_labeled:

                    loss_nd = self.criterion(prob_list, targets, outputs)


                    target_mask = gt_bool.float().reshape_as(mask)

                    num_pos = target_mask.sum()
                    num_neg = target_mask.numel() - num_pos

                    if num_pos.item() > 0:
                        pos_weight = num_neg / (num_pos + 1e-6)
                        pos_weight = torch.clamp(pos_weight, min=1.0, max=5.0)
                    else:
                        pos_weight = torch.tensor(
                            1.0,
                            device=mask.device,
                            dtype=mask.dtype
                        )

                    pixel_weight = torch.where(
                        target_mask > 0.5,
                        pos_weight,
                        torch.ones_like(target_mask)
                    )

                    loss_bce = F.binary_cross_entropy(
                        mask,
                        target_mask,
                        weight=pixel_weight,
                        reduction="mean"
                    )

                    intersection = torch.sum(mask * target_mask)

                    loss_dice = 1.0 - (2.0 * intersection + 1e-6) / (
                        torch.sum(mask) + torch.sum(target_mask) + 1e-6
                    )

                    loss_fa = loss_bce + loss_dice

                    # ---------- 全局计数损失 Lcount ----------
                    pred_count = outputs.flatten(1).sum(dim=1)

                    # 与100%版本一致：用裁剪后target权重和作为GT count
                    gd_count = np.array(
                        [t.sum().item() for t in targets],
                        dtype=np.float32
                    )

                    gt_count = torch.as_tensor(
                        gd_count,
                        device=outputs.device,
                        dtype=outputs.dtype
                    ).reshape(-1)

                    loss_count = F.smooth_l1_loss(
                        torch.log1p(pred_count),
                        torch.log1p(gt_count),
                        reduction="mean"
                    )


                # ==========================================================
                fea_sum = torch.sqrt(torch.sum(feature ** 2, dim=-1) + 1e-5)
                memory_sum = torch.sqrt(torch.sum(self.model.memory_list ** 2, dim=-1) + 1e-5)

                simi = torch.matmul(feature, self.model.memory_list.T)
                simi = simi / (fea_sum.unsqueeze(1) * memory_sum.unsqueeze(0))


                # ---------- Lbg / Lalign / Lsoft ----------
                loss_bg = simi.new_zeros(())
                loss_align = simi.new_zeros(())
                loss_soft = simi.new_zeros(())

                bg_bool = ~gt_bool

                if bg_bool.any():
                    loss_bg = (simi[bg_bool] + 1.0).mean()

                if gt_bool.any():

                    prototype_index = (gaum[gt_bool] - 1).long()
                    simi_fg = simi[gt_bool]


                    # ---------- Lalign ----------
                    match_value = simi_fg.gather(
                        dim=1,
                        index=prototype_index.unsqueeze(1)
                    ).squeeze(1)

                    loss_align = (1.0 - match_value).mean()

                    # ---------- Lsoft ----------
                    class_index = torch.arange(
                        self.model.memory_list.shape[0],
                        device=gaum.device
                    )

                    class_distance = (
                        prototype_index.unsqueeze(1)
                        - class_index.unsqueeze(0)
                    )
                    class_distance = torch.abs(class_distance) / 0.5

                    rebalanced = 2.0 * torch.exp(-class_distance) - 1.0
                    positive = rebalanced > 0
                    rebalanced = torch.abs(rebalanced)

                    simi_de = torch.matmul(
                        feature[gt_bool],
                        self.model.memory_list.T.detach()
                    )

                    simi_de = simi_de / (
                        fea_sum[gt_bool].unsqueeze(1)
                        * memory_sum.detach().unsqueeze(0)
                    )

                    temperature = 0.1
                    soft = torch.exp(simi_de / temperature)
                    soft = soft * rebalanced.detach()

                    numerator = torch.sum(
                        soft * positive.float(),
                        dim=-1
                    )
                    denominator = torch.sum(
                        soft,
                        dim=-1
                    ).clamp_min(1e-6)

                    soft_probability = numerator / denominator
                    soft_loss_per_position = -torch.log(
                        soft_probability.clamp_min(1e-6)
                    )
                    loss_soft = torch.mean(soft_loss_per_position)

                loss_reg_raw = loss_bg + loss_align + loss_soft


                # ==========================================================
                # 4. 总损失
                # ==========================================================
                if is_labeled:

                    epoch_loss.update(loss_nd.item(), N)
                    epoch_loss_m.update(loss_fa.item(), N)
                    epoch_loss_count.update(loss_count.item(), N)

                    epoch_loss_bg.update(loss_bg.detach().item(), N)
                    epoch_loss_align.update(loss_align.detach().item(), N)
                    epoch_loss_soft.update(loss_soft.detach().item(), N)
                    epoch_loss_reg_raw.update(loss_reg_raw.detach().item(), N)
                    epoch_loss_reg_weighted.update(loss_reg.detach().item(), N)

                else:

                    epoch_loss_semi.update(loss.detach().item(), N)

                # ==========================================================
                # 5. 反向传播
                # 与第二个代码一致：使用梯度裁剪
                # ==========================================================
                self.optimizer.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=5.0
                )

                self.optimizer.step()
                if is_labeled:
                    pre_count = torch.sum(
                        outputs.view(N, -1),
                        dim=1
                    ).detach().cpu().numpy()

                    res = pre_count - gd_count

                    epoch_mse.update(np.mean(res * res), N)
                    epoch_mae.update(np.mean(abs(res)), N)


        logging.info(
            'Epoch {} Train,'
            'LND: {:.4f}, '
            'Lfa: {:.4f}, '
            'Lcount: {:.4f}, '
            'Lbg: {:.4f}, '
            'Lalign: {:.4f}, '
            'Lsoft: {:.4f}, '
            'Lreg_raw: {:.4f}, '
            'Lreg_weighted: {:.6f}, '
            'Semi: {:.6f}, '
            'RMSE: {:.2f}, '
            'MAE: {:.2f}, '
            'Cost: {:.1f} sec'
            .format(
                self.epoch,
                epoch_loss.get_avg(),
                epoch_loss_m.get_avg(),
                epoch_loss_count.get_avg(),
                epoch_loss_bg.get_avg(),
                epoch_loss_align.get_avg(),
                epoch_loss_soft.get_avg(),
                epoch_loss_reg_raw.get_avg(),
                epoch_loss_reg_weighted.get_avg(),
                epoch_loss_semi.get_avg(),
                np.sqrt(epoch_mse.get_avg()),
                epoch_mae.get_avg(),
                time.time() - epoch_start
            )
        )

        model_state_dic = self.model.state_dict()
        save_path = os.path.join(self.save_dir, '{}_ckpt.tar'.format(self.epoch))
        torch.save({
            'epoch': self.epoch,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'model_state_dict': model_state_dic
        }, save_path)
        self.save_list.append(save_path)

    def val_epoch(self):
        epoch_start = time.time()
        self.model.eval()  # Set model to evaluate mode
        epoch_res = []
        predictions = []

        for inputs, count, name in self.dataloaders['val']:
            inputs = inputs.to(self.device)
            # inputs are images with different sizes
            b, c, h, w = inputs.shape
            h, w = int(h), int(w)
            assert b == 1, 'the batch size should equal to 1 in validation mode'
            input_list = []
            c_size = 2048
            if h >= c_size or w >= c_size:
                h_stride = int(ceil(1.0 * h / c_size))
                w_stride = int(ceil(1.0 * w / c_size))
                h_step = h // h_stride
                w_step = w // w_stride
                for i in range(h_stride):
                    for j in range(w_stride):
                        h_start = i * h_step
                        if i != h_stride - 1:
                            h_end = (i + 1) * h_step
                        else:
                            h_end = h
                        w_start = j * w_step
                        if j != w_stride - 1:
                            w_end = (j + 1) * w_step
                        else:
                            w_end = w
                        input_list.append(inputs[:, :, h_start:h_end, w_start:w_end])
                with torch.set_grad_enabled(False):
                    pre_count = 0.0
                    for idx, input in enumerate(input_list):
                        output = self.model(input)[0]
                        pre_count += torch.sum(output)
                pred_count = pre_count.item()
            else:
                with torch.set_grad_enabled(False):
                    outputs = self.model(inputs)[0]
                    # save_results(inputs, outputs, self.vis_dir, '{}.jpg'.format(name[0]))
                    pred_count = torch.sum(outputs).item()

            gt_count = count[0].item()
            epoch_res.append(gt_count - pred_count)
            if getattr(self.args, 'save_val_predictions', False):
                predictions.append((name[0], gt_count, pred_count))

        if predictions:
            path = os.path.join(self.save_dir, f'val_predictions_epoch_{self.epoch:03d}.csv')
            with open(path, 'w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(('image', 'gt', 'pred'))
                writer.writerows(predictions)

        epoch_res = np.array(epoch_res)
        mse = np.sqrt(np.mean(np.square(epoch_res)))
        mae = np.mean(np.abs(epoch_res))
        logging.info('Epoch {} Val, MSE: {:.2f} MAE: {:.2f}, Cost {:.1f} sec'
                     .format(self.epoch, mse, mae, time.time()-epoch_start))

        model_state_dic = self.model.state_dict()
        if (2.0 * mse + mae) < (2.0 * self.best_mse + self.best_mae):
            self.best_mse = mse
            self.best_mae = mae
            logging.info("save best mse {:.2f} mae {:.2f} model epoch {}".format(self.best_mse,
                                                                                 self.best_mae,
                                                                                 self.epoch))
            save_path = os.path.join(
                self.save_dir,
                f'best_model_epoch_{self.epoch:03d}_mse_{self.best_mse:.2f}_mae_{self.best_mae:.2f}.pth'
            )

            torch.save(model_state_dic, save_path)
            logging.info(f"✅ Saved new best model: {save_path}")

            self.best_count += 1
