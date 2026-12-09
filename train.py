import argparse
import os
import random
import numpy as np
import torch
torch.cuda.empty_cache()
args = None

def parse_args():
    parser = argparse.ArgumentParser(description='Train ')
    parser.add_argument('--trainer', choices=('lcount', 'regression'), default='lcount')
    parser.add_argument('--model-name', default='SAFRNet', help='the name of the model')
    parser.add_argument('--data-dir', default='./data/flower/flower-Train-Val-Test',
                        help='training data directory')
    parser.add_argument('--save-dir', default='model',
                        help='directory to save models.')
    parser.add_argument('--info', default='flower-10',
                        help='refer to label list')
    parser.add_argument('--save-all', type=bool, default=False,
                        help='whether to save all best model')
    parser.add_argument('--lr', type=float, default=0.5*1e-5,
                        help='the initial learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-5,
                        help='the weight decay')
    parser.add_argument('--resume', default='',
                        help='the path of resume training model')
    parser.add_argument('--validate-resume-epoch', action='store_true')
    parser.add_argument('--max-model-num', type=int, default=1,
                        help='max models num to save ')
    parser.add_argument('--max-epoch', type=int, default=400,
                        help='max training epoch')
    parser.add_argument('--val-epoch', type=int, default=5,
                        help='the num of steps to log training information')
    parser.add_argument('--val-start', type=int, default=5,
                        help='the epoch start to val')
    parser.add_argument('--save-val-predictions', action='store_true')
    parser.add_argument('--unlabel-start', type=int, default=5,
                        help='the epoch start to unlabel')
    parser.add_argument('--device', default='0', help='assign device')
    parser.add_argument('--num-workers', type=int, default=0,
                        help='the num of training process')
    parser.add_argument('--is-gray', type=bool, default=False,
                        help='whether the input image is gray')
    parser.add_argument('--crop-size', type=int, default=512,
                        help='the crop size of the train image')
    parser.add_argument('--downsample-ratio', type=int, default=16,
                        help='downsample ratio')
    parser.add_argument('--use-background', type=bool, default=True,
                        help='whether to use background modelling')
    parser.add_argument('--sigma', type=float, default=8.0,
                        help='sigma for likelihood')
    parser.add_argument('--background-ratio', type=float, default=0.15,
                        help='background ratio')
    parser.add_argument('--noise-suppression', type=float, choices=(0.0, 1.0), default=1.0)
    parser.add_argument('--point-noise-ratio', type=float, default=0.0)
    parser.add_argument('--point-noise-seed', type=int, default=2026)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    if not 0 <= args.point_noise_ratio <= 1:
        parser.error('--point-noise-ratio must be between 0 and 1')
    if args.num_reference_vectors < 2:
        parser.error('--num-reference-vectors must be at least 2')
    return args


if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.strip()  # set vis gpu
    torch.backends.cudnn.benchmark = args.seed is None
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
    if args.trainer == 'regression':
        from utils.regression_trainer import RegTrainer
    else:
        from utils.regression_trainer_Lcount import RegTrainer
    trainer = RegTrainer(args)
    trainer.setup()
    trainer.train()

