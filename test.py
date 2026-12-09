import torch
import os
import time
import numpy as np
from datasets.crowd_semi import Crowd
#from models.vgg import vgg19_trans
from models.convnext import convnext_tiny
#from models.convnextwuagentTRmask import convnext_tiny
import argparse
import math
from glob import glob
from datetime import datetime

args = None


def parse_args():
    parser = argparse.ArgumentParser(description='Test ')
    parser.add_argument('--data-dir', default='./data/flower',
                        help='training data directory')
    parser.add_argument('--save-dir', default='',
                        help='model directory')
    parser.add_argument('--device', default='0', help='assign device')
    parser.add_argument('--test-dir', help='directory containing test JPG and NPY pairs')
    parser.add_argument('--checkpoint', help='validation-selected model weights')
    parser.add_argument('--no-density-plots', action='store_true')

    args = parser.parse_args()
    return args

###20251204
if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.strip()  # set vis gpu

    test_dir = args.test_dir or os.path.join(args.data_dir, 'test')
    datasets = Crowd(test_dir, 512, 8, is_gray=False, method='val')
    if not len(datasets):
        raise ValueError(f'No test JPG files in {test_dir}')
    dataloader = torch.utils.data.DataLoader(datasets, 1, shuffle=False,
                                             num_workers=0, pin_memory=False)

    model_path = args.checkpoint or os.path.join(
        args.save_dir, "best_model_epoch_340_mse_10.55_mae_7.28.pth"
    )
    device = torch.device('cuda')
    weights = torch.load(model_path, map_location='cpu')
    model = convnext_tiny(num_reference_vectors=weights['memory_list'].shape[0])
    model.load_state_dict(weights)
    model.to(device)
    model.eval()
    dummy = torch.randn(1, 3, 512, 512).to(device)

    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy)

    torch.cuda.synchronize()
    epoch_minus = []
    log_list = []
    inference_times = []



    for inputs, count, name in dataloader:
        inputs = inputs.to(device)
        b, c, h, w = inputs.shape
        h, w = int(h), int(w)
        assert b == 1, 'the batch size should equal to 1 in validation mode'
        input_list = []
        c_size = args.tile_size
        if h >= c_size or w >= c_size:
            h_stride = int(math.ceil(1.0 * h / c_size))
            w_stride = int(math.ceil(1.0 * w / c_size))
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
                    output = model(input)[0]
                    pre_count += torch.sum(output)

            pred_count = pre_count.item()
            gt_count = count[0].item()


            print(f"{name[0]} - GT: {gt_count:.1f}, Pred: {pred_count:.1f}")

            res = count[0].item() - pre_count.item()
            epoch_minus.append(res)
        else:
            with torch.set_grad_enabled(False):

                torch.cuda.synchronize()
                start_time = time.time()

                outputs,_,_ = model(inputs)

                torch.cuda.synchronize()
                end_time = time.time()

            inference_time = end_time - start_time
            inference_times.append(inference_time)

            pred_count = torch.sum(outputs).item()

            gt_count = count[0].item()

            print(f"{name[0]} - GT: {gt_count:.1f}, Pred: {pred_count:.1f}")


            res = count[0].item() - pred_count

            epoch_minus.append(res)

            if args.no_density_plots:
                continue
            import matplotlib.pyplot as plt

            os.makedirs('', exist_ok=True)
            density_map = outputs.squeeze().cpu().numpy()
            plt.imshow(density_map, cmap='jet')
                #plt.title(f"GT: {count[0].item():.1f}  Pred: {pred_count:.1f}")
            plt.axis('off')
            plt.savefig(f"{name[0].split('.')[0]}_density.png", bbox_inches='tight', pad_inches=0)
            plt.close()


    epoch_minus = np.array(epoch_minus)
    mse = np.sqrt(np.mean(np.square(epoch_minus)))
    mae = np.mean(np.abs(epoch_minus))
    log_str = ('model_name {},'' mae {},'' rmse {},').format(os.path.basename(model_path), mae, mse)
    log_list.append(log_str)
    print(log_str)

    date_str = datetime.strftime(datetime.now(), '%m%d-%H%M%S')
    with open(os.path.join(args.save_dir, 'test_results_{}.txt'.format(date_str)), 'w') as f:
        for log_str in log_list:
            f.write(log_str + '\n')

