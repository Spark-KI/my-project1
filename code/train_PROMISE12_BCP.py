import argparse
import logging
import os
import random
import shutil
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloaders.promise12 import Promise12
from networks.net_factory import BCP_net
from utils import losses
from utils import ramps
from val_2D import test_single_volume_promise

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='/home/xuminghao/Datasets/promise12')
parser.add_argument('--exp', type=str, default='train_PROMISE12_BCP')
parser.add_argument('--model', type=str, default='unet')
parser.add_argument('--pre_iterations', type=int, default=10000)
parser.add_argument('--max_iterations', type=int, default=30000)
parser.add_argument('--batch_size', type=int, default=12)
parser.add_argument('--labeled_bs', type=int, default=6)
parser.add_argument('--labeled_num', type=int, default=7)
parser.add_argument('--num_classes', type=int, default=2)
parser.add_argument('--base_lr', type=float, default=0.01)
parser.add_argument('--seed', type=int, default=1337)
parser.add_argument('--deterministic', type=int, default=1)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--u_weight', type=float, default=0.5)
parser.add_argument('--consistency', type=float, default=0.1)
parser.add_argument('--consistency_rampup', type=float, default=200.0)
parser.add_argument('--patch_size', type=int, default=56)
parser.add_argument('--top_num', type=int, default=4)
parser.add_argument('--h_size', type=int, default=4)
parser.add_argument('--w_size', type=int, default=4)
parser.add_argument('--num', type=int, default=1)
args = parser.parse_args()
dice_loss = losses.DiceLoss(n_classes=args.num_classes)


def get_current_consistency_weight(epoch):
    return 5 * args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


def generate_mask(img):
    batch_size, _, height, width = img.shape
    loss_mask = torch.ones(batch_size, height, width, device=img.device)
    mask = torch.ones(height, width, device=img.device)
    patch_h, patch_w = int(height * 2 / 3), int(width * 2 / 3)
    top = np.random.randint(0, height - patch_h)
    left = np.random.randint(0, width - patch_w)
    mask[top:top + patch_h, left:left + patch_w] = 0
    loss_mask[:, top:top + patch_h, left:left + patch_w] = 0
    return mask.long(), loss_mask.long()


def mix_loss(output, img_l, patch_l, mask, l_weight=1.0, u_weight=0.5, unlab=False):
    ce = nn.CrossEntropyLoss(reduction='none')
    img_l, patch_l = img_l.long(), patch_l.long()
    output_soft = F.softmax(output, dim=1)
    image_weight, patch_weight = (u_weight, l_weight) if unlab else (l_weight, u_weight)
    patch_mask = 1 - mask
    dice = dice_loss(output_soft, img_l.unsqueeze(1), mask.unsqueeze(1)) * image_weight
    dice += dice_loss(output_soft, patch_l.unsqueeze(1), patch_mask.unsqueeze(1)) * patch_weight
    ce_loss = image_weight * (ce(output, img_l) * mask).sum() / (mask.sum() + 1e-16)
    ce_loss += patch_weight * (ce(output, patch_l) * patch_mask).sum() / (patch_mask.sum() + 1e-16)
    return dice, ce_loss


def get_pseudo(output):
    return torch.argmax(torch.softmax(output, dim=1).detach(), dim=1)


def load_net(net, path):
    state = torch.load(path, map_location='cpu')
    net.load_state_dict(state['net'] if isinstance(state, dict) and 'net' in state else state)


def save_net_opt(net, optimizer, path):
    torch.save({'net': net.state_dict(), 'opt': optimizer.state_dict()}, path)


def make_loader(args, mode):
    dataset = Promise12(args.root_path, mode=mode, out_size=224)
    if mode == 'train':
        labeled = {3: 101, 7: 202, 35: 1012}.get(args.labeled_num)
        if labeled is None or labeled > len(dataset):
            raise ValueError('labeled_num must be 3, 7, or 35 and fit the training slice count')
        if args.batch_size <= args.labeled_bs or args.labeled_bs < 2 or args.labeled_bs % 2:
            raise ValueError('batch_size must exceed an even labeled_bs >= 2')
        from dataloaders.dataset import TwoStreamBatchSampler
        sampler = TwoStreamBatchSampler(list(range(labeled)), list(range(labeled, len(dataset))),
                                        args.batch_size, args.batch_size - args.labeled_bs)
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=4, pin_memory=True,
                            worker_init_fn=lambda worker_id: random.seed(args.seed + worker_id))
    else:
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    return dataset, loader


def pre_train(args, snapshot_path):
    model = BCP_net(in_chns=1, class_num=args.num_classes)
    dataset, trainloader = make_loader(args, 'train')
    valset, valloader = make_loader(args, 'val')
    optimizer = optim.SGD(model.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=0.0001)
    writer = SummaryWriter(snapshot_path + '/log')
    best = 0.0
    iteration = 0
    model.train()
    for _ in tqdm(range(args.pre_iterations + 1), ncols=70):
        for batch in trainloader:
            image, label = batch['image'].cuda(), batch['mask'].cuda()
            half = args.labeled_bs // 2
            img_a, img_b = image[:half], image[half:args.labeled_bs]
            lab_a, lab_b = label[:half], label[half:args.labeled_bs]
            mask, loss_mask = generate_mask(img_a)
            mixed_img = img_a * mask + img_b * (1 - mask)
            mixed_label = lab_a * mask + lab_b * (1 - mask)
            output = model(mixed_img)
            d_loss, c_loss = mix_loss(output, lab_a, lab_b, loss_mask, u_weight=1.0, unlab=True)
            loss = (d_loss + c_loss) / 2
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            iteration += 1
            writer.add_scalar('train/loss', loss.item(), iteration)
            logging.info('pre_train iteration %d loss %.6f', iteration, loss.item())
            if iteration % 200 == 0:
                model.eval()
                scores = []
                with torch.no_grad():
                    for val in valloader:
                        scores.extend(test_single_volume_promise(val['image'], val['mask'], model, args.num_classes))
                performance = float(np.mean(scores)) if scores else 0.0
                writer.add_scalar('val/dice', performance, iteration)
                if performance > best:
                    best = performance
                    save_net_opt(model, optimizer, os.path.join(snapshot_path, args.model + '_best_model.pth'))
                model.train()
            if iteration >= args.pre_iterations:
                writer.close(); return
    writer.close()


def self_train(args, pre_path, snapshot_path):
    labeled_half = args.labeled_bs // 2
    unlabeled_half = (args.batch_size - args.labeled_bs) // 2
    model1 = BCP_net(in_chns=1, class_num=args.num_classes)
    model2 = BCP_net(in_chns=1, class_num=args.num_classes)
    ema = BCP_net(in_chns=1, class_num=args.num_classes, ema=True)
    pre_model = os.path.join(pre_path, args.model + '_best_model.pth')
    load_net(model1, pre_model); load_net(model2, pre_model); load_net(ema, pre_model)
    opt1 = optim.SGD(model1.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=0.0001)
    opt2 = optim.SGD(model2.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=0.0001)
    dataset, trainloader = make_loader(args, 'train')
    valset, valloader = make_loader(args, 'val')
    writer = SummaryWriter(snapshot_path + '/log')
    best1 = best2 = 0.0
    iteration = 0
    for _ in tqdm(range(args.max_iterations + 1), ncols=70):
        for batch in trainloader:
            image, label = batch['image'].cuda(), batch['mask'].cuda()
            image_s, label_s = batch['image_strong'].cuda(), batch['mask_strong'].cuda()
            img_a, img_b = image[:labeled_half], image[labeled_half:args.labeled_bs]
            u_a, u_b = image[args.labeled_bs:args.labeled_bs + unlabeled_half], image[args.labeled_bs + unlabeled_half:]
            lab_a, lab_b = label[:labeled_half], label[labeled_half:args.labeled_bs]
            img_as, img_bs = image_s[:labeled_half], image_s[labeled_half:args.labeled_bs]
            ua_s, ub_s = image_s[args.labeled_bs:args.labeled_bs + unlabeled_half], image_s[args.labeled_bs + unlabeled_half:]
            lab_as, lab_bs = label_s[:labeled_half], label_s[labeled_half:args.labeled_bs]
            with torch.no_grad():
                pseudo_a, pseudo_b = get_pseudo(ema(u_a)), get_pseudo(ema(u_b))
                pseudo_as, pseudo_bs = get_pseudo(ema(ua_s)), get_pseudo(ema(ub_s))
            mask, loss_mask = generate_mask(img_a)
            unl1 = u_a * mask + img_a * (1 - mask)
            labmix1 = img_b * mask + u_b * (1 - mask)
            unl2 = ua_s * mask + img_as * (1 - mask)
            labmix2 = img_bs * mask + ub_s * (1 - mask)
            out_u1, out_l1 = model1(unl1), model1(labmix1)
            out_u2, out_l2 = model2(unl2), model2(labmix2)
            d_u1, c_u1 = mix_loss(out_u1, pseudo_a, lab_a, loss_mask, u_weight=args.u_weight, unlab=True)
            d_l1, c_l1 = mix_loss(out_l1, lab_b, pseudo_b, loss_mask, u_weight=args.u_weight)
            d_u2, c_u2 = mix_loss(out_u2, pseudo_as, lab_as, loss_mask, u_weight=args.u_weight, unlab=True)
            d_l2, c_l2 = mix_loss(out_l2, lab_bs, pseudo_bs, loss_mask, u_weight=args.u_weight)
            loss1 = (d_u1 + c_u1 + d_l1 + c_l1) / 2
            loss2 = (d_u2 + c_u2 + d_l2 + c_l2) / 2
            loss = loss1 + loss2
            opt1.zero_grad(); opt2.zero_grad(); loss.backward(); opt1.step(); opt2.step()
            with torch.no_grad():
                alpha = min(1 - 1 / (iteration + 1), 0.99)
                for p_ema, p in zip(ema.parameters(), model1.parameters()):
                    p_ema.data.mul_(alpha).add_(p.data, alpha=1-alpha)
            iteration += 1
            weight = get_current_consistency_weight(iteration // 150)
            writer.add_scalar('train/loss', loss.item(), iteration)
            writer.add_scalar('train/model1_loss', loss1.item(), iteration)
            writer.add_scalar('train/model2_loss', loss2.item(), iteration)
            logging.info('self_train iteration %d loss %.6f model1 %.6f model2 %.6f', iteration, loss.item(), loss1.item(), loss2.item())
            if iteration > 0 and iteration % 200 == 0:
                for idx, model in enumerate((model1, model2), 1):
                    model.eval(); scores = []
                    with torch.no_grad():
                        for val in valloader:
                            scores.extend(test_single_volume_promise(val['image'], val['mask'], model, args.num_classes))
                    score = float(np.mean(scores)) if scores else 0.0
                    writer.add_scalar('val/model%d_dice' % idx, score, iteration)
                    if idx == 1 and score > best1:
                        best1 = score; torch.save(model.state_dict(), os.path.join(snapshot_path, args.model + '_best_model1.pth'))
                    if idx == 2 and score > best2:
                        best2 = score; torch.save(model.state_dict(), os.path.join(snapshot_path, args.model + '_best_model2.pth'))
                    model.train()
            if iteration >= args.max_iterations:
                writer.close(); return
    writer.close()


def main():
    if args.batch_size % 2:
        raise ValueError('batch_size must be even')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    cudnn.deterministic = bool(args.deterministic); cudnn.benchmark = not bool(args.deterministic)
    code_dir = os.path.dirname(os.path.abspath(__file__))
    model_root = os.path.join(os.path.dirname(code_dir), 'model', os.path.basename(code_dir), 'BCP')
    experiment = os.path.join(model_root, 'PROMISE12_{}_labeled{}_num{}'.format(args.exp, args.labeled_num, args.num))
    pre_path, self_path = os.path.join(experiment, 'pre_train'), os.path.join(experiment, 'self_train')
    os.makedirs(pre_path, exist_ok=True); os.makedirs(self_path, exist_ok=True)
    shutil.copy(os.path.abspath(__file__), experiment)
    logging.basicConfig(filename=os.path.join(experiment, 'log.txt'), level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info('%s', args)
    pre_train(args, pre_path)
    self_train(args, pre_path, self_path)

if __name__ == '__main__':
    main()
