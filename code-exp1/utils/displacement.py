import torch
from einops import rearrange
import random

def ABD_R(outputs1_max, outputs2_max, volume_batch, volume_batch_strong, outputs1_unlabel, outputs2_unlabel, args):
    # ABD-R Bidirectional Displacement Patch
    patches_1 = rearrange(outputs1_max[args.labeled_bs:], 'b (h p1) (w p2)->b (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    patches_2 = rearrange(outputs2_max[args.labeled_bs:], 'b (h p1) (w p2)->b (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    image_patch_1 = rearrange(volume_batch.squeeze(1)[args.labeled_bs:], 'b  (h p1) (w p2) -> b (h w)(p1 p2) ', p1=args.patch_size, p2=args.patch_size)
    image_patch_2 = rearrange(volume_batch_strong.squeeze(1)[args.labeled_bs:], 'b  (h p1) (w p2) -> b (h w)(p1 p2) ', p1=args.patch_size, p2=args.patch_size)
    patches_mean_1 = torch.mean(patches_1.detach(), dim=2)  # 原版得分：保留用于选最差块 argmin
    patches_mean_2 = torch.mean(patches_2.detach(), dim=2)

    # [MOD] 极简改动 1：计算每个 Patch 的前景像素占比，仅对 Top-n 供体得分加前景偏置
    fg_bias = getattr(args, 'fg_bias', 0.2)
    fg_thresh = getattr(args, 'fg_thresh', 0.01)
    fg_patches_1 = rearrange((torch.argmax(outputs1_unlabel.detach(), dim=1) > 0).float(), 'b (h p1) (w p2)->b (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    fg_patches_2 = rearrange((torch.argmax(outputs2_unlabel.detach(), dim=1) > 0).float(), 'b (h p1) (w p2)->b (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    fg_ratio_1 = torch.mean(fg_patches_1, dim=2)
    fg_ratio_2 = torch.mean(fg_patches_2, dim=2)
    patches_topn_score_1 = patches_mean_1 + fg_bias * (fg_ratio_1 > fg_thresh).float()
    patches_topn_score_2 = patches_mean_2 + fg_bias * (fg_ratio_2 > fg_thresh).float()

    patches_outputs_1 = rearrange(outputs1_unlabel, 'b c (h p1) (w p2)->b c (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    patches_outputs_2 = rearrange(outputs2_unlabel, 'b c (h p1) (w p2)->b c (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    patches_mean_outputs_1 = torch.mean(patches_outputs_1.detach(), dim=3).permute(0, 2, 1)
    patches_mean_outputs_2 = torch.mean(patches_outputs_2.detach(), dim=3).permute(0, 2, 1)

    # [MOD] 用前景加分后的得分选 Top-n 供体候选池
    patches_mean_1_top4_values, patches_mean_1_top4_indices = patches_topn_score_1.topk(args.top_num, dim=1)
    patches_mean_2_top4_values, patches_mean_2_top4_indices = patches_topn_score_2.topk(args.top_num, dim=1)
    for i in range(args.labeled_bs):
        kl_similarities_1 = torch.empty(args.top_num)
        kl_similarities_2 = torch.empty(args.top_num)
        b = torch.argmin(patches_mean_1[i].detach(), dim=0)
        d = torch.argmin(patches_mean_2[i].detach(), dim=0)
        patches_mean_outputs_min_1 = patches_mean_outputs_1[i, b, :]
        patches_mean_outputs_min_2 = patches_mean_outputs_2[i, d, :]
        patches_mean_outputs_top4_1 = patches_mean_outputs_1[i, patches_mean_1_top4_indices[i, :], :]
        patches_mean_outputs_top4_2 = patches_mean_outputs_2[i, patches_mean_2_top4_indices[i, :], :]

        for j in range(args.top_num):
            kl_similarities_1[j] = torch.nn.functional.kl_div(patches_mean_outputs_top4_1[j].softmax(dim=-1).log(), patches_mean_outputs_min_2.softmax(dim=-1), reduction='sum')
            kl_similarities_2[j] = torch.nn.functional.kl_div(patches_mean_outputs_top4_2[j].softmax(dim=-1).log(), patches_mean_outputs_min_1.softmax(dim=-1), reduction='sum')

        a = torch.argmin(kl_similarities_1.detach(), dim=0, keepdim=False)
        c = torch.argmin(kl_similarities_2.detach(), dim=0, keepdim=False)
        a_ori = patches_mean_1_top4_indices[i, a]
        c_ori = patches_mean_2_top4_indices[i, c]

        max_patch_1 = image_patch_2[i][c_ori]
        image_patch_1[i][b] = max_patch_1
        max_patch_2 = image_patch_1[i][a_ori]
        image_patch_2[i][d] = max_patch_2

    image_patch = torch.cat([image_patch_1, image_patch_2], dim=0)
    image_patch_last = rearrange(image_patch, 'b (h w)(p1 p2) -> b  (h p1) (w p2)', h=args.h_size, w=args.w_size, p1=args.patch_size, p2=args.patch_size)
    return image_patch_last

def ABD_R_BCP(out_max_1, out_max_2, net_input_1, net_input_2, out_1, out_2, args):
    patches_1 = rearrange(out_max_1, 'b (h p1) (w p2)->b (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    patches_2 = rearrange(out_max_2, 'b (h p1) (w p2)->b (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    image_patch_1 = rearrange(net_input_1.squeeze(1), 'b  (h p1) (w p2) -> b (h w)(p1 p2) ', p1=args.patch_size, p2=args.patch_size)
    image_patch_2 = rearrange(net_input_2.squeeze(1), 'b  (h p1) (w p2) -> b (h w)(p1 p2) ', p1=args.patch_size, p2=args.patch_size)

    patches_mean_1 = torch.mean(patches_1.detach(), dim=2)  # 原版得分：保留用于选最差块 argmin
    patches_mean_2 = torch.mean(patches_2.detach(), dim=2)

    # [MOD] 极简改动 1：计算每个 Patch 的前景像素占比，仅对供体选块加前景偏置
    fg_bias = getattr(args, 'fg_bias', 0.2)
    fg_thresh = getattr(args, 'fg_thresh', 0.01)
    fg_patches_1 = rearrange((torch.argmax(out_1.detach(), dim=1) > 0).float(), 'b (h p1) (w p2)->b (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    fg_patches_2 = rearrange((torch.argmax(out_2.detach(), dim=1) > 0).float(), 'b (h p1) (w p2)->b (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    fg_ratio_1 = torch.mean(fg_patches_1, dim=2)
    fg_ratio_2 = torch.mean(fg_patches_2, dim=2)
    patches_topn_score_1 = patches_mean_1 + fg_bias * (fg_ratio_1 > fg_thresh).float()
    patches_topn_score_2 = patches_mean_2 + fg_bias * (fg_ratio_2 > fg_thresh).float()

    patches_outputs_1 = rearrange(out_1, 'b c (h p1) (w p2)->b c (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    patches_outputs_2 = rearrange(out_2, 'b c (h p1) (w p2)->b c (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    patches_mean_outputs_1 = torch.mean(patches_outputs_1.detach(), dim=3).permute(0, 2, 1)
    patches_mean_outputs_2 = torch.mean(patches_outputs_2.detach(), dim=3).permute(0, 2, 1)

    # [MOD] 用前景加分后的得分选 Top-n 供体候选池
    patches_mean_1_top4_values, patches_mean_1_top4_indices = patches_topn_score_1.topk(args.top_num, dim=1)
    patches_mean_2_top4_values, patches_mean_2_top4_indices = patches_topn_score_2.topk(args.top_num, dim=1)

    for i in range(args.labeled_bs):
        if random.random() < 0.5:
            kl_similarities_1 = torch.empty(args.top_num)
            kl_similarities_2 = torch.empty(args.top_num)
            b = torch.argmin(patches_mean_1[i].detach(), dim=0)
            d = torch.argmin(patches_mean_2[i].detach(), dim=0)
            patches_mean_outputs_min_1 = patches_mean_outputs_1[i, b, :]
            patches_mean_outputs_min_2 = patches_mean_outputs_2[i, d, :]

            patches_mean_outputs_top4_1 = patches_mean_outputs_1[i, patches_mean_1_top4_indices[i, :], :]
            patches_mean_outputs_top4_2 = patches_mean_outputs_2[i, patches_mean_2_top4_indices[i, :], :]

            for j in range(args.top_num):
                kl_similarities_1[j] = torch.nn.functional.kl_div(patches_mean_outputs_top4_1[j].softmax(dim=-1).log(), patches_mean_outputs_min_2.softmax(dim=-1), reduction='sum')
                kl_similarities_2[j] = torch.nn.functional.kl_div(patches_mean_outputs_top4_2[j].softmax(dim=-1).log(), patches_mean_outputs_min_1.softmax(dim=-1), reduction='sum')

            a = torch.argmin(kl_similarities_1.detach(), dim=0, keepdim=False)
            c = torch.argmin(kl_similarities_2.detach(), dim=0, keepdim=False)

            a_ori = patches_mean_1_top4_indices[i, a]
            c_ori = patches_mean_2_top4_indices[i, c]

            max_patch_1 = image_patch_2[i][c_ori]
            image_patch_1[i][b] = max_patch_1
            max_patch_2 = image_patch_1[i][a_ori]
            image_patch_2[i][d] = max_patch_2
        else:
            # [MOD] 选供体块 (a, c) 用前景加分，选待替换最差块 (b, d) 保持原版 patches_mean
            a = torch.argmax(patches_topn_score_1[i].detach(), dim=0)
            b = torch.argmin(patches_mean_1[i].detach(), dim=0)
            c = torch.argmax(patches_topn_score_2[i].detach(), dim=0)
            d = torch.argmin(patches_mean_2[i].detach(), dim=0)

            max_patch_1 = image_patch_2[i][c]
            image_patch_1[i][b] = max_patch_1
            max_patch_2 = image_patch_1[i][a]
            image_patch_2[i][d] = max_patch_2
    image_patch = torch.cat([image_patch_1, image_patch_2], dim=0)
    image_patch_last = rearrange(image_patch, 'b (h w)(p1 p2) -> b  (h p1) (w p2)', h=args.h_size, w=args.w_size, p1=args.patch_size, p2=args.patch_size)
    return image_patch_last

def ABD_I(outputs1_max, outputs2_max, volume_batch, volume_batch_strong, label_batch, label_batch_strong, args):
    # ABD-I Bidirectional Displacement Patch（有标签分支保持原样不变）
    patches_supervised_1 = rearrange(outputs1_max[:args.labeled_bs], 'b (h p1) (w p2)->b (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    patches_supervised_2 = rearrange(outputs2_max[:args.labeled_bs], 'b (h p1) (w p2)->b (h w) (p1 p2)', p1=args.patch_size, p2=args.patch_size)
    image_patch_supervised_1 = rearrange(volume_batch.squeeze(1)[:args.labeled_bs], 'b  (h p1) (w p2) -> b (h w)(p1 p2) ', p1=args.patch_size, p2=args.patch_size)
    image_patch_supervised_2 = rearrange(volume_batch_strong.squeeze(1)[:args.labeled_bs], 'b  (h p1) (w p2) -> b (h w)(p1 p2) ', p1=args.patch_size, p2=args.patch_size)
    label_patch_supervised_1 = rearrange(label_batch[:args.labeled_bs], 'b  (h p1) (w p2) -> b (h w)(p1 p2) ', p1=args.patch_size, p2=args.patch_size)
    label_patch_supervised_2 = rearrange(label_batch_strong[:args.labeled_bs], 'b  (h p1) (w p2) -> b (h w)(p1 p2) ', p1=args.patch_size, p2=args.patch_size)
    patches_mean_supervised_1 = torch.mean(patches_supervised_1.detach(), dim=2)
    patches_mean_supervised_2 = torch.mean(patches_supervised_2.detach(), dim=2)
    e = torch.argmax(patches_mean_supervised_1.detach(), dim=1)
    f = torch.argmin(patches_mean_supervised_1.detach(), dim=1)
    g = torch.argmax(patches_mean_supervised_2.detach(), dim=1)
    h = torch.argmin(patches_mean_supervised_2.detach(), dim=1)
    for i in range(args.labeled_bs):
        if random.random() < 0.5:
            min_patch_supervised_1 = image_patch_supervised_2[i][h[i]]
            image_patch_supervised_1[i][e[i]] = min_patch_supervised_1
            min_patch_supervised_2 = image_patch_supervised_1[i][f[i]]
            image_patch_supervised_2[i][g[i]] = min_patch_supervised_2

            min_label_supervised_1 = label_patch_supervised_2[i][h[i]]
            label_patch_supervised_1[i][e[i]] = min_label_supervised_1
            min_label_supervised_2 = label_patch_supervised_1[i][f[i]]
            label_patch_supervised_2[i][g[i]] = min_label_supervised_2
    image_patch_supervised = torch.cat([image_patch_supervised_1, image_patch_supervised_2], dim=0)
    image_patch_supervised_last = rearrange(image_patch_supervised, 'b (h w)(p1 p2) -> b  (h p1) (w p2)', h=args.h_size, w=args.w_size, p1=args.patch_size, p2=args.patch_size)
    label_patch_supervised = torch.cat([label_patch_supervised_1, label_patch_supervised_2], dim=0)
    label_patch_supervised_last = rearrange(label_patch_supervised, 'b (h w)(p1 p2) -> b  (h p1) (w p2)', h=args.h_size, w=args.w_size, p1=args.patch_size, p2=args.patch_size)
    return image_patch_supervised_last, label_patch_supervised_last
