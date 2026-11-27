import numpy as np
import torch
import tqdm
import random
from functools import partial
import torch.nn as nn
import torch.nn.functional as F
from timm.loss import  SoftTargetCrossEntropy
from timm.data import Mixup
# from webencodings import labels

import utils
from parser_cifar import get_args as get_cifar_args
from parser_imagenette import get_args as get_imagenette_args
from parser_imagenet import get_args as get_imagenet_args
from auto_LiRPA.utils import MultiAverageMeter
from utils import *
from torch.autograd import Variable
from pgd import evaluate_pgd,evaluate_CW,evaluate_fgsm
from evaluate import evaluate_aa
from auto_LiRPA.utils import logger
from datetime import datetime

from torchsummary import summary
import torchvision.models as models
import math
import os
import copy



# get_args
args = get_cifar_args()
imagenette_args = get_imagenette_args()
imagenet_args = get_imagenet_args()

if args.dataset == 'imagenette':
    args = imagenette_args
elif args.dataset == 'imagenet':
    print(f'dataset={args.dataset}')
    args = imagenet_args
    # args.data_dir = '/data/zqh/DR-MoE/data/Imagenet/'
    args.data_dir = '/Your_data_path'
# NAT/AT 


# out_dir
args.out_dir = f"model-{args.model}/dataset-{args.dataset}]==="
if args.ema:
    args.out_dir = args.out_dir+f"+ema"
args.out_dir = args.out_dir +"/seed"+str(args.seed)
if args.scratch:
    args.out_dir = args.out_dir + "_no_pretrained"
if args.load:
    args.out_dir = args.out_dir + "_load"
args.out_dir = args.out_dir + "/weight_decay_{:.6f}/".format(
        args.weight_decay)+ "drop_rate_{:.6f}/".format(args.drop_rate)
print(f'args.out_dir= {args.out_dir}')
os.makedirs(args.out_dir,exist_ok=True)

# log_file
logfile = os.path.join(args.out_dir, 'log_{}.log'.format(datetime.now().strftime('%b%d|%H:%M:%S')))
file_handler = logging.FileHandler(logfile)
file_handler.setFormatter(logging.Formatter('%(levelname)-8s %(asctime)-12s %(message)s'))
logger.addHandler(file_handler)
logger.info(args)

np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)

resize_size = args.resize
crop_size = args.crop

if args.dataset == 'cifar':
    num_classes = 10
elif args.dataset=='cifar100':
    num_classes = 100
elif args.dataset=='imagenette':
    num_classes = 10
elif args.dataset=='imagenet':
    num_classes = 1000
   
else:
    raise NotImplementedError
print(f'args.center_mode={args.center_mode}')
# ViT——variation加载
def vit_model_variation():
    def build(model_func):
        model = model_func(
            pretrained=not args.scratch,
            img_size=crop_size,
            num_classes=num_classes,
            patch_size=args.patch,
            region_num=args.region_num,
            attn_pooling=args.attn_pooling,
            pre_softmax=args.pre_softmax,
            shift_region=args.shift_region,
            insert=args.insert,
            add_rate=args.add_rate,
            center_mode=args.center_mode,
            args=args
        ).cuda()

        model = nn.DataParallel(model)
        logger.info(f'Model {model}')
        return model

    if args.model == "vit_base_patch16_224":
        from model_for_cifar.vit import vit_base_patch16_224
        return build(vit_base_patch16_224)

    elif args.model == "vit_base_patch16_224_in21k":
        from model_for_cifar.vit import vit_base_patch16_224_in21k
        return build(vit_base_patch16_224_in21k)

    elif args.model == "vit_small_patch16_224":
        if args.dataset == 'imagenette':
            from model_for_cifar.vit import vit_small_patch16_224
        else:
            from model_for_cifar.vit import vit_small_patch16_224
        return build(vit_small_patch16_224)

    elif args.model == "deit_small_patch16_224":
        if args.dataset == 'imagenette':
            # from model_for_cifar.deit import deit_small_patch16_224
            
            from model_for_cifar.deit import deit_small_patch16_224
        else:
            print('here')
            from model_for_cifar.deit import deit_small_patch16_224
        model = build(deit_small_patch16_224)
        return model

    elif args.model == "deit_tiny_patch16_224":
        if args.dataset in ['imagenette', 'imagenet']:
            from model_for_cifar.deit import deit_tiny_patch16_224
        else:
            from model_for_cifar.deit import deit_tiny_patch16_224
        model = build(deit_tiny_patch16_224)

        return model

    else:
        raise ValueError("Model doesn't exist！")
model = vit_model_variation()





# 加载数据集
train_loader, test_loader= get_loaders(args)
print(f'数据加载成功')

# 干净eval
def evaluate_natural(args, model, test_loader, verbose=False):
    model.eval()
    with torch.no_grad():
        meter = MultiAverageMeter()
        test_loss = test_acc = test_n = 0
        def test_step(step, X_batch, y_batch):
            X, y = X_batch.cuda(), y_batch.cuda()
            output = model(X)
            loss = F.cross_entropy(output, y)
            meter.update('test_loss', loss.item(), y.size(0))
            meter.update('test_acc', (output.max(1)[1] == y).float().mean(), y.size(0))
        for step, (X_batch, y_batch) in enumerate(test_loader):
            test_step(step, X_batch, y_batch)
        logger.info('Evaluation clean:{}'.format(meter))
    return meter

# EMA
class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        # 初始化影子参数（兼容所有可训练参数）
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        # 更新影子参数（指数移动平均）
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_avg = self.decay * self.shadow[name] + (1 - self.decay) * param.data
                self.shadow[name] = new_avg.clone()

    def apply(self):
        # 将EMA参数应用至模型
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name])
if args.ema:
    ema = EMA(model, decay=0.999)  # 新增EMA初始化




model.train()
best_test_acc = 0.
best_test_adv_acc = 0.
epoch_s = 0
# opt
trainable_params = [p for p in model.parameters() if p.requires_grad]
# opt = torch.optim.SGD(model.parameters(), lr=args.lr_max, momentum=args.momentum, weight_decay=args.weight_decay)
opt = torch.optim.SGD(trainable_params, lr=args.lr_max, momentum=args.momentum, weight_decay=args.weight_decay)

print("trainable numel:", sum(p.numel() for p in model.parameters() if p.requires_grad))
for n,p in model.named_parameters():
    if p.requires_grad:
        print("TRAIN:", n, p.shape)
        break
names = [n for n,p in model.named_parameters() if p.requires_grad]
print("num trainable tensors:", len(names))
print("\n".join(names[:40]))


# load_ckpt
if args.load:
    print(f'args.load_path = {args.load_path}')
    checkpoint = torch.load(args.load_path)
    model.load_state_dict(checkpoint['state_dict'])
    epoch_s = checkpoint['epoch']
    opt.load_state_dict(checkpoint['opt'])
    try:
        opt.load_state_dict(checkpoint['opt'])
    except Exception as e:
        print("Warning: optimizer state load failed:", e)
        opt = torch.optim.SGD(model.parameters(), lr=args.lr_max, momentum=args.momentum, weight_decay=args.weight_decay)
    best_test_acc = checkpoint['best_test_acc']
    best_test_adv_acc = checkpoint['best_test_adv_acc']

# model adv train
def train_adv(args, model, ds_train, ds_test, logger):
    global best_test_acc
    global best_test_adv_acc

    if args.dataset == 'cifar':
        mu = torch.tensor(cifar10_mean).view(3, 1, 1).cuda()
        std = torch.tensor(cifar10_std).view(3, 1, 1).cuda()
    elif args.dataset == 'cifar100':
        mu = torch.tensor(cifar100_mean).view(3, 1, 1).cuda()
        std = torch.tensor(cifar100_std).view(3, 1, 1).cuda()
    elif args.dataset == 'imagenette' or args.dataset == 'imagenet':
        mu = torch.tensor(imagenet_mean).view(3, 1, 1).cuda()
        std = torch.tensor(imagenet_std).view(3, 1, 1).cuda()
    else:
        raise ValueError("Dataset doesn't exist！")

    upper_limit = ((1 - mu) / std).cuda()
    lower_limit = ((0 - mu) / std).cuda()

    epsilon_base = (args.epsilon) / std
    print(f'args.epsilon:{args.epsilon}')
    alpha = (args.alpha) / std


    # train_loader, test_loader
    train_loader, test_loader = ds_train, ds_test

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active :
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.labelsmoothvalue, num_classes=num_classes)

    if mixup_active:
        # criterion = SoftTargetCrossEntropy()
        criterion = nn.CrossEntropyLoss(reduction='none')
    else:
        criterion = nn.CrossEntropyLoss(reduction='none')

    steps_per_epoch = len(train_loader)
    if args.delta_init == 'previous':
        delta = torch.zeros(args.batch_size, 3, 32, 32).cuda()
    lr_steps = args.epochs * steps_per_epoch


    def lr_schedule_imagenet(t):
        """Warmup + Cosine Decay learning rate schedule for ImageNet/ViT."""
        # t: 当前 epoch（从 0 到 args.epochs-1）
        warmup_epochs = getattr(args, "warmup_epochs", 5)  # 默认 warmup 5 个 epoch
        min_lr_ratio = getattr(args, "min_lr_ratio", 0.01)  # 最低学习率比例（相对于 lr_max）

        if t < warmup_epochs:
            # Linear warmup
            lr = args.lr_max * float(t + 1) / float(warmup_epochs)
        else:
            # Cosine decay
            progress = (t - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr = args.lr_max * (min_lr_ratio + (1 - min_lr_ratio) * cosine_decay)

        return lr

    def lr_schedule(t):
        if t <= args.epochs-15:
            return args.lr_max
        elif t <= args.epochs-10:
            return args.lr_max*0.1
        else:
            return args.lr_max * 0.01
    def lr_schedule_reit(t):
        if t <5:
            return args.lr_max
        elif t <8:
            return args.lr_max*0.1
        else:
            return args.lr_max * 0.01

    val_clean_path = os.path.join(args.out_dir, 'val_acc_{}.txt'.format(datetime.now().strftime('%b%d|%H:%M:%S')))
    val_adv_path = os.path.join(args.out_dir, 'val_PGD10_{}.txt'.format(datetime.now().strftime('%b%d|%H:%M:%S')))


    epoch_pre = args.warm_up_epochs

    for epoch in tqdm.tqdm(range(epoch_s + 1, args.epochs + 1)):
        train_loss = 0
        train_acc = 0
        train_acc_clean = 0
        train_n = 0
        train_loss_rob = 0
        train_loss_align = 0
        train_adv_loss = 0


        def train_step(X, y, t, mixup_fn):
            model.train()
            if args.method == 'AT':
                X = X.cuda()
                y = y.cuda()
                if mixup_fn is not None:
                    X, y = mixup_fn(X, y)

                # PGD攻击
                def pgd_attack():
                    model.eval()
                    epsilon = epsilon_base.cuda()
                    delta = torch.zeros_like(X).cuda()

                    if args.delta_init == 'random':
                        delta = 0.001 * torch.randn(X.shape).cuda()
                        for i in range(len(epsilon)):
                            delta[:, i, :, :].uniform_(-epsilon[i][0][0].item(), epsilon[i][0][0].item())

                        delta.data = clamp(delta, lower_limit - X, upper_limit - X)

                    delta.requires_grad = True

                    for _ in range(args.attack_iters):

                        output = model(X + delta)

                        loss = torch.mean(criterion(output, y))


                        grad = torch.autograd.grad(loss, delta)[0].detach()  #

                        delta.data = clamp(delta + alpha * torch.sign(grad), -epsilon, epsilon)
                        delta.data = clamp(delta, lower_limit - X, upper_limit - X)


                    delta = delta.detach()
                    model.train()
                    return delta




                # clean output
                output_clean = model(X)
                loss_rob = torch.tensor(0)
                loss_align = torch.tensor(0)

                # clean AEA/clean AEA detach 
                # region_weights_clean =  model.module.get_region_weights().detach().cuda()
                region_weights_clean_nod = model.module.get_region_weights().cuda()
                region_weights_clean = region_weights_clean_nod.detach()
                # warm_up阶段
                if epoch <= epoch_pre:
                    output_adv = output_clean
                    clean_loss = adv_loss = torch.tensor(0)
                    
                    loss = torch.mean(criterion(output_clean, y))
                    
                # ADV阶段
                else:
                    # adv output
                    delta = pgd_attack()
                    X_adv = X + delta
                    output_adv = model(X_adv)

                    # base vit variation时
                    if -1 in args.insert: # 无ReMoE模块插入
                        clean_loss = criterion(output_clean, y)  # shape (B,)
                        adv_loss = criterion(output_adv, y)  # shape (B,)
                        loss = torch.mean(0.1 * clean_loss + 0.9 * adv_loss)  
                    # adv AEA/adv AEA detach 
                    else:
                        # region_weights_adv = model.module.get_region_weights().detach().cuda()
                        region_weights_adv_nod = model.module.get_region_weights().cuda()
                        region_weights_adv = region_weights_adv_nod.detach()
                        # print(f'region_weights_clean={region_weights_clean[0]}')
                        # print(f'region_weights_adv={region_weights_adv[0]}')
                        # Lrob-rate
                        clean_rate = args.clean_loss_rate
                        adv_rate = 1-args.gate_loss_rate-args.clean_loss_rate

                        # 计算区域差异 (B,1)
                        region_diff = torch.norm(region_weights_clean - region_weights_adv, p=1, dim=1).unsqueeze(1)  # (B,1)

                        lambda_s = 1
                        # 将差异映射到[0,1]区间的调整因子
                        max_diff = region_diff.max().clamp(min=1e-8)
                        normalized_diff = region_diff / max_diff  # (B,1)，范围[0,1]
                        alpha_ = torch.exp(-lambda_s * normalized_diff)  # (B,1)，区域差异越大，alpha越小
                        clean_denominator = clean_rate * alpha_ + adv_rate  # (B,1)
                        w_clean = (clean_rate * alpha_) / clean_denominator  # (B,1)
                        w_adv = adv_rate / clean_denominator  # (B,1)
                        dynamic_weights = torch.cat([w_clean, w_adv], dim=1).cuda()  # (B,2)
                        #print(f'dynamic_weights = {dynamic_weights}')

                        # Lrob
                        clean_loss = criterion(output_clean, y).unsqueeze(1)  # (B,1)
                        adv_loss = criterion(output_adv, y).unsqueeze(1)  # (B,1)

                        # Lalign
                        def fisher_wasserstein_alignment(x1, x2, alpha=0.5, eps=1e-8):
                            """
                            Fisher-Wasserstein对齐损失：结合信息几何与最优传输理论的向量对齐损失

                            参数:
                            x1, x2 (torch.Tensor): 输入向量，形状为(batch_size, k)
                            alpha (float): 平衡参数，范围[0,1]
                            eps (float): 数值稳定性常数
                            """
                            # 1. 计算余弦相似度（方向一致性）
                            cos_sim = torch.sum(x1 * x2, dim=-1) / (torch.norm(x1, dim=-1) * torch.norm(x2, dim=-1) + eps)
                            cos_sim = torch.clamp(cos_sim, -1.0 + eps, 1.0 - eps)

                            # # 2. 计算Fisher信息距离（基于分布曲率）
                            # fisher_dist = 0.5 * ((1 + cos_sim).log() + (1 - cos_sim).log()).abs()

                            # 3. 计算Wasserstein距离（最优传输距离）
                            wasserstein_dist = torch.acos(cos_sim)

                            # # 4. 融合两种距离测度
                            # combined_dist = alpha * fisher_dist + (1 - alpha) * wasserstein_dist

                            # 5. 缩放至与交叉熵相近的量级
                            scaled_loss = -torch.log(1 - wasserstein_dist / torch.pi + eps)

                            return scaled_loss.mean()
                        
                        # L = Lrob + Lalign/ L = Lrob
                        if epoch>=args.epochs-15 and args.epochs-15>0:
                            sample_loss = dynamic_weights[:, 0:1] * clean_loss + dynamic_weights[:, 1:2] * (adv_loss) # (B,1)
                            loss = torch.mean(sample_loss)  # 标量
                            loss_rob = loss
                            loss_align = fisher_wasserstein_alignment(region_weights_adv_nod, region_weights_clean)
                            loss = loss + args.align_rate * loss_align
                        else:
                            # 加权损失并求和
                            sample_loss = dynamic_weights[:, 0:1] * clean_loss + dynamic_weights[:, 1:2] * (adv_loss) # (B,1)
                            # # No_gating
                            # sample_loss = clean_rate * clean_loss +  adv_rate* (adv_loss) # (B,1)
                            loss = torch.mean(sample_loss)  # 标量
                            loss_rob = loss
                            loss_align = torch.tensor(0)

            elif args.method == 'TRADES':
                # nothing
                loss_rob = torch.tensor(0)
                loss_align = torch.tensor(0)
                
                X = X.cuda()
                y = y.cuda()
                batch_size = len(X)
                beta = 6.
                criterion_kl = nn.KLDivLoss(size_average=False)
                # if mixup_fn is not None:
                #     X, y = mixup_fn(X, y)
                if epoch <= epoch_pre:
                    model.train()
                    output_clean = logits = model(X)
                    output_adv = model(X)
                    loss = F.cross_entropy(logits, y)
                else:
                    model.eval()
                    epsilon = epsilon_base.cuda()
                    delta = torch.zeros_like(X).cuda()
                    if args.delta_init == 'random':
                        delta = 0.001 * torch.randn(X.shape).cuda()
                        for i in range(len(epsilon)):
                            delta = 0.001 * torch.randn(X.shape).cuda()
                            delta[:, i, :, :].uniform_(-epsilon[i][0][0].item(), epsilon[i][0][0].item())
                        delta.data = clamp(delta, lower_limit - X, upper_limit - X)
                    x_adv = X.detach() + delta.detach()
                    for _ in range(args.attack_iters):
                        x_adv.requires_grad_()
                        loss_kl = criterion_kl(F.log_softmax(model(x_adv), dim=1),
                                               F.softmax(model(X), dim=1))
                        grad = torch.autograd.grad(loss_kl, [x_adv])[0]
                        with torch.no_grad():
                            x_adv = x_adv.detach() + alpha * torch.sign(grad.detach())
                            x_adv = torch.min(torch.max(x_adv, X - epsilon), X + epsilon)
                            x_adv = torch.min(torch.max(x_adv, lower_limit), upper_limit)


                    model.train()
                    x_adv = Variable(x_adv, requires_grad=False)
                    output_clean = logits = model(X)
                    loss_natural = F.cross_entropy(logits, y)
                    output_adv = model(x_adv)
                    loss_robust = (1.0 / batch_size) * criterion_kl(F.log_softmax(output_adv, dim=1),
                                                                    F.softmax(output_clean, dim=1))
                    loss = loss_natural + beta * loss_robust
            


            elif args.method == 'ARD_PRM':

                X = X.cuda()
                y = y.cuda()

                lambda_ard = getattr(args, 'lambda_ard', 1.0)
                lambda_prm = getattr(args, 'lambda_prm', 1.0)

                loss_rob = torch.tensor(0)
                loss_align = torch.tensor(0)
                def build_region_indexs(img_size, patch_size, region_grid=2):
                    num_patch_per_row = img_size // patch_size
                    region_size = num_patch_per_row // region_grid
                    regions = []

                    for i in range(region_grid):
                        for j in range(region_grid):
                            region = []
                            for x in range(i * region_size, (i + 1) * region_size):
                                for y in range(j * region_size, (j + 1) * region_size):
                                    region.append(x * num_patch_per_row + y)
                            regions.append(region)

                    return regions
                Region_Indexs = build_region_indexs(
                    img_size=args.crop,     # 32
                    patch_size=args.patch,  # 4
                    region_grid=2           # 2x2 regions
                )


                def pgd_generate_adv(model, X, y, epsilon, alpha, attack_iters,
                     lower_limit, upper_limit, delta_init='random'):
                    model.eval()

                    delta = torch.zeros_like(X).cuda()

                    if delta_init == 'random':
                        delta.uniform_(-1.0, 1.0)
                        delta = clamp(delta, lower_limit - X, upper_limit - X)

                    x_adv = X + delta

                    for _ in range(attack_iters):
                        x_adv.requires_grad_()
                        logits = model(x_adv)
                        loss = F.cross_entropy(logits, y)
                        grad = torch.autograd.grad(loss, x_adv)[0]

                        with torch.no_grad():
                            x_adv = x_adv + alpha * torch.sign(grad)
                            x_adv = torch.min(torch.max(x_adv, X - epsilon), X + epsilon)
                            x_adv = torch.min(torch.max(x_adv, lower_limit), upper_limit)

                    model.train()
                    return x_adv.detach()
                # =========================================================
                # =============== Warm-up / Pretrain 阶段 =================
                # =========================================================
                if epoch <= epoch_pre:

                    # 1️⃣ clean forward（必须拿 patch）
                    output_clean, feat_clean, patch_clean = model(
                        X, return_patch=True
                    )
                    output_adv = output_clean

                    # 2️⃣ 分类损失
                    loss_ce = F.cross_entropy(output_clean, y)

                    # 3️⃣ Region-level 表征（提前让 Region 学结构）
                    loss_region = 0.0
                    for ridx in Region_Indexs:
                        ridx = torch.tensor(ridx, device=X.device)
                        clean_r = patch_clean[:, ridx, :].mean(dim=1)

                        # 👉 最小可行：intra-batch compactness
                        for c in y.unique():
                            mask = (y == c)
                            if mask.sum() < 2:
                                continue
                            proto = clean_r[mask].mean(dim=0, keepdim=True)
                            loss_region += F.mse_loss(
                                clean_r[mask],
                                proto.expand_as(clean_r[mask])
                            )

                    loss_region /= len(Region_Indexs)

                    # 4️⃣ warm-up 总损失（无对抗）
                    loss = loss_ce + lambda_prm * loss_region

                # =========================================================
                # ===================== ADV 阶段 ==========================
                # =========================================================
                else:

                    # ========== 1. 生成对抗样本 ==========
                    x_adv = pgd_generate_adv(
                        model=model,
                        X=X,
                        y=y,
                        epsilon=epsilon_base,
                        alpha=args.alpha,
                        attack_iters=args.attack_iters,
                        lower_limit=lower_limit,
                        upper_limit=upper_limit,
                        delta_init=args.delta_init
                    )

                    # ========== 2. clean / adv forward ==========
                    output_adv, feat_adv, patch_adv = model(
                        x_adv, return_patch=True
                    )
                    output_clean, feat_clean, patch_clean = model(
                        X, return_patch=True
                    )

                    # ========== 3. adversarial classification ==========
                    loss_ce = F.cross_entropy(output_adv, y)

                    # ========== 4. ARD + PRM ==========
                    loss_ard = 0.0
                    loss_prm = 0.0

                    for ridx in Region_Indexs:
                        ridx = torch.tensor(ridx, device=X.device)

                        clean_r = patch_clean[:, ridx, :].mean(dim=1)
                        adv_r = patch_adv[:, ridx, :].mean(dim=1)

                        # ----- ARD -----
                        loss_ard += F.mse_loss(
                            adv_r,
                            clean_r.detach()
                        )

                        # ----- PRM -----
                        for c in y.unique():
                            mask = (y == c)
                            if mask.sum() < 2:
                                continue
                            proto_c = clean_r[mask].mean(dim=0, keepdim=True)
                            loss_prm += F.mse_loss(
                                adv_r[mask],
                                proto_c.expand_as(adv_r[mask])
                            )

                    loss_ard /= len(Region_Indexs)
                    loss_prm /= len(Region_Indexs)

                    # ========== 5. 总损失 ==========
                    loss = loss_ce + lambda_ard * loss_ard + lambda_prm * loss_prm

            elif args.method == 'NAT':
                loss_rob = torch.tensor(0)
                loss_align = torch.tensor(0)
                X = X.cuda()
                y = y.cuda()
                if mixup_fn is not None:
                    X, y = mixup_fn(X, y)
                # 干净输出
                output_clean = model(X)
                # region_weights_clean = model.module.get_region_weights().detach().cuda()
                # region_weights_clean_nod = model.module.get_region_weights().cuda()
                # if args.shift_region:
                #     shift_region_weights_clean = model.module.get_shift_region_weights().detach()
                # else:
                #     shift_region_weights_clean = None
                # shift_region_weights_clean = None
                # region_weights_clean = None
                # if epoch <= epoch_pre:
                output_adv = output_clean
                clean_loss = adv_loss = gate_loss = torch.tensor(0)
                loss = torch.mean(criterion(output_clean, y))

            else:
                raise ValueError(args.method)
            (loss / args.accum_steps).backward()
            if args.method == 'AT' or args.method == 'TRADES' or args.method == 'NAT' or True:
                if y.dim() == 1:  # y is integer labels
                    acc = (output_adv.max(1)[1] == y).float().mean()
                    acc_clean = (output_clean.max(1)[1] == y).float().mean()
                else:  # y is one-hot
                    acc = (output_adv.max(1)[1] == y.max(1)[1]).float().mean()
                    acc_clean = (output_clean.max(1)[1] == y.max(1)[1]).float().mean()
                # acc = (output_adv.max(1)[1] == y.max(1)[1]).float().mean()
                # acc_clean = (output_clean.max(1)[1] == y.max(1)[1]).float().mean()
            else:
                acc = (output_adv.max(1)[1] == y).float().mean()
                acc_clean = (output_clean.max(1)[1] == y).float().mean()
            return loss, acc, y, acc_clean, loss_rob, loss_align



        # next_clean_rate = args.clean_loss_rate
        for step, (X, y) in enumerate(train_loader):
            batch_size = args.batch_size // args.accum_steps
            epoch_now = epoch - 1 + (step + 1) / len(train_loader)

            opt.zero_grad()
            for t in range(args.accum_steps):
                X_ = X[t * batch_size:(t + 1) * batch_size].cuda()  # .permute(0, 3, 1, 2)
                y_ = y[t * batch_size:(t + 1) * batch_size].cuda()  # .max(dim=-1).indices
                if len(X_) == 0:
                    break
                loss, acc, y, acc_clean, loss_rob, loss_align = train_step(X_,y_,epoch_now,mixup_fn)
                # next_clean_rate = max(args.clean_loss_rate,
                #                       adv_loss.detach() / (adv_loss.detach() + clean_loss.detach() + 1e-8))
                train_loss += loss.item() * y_.size(0)
                train_loss_rob += loss_rob.item() * y_.size(0)
                train_loss_align += loss_align.item() * y_.size(0)


                train_acc += acc.item() * y_.size(0)
                train_acc_clean += acc_clean.item() * y_.size(0)
                train_n += y_.size(0)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            for name, param in model.named_parameters():
                if param.grad is None:
                    continue
                if torch.isnan(param.grad).any():
                    param.grad = torch.nan_to_num(param.grad, nan=0.0)

            opt.step()
            opt.zero_grad()
            if args.ema:
                ema.update()  # 新增：更新EMA参数
                ema.decay = max(0.95, 1 - (epoch / args.epochs))  # β随训练进度衰减
            if (step + 1) % args.log_interval == 0 or step + 1 == steps_per_epoch:
                logger.info('Training epoch {} step {}/{}, lr {:.4f} loss {:.4f}  adv_acc {:.4f} clean_acc {:.4f} loss_rob {:.4f} loss_align {:.4f}'.format(
                    epoch, step + 1, len(train_loader),
                    opt.param_groups[0]['lr'],
                           train_loss / train_n,train_acc / train_n, train_acc_clean / train_n, train_loss_rob / train_n, train_loss_align / train_n
                ))


            if args.dataset == 'imagenet' :
                # lr = lr_schedule_imagenet(epoch_now)
                lr = lr_schedule_reit(epoch_now)
            elif args.dataset == 'imagenette':
                lr = lr_schedule_imagenet(epoch_now)
            else:
                lr = lr_schedule(epoch_now)
            
            # if args.load:
            #     lr = lr_schedule(args.epochs)
            opt.param_groups[0].update(lr=lr)


        if args.test:
            # with open(os.path.join(args.out_dir, 'val_acc.txt'), 'a') as new:
            with open(val_clean_path, 'a') as new:
                meter_test = evaluate_natural(args, model, test_loader, verbose=False)
                new.write('epoch{}: clean{}\n'.format(epoch, meter_test))

            # with open(os.path.join(args.out_dir, 'val_PGD10.txt'),'a') as new:
            with open(val_adv_path, 'a') as new:
                args.eval_iters = 10
                args.eval_restarts = 1
                pgd_loss, pgd_acc = evaluate_pgd(args, model, test_loader)
                logger.info('epoch{}: val_PGD10 : loss {:.4f} acc {:.4f}'.format(epoch, pgd_loss, pgd_acc))
                new.write('epoch{}: val_PGD10 : loss {:.4f}  acc {:.4f}\n'.format(epoch, pgd_loss, pgd_acc))

            test_acc = meter_test.avg('test_acc')
            test_adv_acc = pgd_acc
            if best_test_acc < test_acc :
                path = os.path.join(args.out_dir, 'best_clean_acc_model'.format(epoch))
                torch.save({'state_dict': model.state_dict(), 'epoch': epoch, 'opt': opt.state_dict(), 'best_test_acc': best_test_acc, 'best_test_adv_acc': best_test_adv_acc}, path)
                logger.info('save Checkpoint epoch {}, best_test_acc {:.4f}, its Test_PGD10_acc: {:.4f}'.format(epoch, test_acc, test_adv_acc))
                best_test_acc = test_acc
            if best_test_adv_acc < test_adv_acc:
                path = os.path.join(args.out_dir, 'best_PGD10_acc_model'.format(epoch))
                torch.save({'state_dict': model.state_dict(), 'epoch': epoch, 'opt': opt.state_dict(), 'best_test_acc': best_test_acc, 'best_test_adv_acc': best_test_adv_acc}, path)
                logger.info('save Checkpoint epoch {}, best_test_adv_acc {:.4f}, its Test_clean_acc: {:.4f}'.format(epoch, test_adv_acc, test_acc))
                best_test_adv_acc = test_adv_acc
        if epoch == args.epochs:
            path = os.path.join(args.out_dir, 'checkpoint_{}'.format(epoch))
            if args.ema:
                print('ema')
                ema.apply()
            torch.save({'state_dict': model.state_dict(), 'epoch': epoch, 'opt': opt.state_dict(), 'best_test_acc': best_test_acc, 'best_test_adv_acc': best_test_adv_acc}, path)
            logger.info('Checkpoint saved to {}'.format(path))



train_adv(args, model, train_loader, test_loader, logger)

logger.info(args.out_dir)
print(args.out_dir)

# load_path = args.out_dir+'best_PGD10_acc_model'
load_path = args.load_path
logger.info(load_path)
checkpoint = torch.load(load_path)
model.load_state_dict(checkpoint['state_dict'])

evaluate_natural(args, model, test_loader, verbose=False)

args.eval_iters = 1
args.eval_restarts = 1
pgd_loss, pgd_acc = evaluate_fgsm(args, model, test_loader)
logger.info('FGSM : loss {:.4f} acc {:.4f}'.format(pgd_loss, pgd_acc))

args.eval_iters = 10
pgd_loss, pgd_acc = evaluate_pgd(args, model, test_loader)
logger.info('PGD10 : loss {:.4f} acc {:.4f}'.format(pgd_loss, pgd_acc))

args.eval_iters = 20
pgd_loss, pgd_acc = evaluate_pgd(args, model, test_loader)
logger.info('PGD20 : loss {:.4f} acc {:.4f}'.format(pgd_loss, pgd_acc))

args.eval_iters = 100
pgd_loss, pgd_acc = evaluate_pgd(args, model, test_loader)
logger.info('PGD100 : loss {:.4f} acc {:.4f}'.format(pgd_loss, pgd_acc))

args.eval_iters = 20
cw_loss, cw_acc = evaluate_CW(args, model, test_loader)
logger.info('CW20 : loss {:.4f} acc {:.4f}'.format(cw_loss, cw_acc))

at_path = os.path.join(args.out_dir, 'Lastepoch'+'_autoattack_{}.txt'.format(datetime.now().strftime('%b%d|%H:%M:%S')))
at_path = os.path.join(args.out_dir, 'Bestepoch'+'_autoattack_{}.txt'.format(datetime.now().strftime('%b%d|%H:%M:%S')))
evaluate_aa(args, model,at_path, args.AA_batch)

