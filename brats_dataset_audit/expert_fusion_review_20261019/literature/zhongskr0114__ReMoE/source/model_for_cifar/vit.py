""" Vision Transformer (ViT) in PyTorch

A PyTorch implement of Vision Transformers as described in
'An Image Is Worth 16 x 16 Words: Transformers for Image Recognition at Scale' - https://arxiv.org/abs/2010.11929

The official jax code is released and available at https://github.com/google-research/vision_transformer

Acknowledgments:
* The paper authors for releasing code and weights, thanks!
* I fixed my class token impl based on Phil Wang's https://github.com/lucidrains/vit-pytorch ... check it out
for some einops/einsum fun
* Simple transformer style inspired by Andrej Karpathy's https://github.com/karpathy/minGPT
* Bert reference code checks against Huggingface Transformers and Tensorflow Bert

DeiT model defs and weights from https://github.com/facebookresearch/deit,
paper `DeiT: Data-efficient Image Transformers` - https://arxiv.org/abs/2012.12877

Hacked together by / Copyright 2020 Ross Wightman
"""
import math
import logging
from functools import partial
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.helpers import build_model_with_cfg, named_apply, adapt_input_conv
from timm.models.layers import StdConv2dSame, DropPath, to_2tuple, trunc_normal_,Mlp
from visualizer import get_local
_logger = logging.getLogger(__name__)


def _cfg(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 1000, 'input_size': (3, 224, 224), 'pool_size': None,
        'crop_pct': .9, 'interpolation': 'bicubic',
        'mean': IMAGENET_DEFAULT_MEAN, 'std': IMAGENET_DEFAULT_STD,
        'first_conv': 'patch_embed.proj', 'classifier': 'head',
        **kwargs
    }


default_cfgs = {
    # patch models (my experiments)
    'vit_small_patch16_224': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/vit_small_p16_224-15ec54c9.pth',
    ),

    # patch models (weights ported from official Google JAX impl)
    'vit_base_patch16_224': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth',
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
    ),
    'vit_base_patch32_224': _cfg(
        url='',  # no official model weights for this combo, only for in21k
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_base_patch16_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_384-83fb41ba.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),
    'vit_base_patch32_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p32_384-830016f5.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),
    'vit_large_patch16_224': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_p16_224-4ee7a4dc.pth',
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_large_patch32_224': _cfg(
        url='',  # no official model weights for this combo, only for in21k
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_large_patch16_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_p16_384-b3be5167.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),
    'vit_large_patch32_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_p32_384-9b920ba8.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),

    # patch models, imagenet21k (weights ported from official Google JAX impl)
    'vit_base_patch16_224_in21k': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_patch16_224_in21k-e5005f0a.pth',
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_base_patch32_224_in21k': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_patch32_224_in21k-8db57226.pth',
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_large_patch16_224_in21k': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_patch16_224_in21k-606da67d.pth',
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_large_patch32_224_in21k': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_patch32_224_in21k-9046d2e7.pth',
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_huge_patch14_224_in21k': _cfg(
        url='',  # FIXME I have weights for this but > 2GB limit for github release binaries
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),

    # hybrid models (weights ported from official Google JAX impl)
    'vit_base_resnet50_224_in21k': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_resnet50_224_in21k-6f7c7740.pth',
        num_classes=21843, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=0.9, first_conv='patch_embed.backbone.stem.conv'),
    'vit_base_resnet50_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_resnet50_384-9fd3c705.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0, first_conv='patch_embed.backbone.stem.conv'),

    # hybrid models (my experiments)
    'vit_small_resnet26d_224': _cfg(),
    'vit_small_resnet50d_s3_224': _cfg(),
    'vit_base_resnet26d_224': _cfg(),
    'vit_base_resnet50d_224': _cfg(),

    # deit models (FB weights)
    'vit_deit_tiny_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth'),
    'vit_deit_small_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth'),
    'vit_deit_base_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth',),
    'vit_deit_base_patch16_384': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_patch16_384-8de9b5d1.pth',
        input_size=(3, 384, 384), crop_pct=1.0),
    'vit_deit_tiny_distilled_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_tiny_distilled_patch16_224-b40b3cf7.pth'),
    'vit_deit_small_distilled_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_small_distilled_patch16_224-649709d9.pth'),
    'vit_deit_base_distilled_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_distilled_patch16_224-df68dfff.pth', ),
    'vit_deit_base_distilled_patch16_384': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_distilled_patch16_384-d0272ac0.pth',
        input_size=(3, 384, 384), crop_pct=1.0),
}


# class ProjectedExpert(nn.Module):
#     def __init__(self, n_tokens, dim_in, dim_proj, bottle_ratio, dim_out,
#                  act_layer=nn.GELU, drop=0.0):
#         super().__init__()
#         self.n_tokens = n_tokens
#         self.dim_in   = dim_in
#         self.dim_proj = dim_proj
#         self.dim_out  = dim_out

#         # 1) 整片扁平后降维：dim_in * n_tokens → dim_proj * n_tokens
#         self.down_proj = nn.Linear(dim_in * n_tokens, dim_proj * n_tokens)
#         # 2) 瓶颈 expert：在扁平后的 proj 维度上
#         self.expert    = Mlp(
#             in_features     = dim_proj * n_tokens,
#             hidden_features = int(dim_proj * n_tokens * bottle_ratio),
#             out_features    = dim_proj * n_tokens,
#             act_layer       = act_layer,
#             drop            = drop,
#         )
#         # 3) 扁平回投：dim_proj * n_tokens → dim_out * n_tokens
#         self.up_proj   = nn.Linear(dim_proj * n_tokens, dim_out * n_tokens)

#     def forward(self, x):
#         # x: (B, n_tokens, dim_in)
#         B = x.size(0)

#         # —— 一定要先扁平整个区域 ——
#         x = x.view(B, self.n_tokens * self.dim_in)     # → (B, dim_in * n_tokens)

#         # 降维、瓶颈计算、回投
#         x = self.down_proj(x)                          # → (B, dim_proj * n_tokens)
#         x = self.expert(x)                             # → (B, dim_proj * n_tokens)
#         x = self.up_proj(x)                            # → (B, dim_out * n_tokens)

#         # **直接返回扁平后的区域特征**，shape=(B, n_tokens * dim_out)

#         return x
class ProjectedExpert(nn.Module):
    def __init__(self, n_tokens, dim_in, dim_proj, bottle_ratio, dim_out,
                 act_layer=nn.GELU, drop=0.0):
        super().__init__()
        self.n_tokens = n_tokens
        self.dim_in   = dim_in
        self.dim_proj = dim_proj
        self.dim_out  = dim_out

        # 1) 每个 token 单独降维 (dim_in → dim_proj)
        self.token_down = nn.Linear(dim_in, dim_proj)

        # 2) 区域级 expert (在扁平后的区域维度上)
        self.expert = nn.Sequential(
            nn.Linear(dim_proj * n_tokens, int(dim_proj * n_tokens * bottle_ratio)),
            act_layer(),
            nn.Dropout(drop),
            nn.Linear(int(dim_proj * n_tokens * bottle_ratio), dim_proj * n_tokens),
            nn.Dropout(drop),
        )

        # 3) 每个 token 单独升维 (dim_proj → dim_out)
        self.token_up = nn.Linear(dim_proj, dim_out)

    def forward(self, x):
        # x: (B, n_tokens, dim_in)
        B = x.size(0)

        # Step 1: 每个 token 降维
        x = self.token_down(x)  # (B, n_tokens, dim_proj)

        # Step 2: 将整个区域扁平化
        x = x.view(B, self.n_tokens * self.dim_proj)  # (B, n_tokens * dim_proj)

        # Step 3: 区域级 expert 处理
        x = self.expert(x)  # (B, n_tokens * dim_proj)

        # Step 4: 拆回 token 结构
        x = x.view(B, self.n_tokens, self.dim_proj)  # (B, n_tokens, dim_proj)

        # Step 5: 每个 token 升维
        x = self.token_up(x)  # (B, n_tokens, dim_out)

        # x = x.view(B, self.n_tokens*self.dim_in)  # (B, n_tokens, dim_proj)

        return x  # (B, n_tokens, dim_out)




class Mlp_(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0., region_num=4, token_len=65,
                 region_method='rect',experts_num = 8,attn=None, center_filt_circle = 2,attn_pooling='max',pre_softmax=False,guide_rate=0.5, shift_region=False,add_rate = None):
        super().__init__()

        self.region_num = region_num    # 划分区域数目
        self.experts_num = experts_num  # 局部专家数目
        self.token_len = token_len      # token序列长度
        self.region_method = region_method # 划分区域方法
        self.region_weights = None
        self.shift_region_weights = None
        self.out_features = out_features or in_features
        self.hidden_features = hidden_features or in_features
        self.attn_pooling = attn_pooling
        self.pre_softmax = pre_softmax
        self.guide_rate = guide_rate
        self.shift_region = shift_region
        self.add_rate = add_rate

        # 计算空间特征参数
        self.spatial_len = token_len - 1  # 扣除CLS token
        self.grid_size = int(math.sqrt(self.spatial_len))
        self.bottle_ratio = 0.1
        proj_dim = int(in_features*0.1)
        # 1. 共享专家:(input=in_features,output=out_features)
        self.shared_expert = Mlp(in_features, hidden_features, out_features, act_layer, drop)

        # 2. 区域专家组（in:region_token, out:region_token）
        ## 区域权重用attention初始化
        self.attn = attn
        self.region_with_tokens = self.token_len // self.region_num
        self.region_experts = nn.ModuleList([
            ProjectedExpert(
                n_tokens=self.region_with_tokens,
                dim_in=in_features,
                dim_proj=proj_dim,
                bottle_ratio=self.bottle_ratio,
                dim_out=self.out_features,
                act_layer=act_layer,
                drop=drop
            )
            for _ in range(self.region_num)
        ])

        # 3. 提取中间区域的专家组:center_expert/ shift_region_expert
        ## 3.1 shift-区域专家组（in:region_token, out:region_token）
        if self.shift_region:
            self.shift_region_experts = nn.ModuleList([
                Mlp(in_features * self.region_with_tokens,
                    int(in_features * self.region_with_tokens * self.bottle_ratio),
                    self.out_features * self.region_with_tokens, act_layer, drop)
                for _ in range(region_num)
            ])

        ## 3.2 center expert
        ### 3.2.2 计算区域token索引集
        def calculate_center_indices_count(token_num, center_filt_circle):
            root = math.sqrt(token_num)
            if int(root + 0.5) ** 2 != token_num:
                raise ValueError("token_num 必须是可平方数")
            side_length = int(root)
            if 2 * center_filt_circle >= side_length:
                raise ValueError("过滤圈数太多，没有中间区域了")
            middle_side_length = side_length - 2 * center_filt_circle
            return middle_side_length ** 2

        self.center_in_num = calculate_center_indices_count(token_len, center_filt_circle)  # center region的token数
        self.center_expert = ProjectedExpert(
            n_tokens=self.center_in_num,
            dim_in=in_features,
            dim_proj=proj_dim,
            bottle_ratio=self.bottle_ratio,
            dim_out=self.out_features,
            act_layer=act_layer,
            drop=drop
        )





    # 划分region
    def _split_rectangle(self, token_num, region_num) -> torch.Tensor:
        """生成区域索引张量，形状为 (num_region, region_h, region_w)"""

        root = math.sqrt(token_num)
        if int(root + 0.5) ** 2 != token_num:
            raise ValueError("token_num 必须是可平方数")
        # 检查 token_num 是否能被 region_num 整除
        if token_num % region_num != 0:
            raise ValueError("token_num 必须能被 region_num 整除")

        side_length = int(math.sqrt(token_num))
        sub_side_length = int(math.sqrt(token_num / region_num))
        result = []
        for i in range(0, side_length, sub_side_length):
            for j in range(0, side_length, sub_side_length):
                region = []
                for x in range(i, i + sub_side_length):
                    for y in range(j, j + sub_side_length):
                        region.append(x * side_length + y)
                result.append(region)
        return result
    # # 修改后的合并函数：将多个token合并为一个region token
    # def merge_features(self,x, region_indices):
    #     """
    #     按照 region_indices 中的序号对特征 x 进行合并
    #     :param x: 输入特征，形状为 (B, L, C)
    #     :param region_indices: 深度为 2 的列表，包含要合并的序号
    #     :return: 合并后的特征，形状为 (B, region_num, C*tokens_per_region)
    #     """
    #     B, _, C = x.shape

    #     new_x_list = []
    #     for indices in region_indices:
    #         # 选择当前region的所有tokens
    #         selected = x[:, indices, :]  # [B, tokens_per_region, C]

    #         # 将这些tokens的特征维度合并
    #         merged = selected.reshape(B, -1)  # [B, C*tokens_per_region]
    #         new_x_list.append(merged)

    #     # 堆叠所有region
    #     new_x = torch.stack(new_x_list, dim=1)  # [B, region_num, C*tokens_per_region]
    #     return new_x
    def split_features(self, x, region_indices):
        """
        按照 region_indices 将特征分组为若干 region，但不拼接 token。
        :param x: 输入特征，形状为 (B, L, C)
        :param region_indices: list[list[int]]，每个子列表表示一个区域内的 token 索引
        :return: 合并后的特征，形状为 (B, region_num, tokens_per_region, C)
        """
        B, L, C = x.shape
        region_features = []

        for indices in region_indices:
            # 当前 region 的 tokens: (B, tokens_per_region, C)
            selected = x[:, indices, :]
            region_features.append(selected)

        # 堆叠为区域维度
        new_x = torch.stack(region_features, dim=1)  # (B, region_num, tokens_per_region, C)
        return new_x



    # 处理后的region token恢复为原始token顺序
    def restore_original_order(self,region_output, regions, token_dim):
        """
        将处理后的region_output恢复为原始token顺序
        :param region_output: 区域处理后的输出，形状 [B, region_num, region_dim]
        :param regions: 区域划分结果，形状 [region_num, tokens_per_region]
        :param token_dim: 每个token的维度
        :return: 恢复后的原始token顺序，形状 [B, token_num, token_dim]
        """
        B, region_num, region_dim = region_output.shape
        tokens_per_region = len(regions[0])  # 每个region包含的token数
        token_num = sum(len(r) for r in regions)  # 总token数

        # 确保region_dim可以被tokens_per_region整除
        assert region_dim % tokens_per_region == 0, "region_dim必须能被tokens_per_region整除"
        assert region_dim // tokens_per_region == token_dim, "特征维度不匹配"

        # 初始化原始顺序的输出张量
        original_output = torch.zeros(B, token_num, token_dim).cuda()

        # 遍历每个region，将其输出拆分并分配给对应的原始tokens
        for region_idx, region in enumerate(regions):
            # 获取当前region的输出
            region_features = region_output[:, region_idx, :]  # [B, region_dim]

            # 将region_dim拆分为 [tokens_per_region, token_dim]
            split_features = region_features.reshape(B, tokens_per_region,
                                                     token_dim)  # [B, tokens_per_region, token_dim]

            # 将每个token的特征分配到原始位置
            for token_idx_in_region, original_pos in enumerate(region):
                original_output[:, original_pos, :] = split_features[:, token_idx_in_region, :]

        return original_output
    # 划分shift-region
    def process_regions(self):
        small_region_num = 16
        region_num = 4
        # 生成 16 个小区域
        ori_small_regions = self._split_rectangle(token_num=self.token_len, region_num=small_region_num)

        # 模拟调整小区域顺序（需根据实际图调整这些索引）
        adjusted_indices = [5, 6, 9, 10,  # 第一小区域索引#中间
                            7, 4, 11, 8,  # 第二小区域索引
                            13, 14, 15, 12,  # 第三小区域索引
                            0, 1, 2, 3]  # 第四小区域索引

        final_regions = []
        # 每 4 个小区域合并为一个大区域
        for i in range(0, len(adjusted_indices), 4):
            combined_region = []
            for idx in adjusted_indices[i:i + 4]:
                combined_region.extend(ori_small_regions[idx])
            final_regions.append(combined_region)

        return torch.tensor(final_regions)  # 转换为张量返回
    # 保留中间center
    def filter_middle_tokens(self,token_num, filt_circle):
        """
        过滤掉边缘的 token，只保留中间区域的 token
        :param token_num: 输入的 token 数量，必须是可平方数
        :param filt_circle: 过滤掉的边缘圈数
        :return: 中间区域的 token 列表
        """
        root = math.sqrt(token_num)
        if int(root + 0.5) ** 2 != token_num:
            raise ValueError("token_num 必须是可平方数")
        side_length = int(root)

        # 计算中间区域的起始和结束索引
        start = filt_circle
        end = side_length - filt_circle

        middle_tokens = []
        for i in range(start, end):
            for j in range(start, end):
                index = i * side_length + j
                middle_tokens.append(index)

        return middle_tokens
    def select_center_features(self, x, center_indices):
        """
        从输入张量 x 中选取中间区域的特征，不再拼接，直接返回 (B, C, dim)
        :param x: 输入张量，形状为 (B, L, dim)
        :param center_indices: 中间区域的索引列表
        :return: 选取后的特征张量，形状为 (B, C, dim)
        """
        # 选取中间区域的特征
        selected_features = x[:, center_indices, :]  # (B, C, dim)

        return selected_features


    def restore_with_zeros(self, processed_center_token, center_indices, original_token_num):
        """
        将处理后的 center token 按原始顺序恢复，并补齐未使用的 token 为零向量
        :param processed_center_token: 处理后的 center_token，形状为 (B, C, token_dim)
        :param center_indices: 提取的 token 索引列表
        :param original_token_num: 原始 token 数量
        :return: 恢复后的完整 token 序列，形状为 (B, original_token_num, token_dim)
        """
        B, C, token_dim = processed_center_token.shape

        # 初始化完整序列，未使用的位置用零向量填充
        restored_tokens = torch.zeros(B, original_token_num, token_dim, device=processed_center_token.device, dtype=processed_center_token.dtype)

        # 将 processed_center_token 放回原始位置
        for i, idx in enumerate(center_indices):
            restored_tokens[:, idx, :] = processed_center_token[:, i, :]

        return restored_tokens

    def forward(self, x, guide_weights = None,shift_guide_weights = None):
        """
        'eval':
        """
        original_x = x
        cls_token = x[:, :1, :]  # CLS token(B,1,out_features)
        x = x[:, 1:, :]  # 空间token(B,L,out_features)
        B, L, C = x.shape


        # 1.共享专家forward
        """
        1. 共享专家: token直接过
        """
        shared_output = self.shared_expert(x)  # (B, L, out_features)
        shared_cls = self.shared_expert(cls_token) # (B, 1, out_features)

        # 2. 区域专家forward
        """
        2. 区域专家:
            (1) 获得每个区域的token索引region_indices
            (2) 按region_indices将n个token concat 为region_num个region_token
            (3) 根据region_indices和attn获得region_weights
            (4) 将region_token分别过对应的region expert，并乘region_weights=>region_token'
            (5) region_token'再拆分回token并按原来的顺序排好
        """
        ## 2. (1) 获得每个区域的token索引region_indices
        region_indices = self._split_rectangle(self.token_len, self.region_num) #( B, list[[region0 indices],[...],[...],[...]])
        self.region_indices = region_indices
        ## 2. (2) 按region_indices将n个token concat 为region_num个region_token
        region_x = self.split_features(x, region_indices) # (B, region_num, region_with_tokens,out_feature)
        ## 2. (3) 根据region_indices和attn获得region_weights
        if self.pre_softmax:
            attn = self.attn.get_attn()[1]   # (B,heads,N+1,N+1)
        else:
            attn = self.attn.get_attn()[0]   # (B,heads,N+1,N+1)
        attn_mean = attn.mean(dim=1)  # (B, N+1, N+1)
        C = attn_mean.mean(dim=1)  # (B, N+1) #平均每个token总贡献
        C = C[:, 1:]  # (B, N),忽略cls
        region_means = torch.zeros(B, self.region_num)
        for i, indices in enumerate(region_indices):
            region_C = C[:, indices]
            region_C = torch.clamp(region_C, min=-1e9, max=1e9)  # 防止数值溢出
            region_C = region_C.nan_to_num()  # 将NaN/Inf转换为0或有限值
            if self.attn_pooling == 'mean':
                region_mean = torch.mean(region_C, dim=1)
            else:
                region_mean = torch.max(region_C, dim=1).values
            region_means[:, i] = region_mean
        if guide_weights == None:
            if not self.pre_softmax:
                region_weights = F.softmax(region_means, dim=-1)
            else:
                region_weights =F.softmax(region_means/0.005, dim=-1)
                # region_weights = region_means
            self.region_weights = region_weights
        else:
            if not self.pre_softmax:
                region_weights = F.softmax(
                    (1 - self.guide_rate) * region_means.cuda() + self.guide_rate * guide_weights.cuda(), dim=-1)
            else:
                region_weights = (1 - self.guide_rate) * region_means.cuda() + self.guide_rate * guide_weights.cuda()
            self.region_weights = region_weights

        ## 2. (4) 将region_token分别过对应的region expert，并乘region_weights=>region_token'
        B, region_num, _,o = region_x.shape
        region_output = []
        # 复制 region_cls -> (B, region_with_tokens, out_features)
        # region_cls_ = cls_token.expand(-1, self.region_with_tokens, -1)  # 复制同区域大小
        # region_cls = torch.zeros_like(region_cls_)

        for i in range(region_num):
            # 获取当前区域的特征
            current_region = region_x[:, i, :,:] # (B, 1, self.region_with_tokens, self.out_features)
            current_region_weight = region_weights[:, i].unsqueeze(1).unsqueeze(1).cuda() # (B, self.region_with_tokens, self.out_features)
            # 通过对应序号的专家进行处理
            expert_output = current_region_weight * self.region_experts[i](current_region) # (B, self.region_with_tokens, self.out_features)

            # region_cls =region_cls + (1/self.region_with_tokens)*self.region_experts[i](region_cls_)
            region_output.append(expert_output) 
        # 将所有专家的输出结果拼接起来
        
        
        region_output = torch.cat(region_output, dim=1)    # (B, region_num, out_features*region_with_tokens)
       
        # region_cls = region_cls
        ## 2. (5) region_token'再拆分回token并按原来的顺序排好
        # region_output = torch.cat([region_cls, region_output], dim=1) # (B, L, out_features)




        # 3.过center专家
        """
        3. center专家:
            (1)找出中心token并拼接为center_token  (B, 1, out_features*center_in_num)
            (2)过center_expert    (B, 1, out_features*center_in_num)
            (3)center_token' 拆分，且未参与的token补0 (B, L, out_features)
        """
        if not self.shift_region:
            center_indices = self.filter_middle_tokens(self.token_len,2)
            center_x = self.select_center_features(x, center_indices) #(B, C out_features)
            center_output = self.center_expert(center_x) #(B, C, out_features)
            center_output = self.restore_with_zeros(center_output, center_indices, original_token_num = self.token_len) # (B,L,out_features)



        # 4. 有shift-region存在
        if self.shift_region:
            ## 4. (1) 获得每个区域的token索引region_indices
            shift_region_indices = self.process_regions()
            self.shift_region_indices = shift_region_indices
            ## 4. (2) 按region_indices将n个token concat 为region_num个region_token
            shift_region_x = self.merge_features(x, shift_region_indices)  # (B, region_num, out_features*region_with_tokens)

            ## 4.(3)
            shift_region_means = torch.zeros(B, self.region_num)
            for i, indices in enumerate(shift_region_indices):
                shift_region_C = C[:, indices]
                shift_region_C = torch.clamp(shift_region_C, min=-1e9, max=1e9)  # 防止数值溢出
                shift_region_C = shift_region_C.nan_to_num()  # 将NaN/Inf转换为0或有限值
                if self.attn_pooling == 'mean':
                    shift_region_mean = torch.mean(shift_region_C, dim=1)
                else:
                    shift_region_mean = torch.max(shift_region_C, dim=1).values
                shift_region_means[:, i] = shift_region_mean
            if shift_guide_weights == None:
                if not self.pre_softmax:
                    shift_region_weights = F.softmax(shift_region_means, dim=-1)
                else:
                    shift_region_weights = shift_region_means
                self.shift_region_weights = shift_region_weights
            else:
                if not self.pre_softmax:
                    shift_region_weights = F.softmax((1 - self.guide_rate) * shift_region_means.cuda() + self.guide_rate * shift_guide_weights.cuda(), dim=-1)
                else:
                    shift_region_weights = (1 - self.guide_rate) * shift_region_means.cuda() + self.guide_rate * shift_guide_weights.cuda()
                self.shift_region_weights = shift_region_weights

            ## 4. (4) 将region_token分别过对应的region expert，并乘region_weights=>region_token'
            B, region_num, _ = shift_region_x.shape
            shift_region_output = []
            shift_region_cls = torch.zeros(B, 1, self.out_features * self.region_with_tokens).cuda()
            for i in range(region_num):
                # 获取当前区域的特征
                current_region = shift_region_x[:, i, :]
                current_region_weight = shift_region_weights[:, i].unsqueeze(1).cuda()
                # 通过对应序号的专家进行处理
                expert_output = current_region_weight * self.region_experts[i](current_region)
                shift_region_cls = shift_region_cls + expert_output.unsqueeze(1)
                shift_region_output.append(expert_output)
            # 将所有专家的输出结果拼接起来
            shift_region_output = torch.stack(shift_region_output, dim=1)  # (B, region_num, out_features*region_with_tokens)
            shift_region_cls = shift_region_cls
            ## 4. (5) region_token'再拆分回token并按原来的顺序排好
            shift_region_output = self.restore_original_order(shift_region_output, shift_region_indices,token_dim=self.out_features)  # (B, L, out_features)


# 对的


        ## 5. 合并输出
        cls = shared_cls
        if self.shift_region:
            s_output = shared_output + region_output + shift_region_output
        else:
            s_output = shared_output + region_output + center_output
        output = torch.cat([cls,s_output], dim=1)

        return output

    def get_region_weights(self):
        return self.region_weights

    def get_shift_region_weights(self):
        return self.shift_region_weights


class Attention_(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.v_mask = nn.Identity()
        self.attn = None
        self.pre_attn = None
    @get_local('attn')
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        v = self.v_mask(v)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        self.pre_attn = attn
        attn = attn.softmax(dim=-1)
        self.attn = attn

        #print('更新attn')
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
    def get_attn(self):
        #print('获得attn')
        return self.pre_attn,self.attn

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.v_mask = nn.Identity()
    @get_local('attn')
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)
        v = self.v_mask(v)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x





class Block_(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm,region_num=4,token_len=65,attn_pooling='max',pre_softmax=False,guide_rate=0.5,shift_region=False):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention_(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        # MLP处理合并后的Token（输入维度变为4*dim）
        self.mlp = Mlp_(
            in_features=dim,  # 合并后每个Token的维度为4*dim
            hidden_features=mlp_hidden_dim,  # 按需调整MLP隐藏层维度
            act_layer=act_layer,
            drop=drop,
            region_num=region_num,
            token_len=token_len,
            attn = self.attn,
            attn_pooling=attn_pooling,
            pre_softmax=pre_softmax,
            guide_rate=guide_rate,
            shift_region=shift_region
        )


    def forward(self, x, guide_weights,shift_guide_weights):
        # x = x + self.drop_path(self.attn(self.norm1(x)))
        #
        # # 输入和输出token数目相差，对输入下采样做
        # ori_x = x
        # x = self.mlp(self.norm2(x),guide_weights,shift_guide_weights)
        # region_indices = self.mlp.region_indices
        # def splice_features(x, region_indices):
        #     """
        #     按照 region_indices 中的序号对特征 x 进行拼接
        #     :param x: 输入特征，形状为 (B, L, C)
        #     :param region_indices: 深度为 2 的列表，包含要拼接的序号
        #     :return: 拼接后的特征，形状为 (B, L_new, C)
        #     """
        #     B, _, C = x.shape
        #     new_x_list = []
        #     for indices in region_indices:
        #         selected = x[:, indices, :]
        #         selected = torch.mean(selected,dim=1)
        #         new_x_list.append(selected)
        #     new_x = torch.stack(new_x_list, dim=1)
        #     return new_x
        # sp_x = splice_features(ori_x[:,1:,:],region_indices)
        # cls_x = ori_x[:,:1,:]
        # #print(f'cls_x.shape={cls_x.shape},sp_x.shape={sp_x.shape}')
        # ori_x = torch.cat([cls_x,sp_x],dim=1)
        #
        # x = ori_x + x
        # return x
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.mlp(self.norm2(x))
        return x
    def get_region_weights(self):
        return self.mlp.get_region_weights()
    def get_shift_region_weights(self):
        return self.mlp.get_shift_region_weights()

class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, num_patches = 65):
        super(Block, self).__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention_(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # self.attn = Attention_(
        #     dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop, num_patches=num_patches)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super(PatchEmbed, self).__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class HybridEmbed(nn.Module):
    """ CNN Feature Map Embedding
    Extract feature map from CNN, flatten, project to embedding dim.
    """
    def __init__(self, backbone, img_size=224, feature_size=None, in_chans=3, embed_dim=768):
        super(HybridEmbed).__init__()
        assert isinstance(backbone, nn.Module)
        img_size = to_2tuple(img_size)
        self.img_size = img_size
        self.backbone = backbone
        if feature_size is None:
            with torch.no_grad():
                # FIXME this is hacky, but most reliable way of determining the exact dim of the output feature
                # map for all networks, the feature metadata has reliable channel and stride info, but using
                # stride to calc feature dim requires info about padding of each stage that isn't captured.
                training = backbone.training
                if training:
                    backbone.eval()
                o = self.backbone(torch.zeros(1, in_chans, img_size[0], img_size[1]))
                if isinstance(o, (list, tuple)):
                    o = o[-1]  # last feature if backbone outputs list/tuple of features
                feature_size = o.shape[-2:]
                feature_dim = o.shape[1]
                backbone.train(training)
        else:
            feature_size = to_2tuple(feature_size)
            if hasattr(self.backbone, 'feature_info'):
                feature_dim = self.backbone.feature_info.channels()[-1]
            else:
                feature_dim = self.backbone.num_features
        self.num_patches = feature_size[0] * feature_size[1]
        self.proj = nn.Conv2d(feature_dim, embed_dim, 1)

    def forward(self, x):
        x = self.backbone(x)
        if isinstance(x, (list, tuple)):
            x = x[-1]  # last feature if backbone outputs list/tuple of features
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class VisionTransformer(nn.Module):
    """ Vision Transformer

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`  -
        https://arxiv.org/abs/2010.11929
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, qk_scale=None, representation_size=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., hybrid_backbone=None, norm_layer=None,
                 region_num=4,attn_pooling='max',pre_softmax=False,guide_rate=0.5,shift_region=False,insert=[],**kwargs):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            qk_scale (float): override default qk scale of head_dim ** -0.5 if set
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            hybrid_backbone (nn.Module): CNN backbone to use in-place of PatchEmbed module
            norm_layer: (nn.Module): normalization layer
        """
        super(VisionTransformer, self).__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)

        if hybrid_backbone is not None:
            self.patch_embed = HybridEmbed(
                hybrid_backbone, img_size=img_size, in_chans=in_chans, embed_dim=embed_dim)
        else:
            self.patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList()
        self.insert = insert
        # 初始化 blocks 列表，包含 12 个元素
        for i in range(depth):
            if i in insert:
                self.blocks.append(Block_(
                    dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                    drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,
                    region_num=region_num, token_len=(img_size // patch_size) ** 2,
                    attn_pooling=attn_pooling, pre_softmax=pre_softmax, guide_rate=guide_rate, shift_region=shift_region
                ))
            else:
                self.blocks.append(Block(
                    dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                    drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,

                ))
        self.norm = norm_layer(embed_dim)

        # Representation layer
        if representation_size:
            self.num_features = representation_size
            self.pre_logits = nn.Sequential(OrderedDict([
                ('fc', nn.Linear(embed_dim, representation_size)),
                ('act', nn.Tanh())
            ]))
        else:
            self.pre_logits = nn.Identity()

        # Classifier head
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    # def forward_features(self, x, flag):
    #     B = x.shape[0]
    #     x = self.patch_embed(x)
    #
    #     cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
    #     x = torch.cat((cls_tokens, x), dim=1) # [128, 65, 768]
    #     x = x + self.pos_embed
    #     x = self.pos_drop(x)
    #     for blk in self.blocks:
    #         x = blk(x, flag)
    #
    #     x = self.norm(x)[:, 0]
    #     x = self.pre_logits(x)
    #     return x
    #
    # def forward(self, x, flag=None):
    #     x = self.forward_features(x, flag)
    #     fea = x
    #     x = self.head(x)
    #
    #     # if self.training:
    #     #     return x, attn_list
    #     # else:
    #     #     return x
    #     return x, fea

    def forward_features(self, x, guide_weights=None, shift_guide_weights=None):
        x = self.patch_embed(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)  # stole cls_tokens impl from Phil Wang, thanks

        x = torch.cat((cls_token, x), dim=1)

        # 丢掉cls_token
        x = self.pos_drop(x + self.pos_embed)
        # x = self.pos_drop(x + self.pos_embed[:,1,:])
        for i, blk in enumerate(self.blocks):
            if i in self.insert:
                x = blk(x, guide_weights, shift_guide_weights)
            else:
                x = blk(x)

        x = self.norm(x)
        return self.pre_logits(x)


    def forward(self, x, guide_weights=None, shift_guide_weights=None,cls_=False):
        x = self.forward_features(x, guide_weights, shift_guide_weights)[:, 0]
        cls = x
        x = self.head(x)
        if cls_:
            return x,cls
        else:
            return x

    def get_region_weights(self, i=-1):
        region_weights = None
        if i != -1:
            return self.blocks[i].get_region_weights()
        if len(self.insert)==0 or -1 in self.insert:
            return torch.tensor(0)
        for j in self.insert:
            if region_weights is None:
                region_weights = self.blocks[j].get_region_weights()
            else:
                region_weights = region_weights + self.blocks[j].get_region_weights()
        return region_weights / len(self.insert)

    def get_shift_region_weights(self):
        return self.blocks[10].get_shift_region_weights()

class DistilledVisionTransformer(VisionTransformer):
    """ Vision Transformer with distillation token.

    Paper: `Training data-efficient image transformers & distillation through attention` -
        https://arxiv.org/abs/2012.12877

    This impl of distilled ViT is taken from https://github.com/facebookresearch/deit
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dist_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 2, self.embed_dim))
        self.head_dist = nn.Linear(self.embed_dim, self.num_classes) if self.num_classes > 0 else nn.Identity()

        trunc_normal_(self.dist_token, std=.02)
        trunc_normal_(self.pos_embed, std=.02)
        self.head_dist.apply(self._init_weights)

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        dist_token = self.dist_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, dist_token, x), dim=1)

        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        return x[:, 0], x[:, 1]

    def forward(self, x):
        x, x_dist = self.forward_features(x)
        x = self.head(x)
        x_dist = self.head_dist(x_dist)
        if self.training:
            return x, x_dist
        else:
            # during inference, return the average of both classifier predictions
            return (x + x_dist) / 2


def resize_pos_embed(posemb, posemb_new):
    # Rescale the grid of position embeddings when loading from state_dict. Adapted from
    # https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224
    _logger.info('Resized position embedding: %s to %s', posemb.shape, posemb_new.shape)
    ntok_new = posemb_new.shape[1]
    if True:
        posemb_tok, posemb_grid = posemb[:, :1], posemb[0, 1:]
        ntok_new -= 1
    else:
        posemb_tok, posemb_grid = posemb[:, :0], posemb[0]
    gs_old = int(math.sqrt(len(posemb_grid)))
    gs_new = int(math.sqrt(ntok_new))
    _logger.info('Position embedding grid-size from %s to %s', gs_old, gs_new)
    posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=(gs_new, gs_new), mode='bilinear')
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, gs_new * gs_new, -1)
    posemb = torch.cat([posemb_tok, posemb_grid], dim=1)
    return posemb


def checkpoint_filter_fn(state_dict, model,args):
    """ convert patch embedding weight from manual patchify + linear proj to conv"""
    out_dict = {}
    if 'model' in state_dict:
        state_dict = state_dict['model']
    for k, v in state_dict.items():
        if 'patch_embed.proj.weight' in k and len(v.shape) < 4:
            O, I, H, W = model.patch_embed.proj.weight.shape
            v = v.reshape(O, I,-1, H, W).sum(dim=2)
        elif k == 'pos_embed' and v.shape != model.pos_embed.shape:
            v = resize_pos_embed(v, model.pos_embed)
        elif k == 'patch_embed.proj.weight' and v.shape != model.patch_embed.proj.weight.shape:
            _logger.warning("Patch size doesn't match. ")
            if v.shape[2]%args.patch ==0 :
                v = v.reshape(*v.shape[:2],
                    args.patch, v.shape[2]//args.patch,
                    args.patch, v.shape[3]//args.patch).sum(dim=[3,5])
            else:
                v = F.interpolate(v, model.patch_embed.proj.weight.shape[-1])
        out_dict[k] = v
    for key in model.state_dict().keys():
        if not key in out_dict:
            _logger.warning('Initialized {}'.format(key))
    return out_dict


# def _create_vision_transformer(variant, pretrained=False, distilled=False, **kwargs):
#     default_cfg = default_cfgs[variant]
#     default_num_classes = default_cfg['num_classes']
#     default_img_size = default_cfg['input_size'][-1]
#
#     num_classes = kwargs.pop('num_classes', default_num_classes)
#     img_size = kwargs.pop('img_size', default_img_size)
#     repr_size = kwargs.pop('representation_size', None)
#     args = kwargs['args']
#     if repr_size is not None and num_classes != default_num_classes:
#         # Remove representation layer if fine-tuning. This may not always be the desired action,
#         # but I feel better than doing nothing by default for fine-tuning. Perhaps a better interface?
#         _logger.warning("Removing representation layer for fine-tuning.")
#         repr_size = None
#
#     model_cls = DistilledVisionTransformer if distilled else VisionTransformer
#     model = model_cls(img_size=img_size, num_classes=num_classes, representation_size=repr_size, **kwargs)
#     model.pretrained_cfg = default_cfg
#
#     if pretrained:
#         load_pretrained(
#             model, num_classes=num_classes, in_chans=kwargs.get('in_chans', 3),
#             filter_fn=partial(checkpoint_filter_fn, args=kwargs.pop('args') , model=model))
#     else:
#         _logger.warning('Training from scratch')
#     return model
def _create_vision_transformer(variant, pretrained=False, default_cfg=None, **kwargs):
    default_cfg = default_cfg or default_cfgs[variant]
    # default_cfg = default_cfgs[variant]
    if kwargs.get('features_only', None):
        raise RuntimeError('features_only not implemented for Vision Transformer models.')

    # NOTE this extra code to support handling of repr size for in21k pretrained models
    default_num_classes = default_cfg['num_classes']
    num_classes = kwargs.get('num_classes', default_num_classes)
    repr_size = kwargs.pop('representation_size', None)
    if repr_size is not None and num_classes != default_num_classes:
        # Remove representation layer if fine-tuning. This may not always be the desired action,
        # but I feel better than doing nothing by default for fine-tuning. Perhaps a better interface?
        _logger.warning("Removing representation layer for fine-tuning.")
        repr_size = None
    model = build_model_with_cfg(
        VisionTransformer, variant, pretrained,
        #pretrained_cfg=default_cfg,
        default_cfg=default_cfg,
        representation_size=repr_size,
        pretrained_filter_fn=partial(checkpoint_filter_fn , args=kwargs.pop('args')),
        # pretrained_custom_load='npz' in default_cfg['url'],
        **kwargs)
    return model


def vit_base_patch16_224(pretrained=False, patch_size=16, args=None, **kwargs):
    """ ViT-Base (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k @ 224x224, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(patch_size=patch_size, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('vit_base_patch16_224', pretrained=pretrained,args=args, **model_kwargs)
    return model


def vit_large_patch16_224(pretrained=False, patch_size=16, args=None, **kwargs):
    """ ViT-Large model (ViT-L/32) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k @ 224x224, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(patch_size=patch_size, embed_dim=1024, depth=24, num_heads=16, **kwargs)
    model = _create_vision_transformer('vit_large_patch16_224', pretrained=pretrained,args=args, **model_kwargs)
    return model

def vit_base_patch16_224_in21k(pretrained=False, patch_size=16, args=None, **kwargs):
    """ ViT-Base model (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-21k weights @ 224x224, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(
        patch_size=patch_size, embed_dim=768, depth=12, num_heads=12, representation_size=768, **kwargs)
    model = _create_vision_transformer('vit_base_patch16_224_in21k', pretrained=pretrained ,args=args, **model_kwargs)
    return model



def vit_large_patch16_224_in21k(pretrained=False, patch_size=16, args=None, **kwargs):
    """ ViT-Large model (ViT-L/16) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-21k weights @ 224x224, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(
        patch_size=patch_size, embed_dim=1024, depth=24, num_heads=16, representation_size=1024, **kwargs)
    model = _create_vision_transformer('vit_large_patch16_224_in21k', pretrained=pretrained,args=args, **model_kwargs)
    return model

def vit_small_patch16_224(pretrained=False, patch_size=16, args=None, **kwargs):
    """ My custom 'small' ViT model. Depth=8, heads=8= mlp_ratio=3."""
    model_kwargs = dict(
        patch_size=patch_size, embed_dim=768, depth=12, num_heads=8, mlp_ratio=3.,
        qkv_bias=False, norm_layer=nn.LayerNorm, **kwargs)
    if pretrained:
        model_kwargs.setdefault('qk_scale', 768 ** -0.5)
    model = _create_vision_transformer('vit_small_patch16_224', pretrained=pretrained,args=args, **model_kwargs)
    return model
