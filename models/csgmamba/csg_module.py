import torch
import torch.nn as nn


def _pick_num_heads(dim: int) -> int:
    """为自注意力分支选择一个可整除通道数的头数。"""
    for num_heads in (8, 4, 2):
        if dim % num_heads == 0:
            return num_heads
    return 1


class CSG_Module(nn.Module):
    """卷积评分引导模块：1x1卷积 -> 深度卷积 -> Sigmoid -> 门控。"""

    def __init__(self, dim: int, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.pointwise = nn.Conv2d(dim, dim, kernel_size=1, bias=False) # 1x1卷积用于通道融合
        self.depthwise = nn.Conv2d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=padding,
            groups=dim,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(dim) #稳定卷积输出分布
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.pointwise(x)
        attn = self.depthwise(attn)
        attn = self.norm(attn)
        attn = self.act(attn)
        return x * attn


class ConvDW_Additive(nn.Module):
    """深度可分离卷积 + 加性残差分支，用于 2×2 因子消融。

    与 CSG 的关键差异（卷积顺序一致，仅融合机制 + 激活函数不同）：
      - CSG：        1×1 conv → DW k×k conv → BN → Sigmoid → 乘性门控 (x * attn)
      - ConvDW：     1×1 conv → DW k×k conv → BN → ReLU   → 加性残差 (x + refined)

    支持 k=3 和 k=7 两个变体，与 CSG k=3/k=7 构成完整的 2×2 因子设计，
    用于分别评估卷积核大小和融合机制的独立贡献。
    """

    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.pointwise = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.depthwise = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pointwise(x)
        out = self.depthwise(out)
        out = self.norm(out)
        out = self.act(out)
        return x + out


# 向后兼容别名
Conv3x3_Variant = ConvDW_Additive


class SelfAttention_Variant(nn.Module):
    """标准多头自注意力分支，用于展示高计算代价对比。"""

    def __init__(self, dim: int, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        num_heads = _pick_num_heads(dim)
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attn_drop,
            batch_first=True,
        )
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2).contiguous()
        seq = self.norm(seq)
        attn_out, _ = self.attn(seq, seq, seq, need_weights=False)
        attn_out = self.proj_drop(attn_out)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, c, h, w)
        return x + attn_out


def build_guidance_module(
    guide_type: str,
    dim: int,
    kernel_size: int = 7,
    attn_drop: float = 0.0,
) -> nn.Module | None:
    """根据实验配置构造对应的引导模块。

    2×2 因子消融设计（bottleneck 位置）：
      - conv3x3 / conv7x7：加性残差 + ReLU，控制「卷积核大小」变量
      - csg_k3 / csg：     乘性门控 + Sigmoid，控制「卷积核大小」变量
      - conv3x3 vs csg_k3：k=3 下比较融合机制
      - conv7x7 vs csg：    k=7 下比较融合机制
    """
    if guide_type == "none":
        return None
    if guide_type == "csg":
        return CSG_Module(dim=dim, kernel_size=kernel_size)
    if guide_type == "csg_k3":
        return CSG_Module(dim=dim, kernel_size=3)
    if guide_type == "conv3x3":
        return ConvDW_Additive(dim=dim, kernel_size=3)
    if guide_type == "conv7x7":
        return ConvDW_Additive(dim=dim, kernel_size=7)
    if guide_type == "self_attn":
        return SelfAttention_Variant(dim=dim, attn_drop=attn_drop, proj_drop=attn_drop)
    raise ValueError(f"不支持的 guide_type: {guide_type}")
