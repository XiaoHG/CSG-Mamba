# 本机环境与测试

已创建 Conda 环境 `polyp_seg`，Python 3.11，PyTorch 2.5.1、torchvision 0.20.1、
timm 0.9.16、NumPy 1.26.4，以及项目所需的通用依赖。

```bash
conda activate polyp_seg
python -m pip check
```

如果 shell 尚未初始化 Conda：

```bash
source /Users/xiaohg/miniconda3/etc/profile.d/conda.sh
conda activate polyp_seg
```

可在另一台 Apple Silicon Mac 上重建：

```bash
conda env create -f environment.macos.yml
```

当前安装的全部 Python 包版本保存在
`results/environment_check/requirements-macos.lock.txt`。

## 本机运行范围

本机是 Apple M4 / macOS / arm64，16 GB 内存；PyTorch MPS 可用，CUDA 不可用。
原 `requirements.txt` 的 `causal-conv1d`、`mamba-ssm` 是 CUDA 相关依赖，
未在本机安装。CSG-Mamba、VM-UNet、VM-UNetV2 的 selective-scan 扩展无法在本机原生运行。
完整 Mamba 实验仍需要支持该扩展的 CUDA 机器；在那里安装 `requirements.txt`。
本次未下载预训练权重。

已为训练入口和 engine 添加 `--device auto/cuda/mps/cpu` 支持，自动模式依次选择
CUDA、MPS、CPU。数据在传入 MPS 时直接转换为 float32，避免 NumPy 数据默认
float64 导致 MPS 报错。模型复杂度统计跟随模型所在设备。

CSG-Mamba 的算子导入支持已有的独立 `selective_scan` 包，以及
`mamba_ssm.ops.selective_scan_interface`。缺少这两个实现时给出明确错误，
不会使用替代算法冒充 CSG-Mamba 运行结果。

## 本次实际命令

CSG-Mamba 启动验证（因 CUDA selective-scan 不可用而失败，日志已保留）：

```bash
python train.py --network csgmamba --guide_type csg --epochs 1 \
    --batch_size 2 --num_workers 0 --disable_pretrain \
    --work_dir results/environment_check/csgmamba
```

U-Net 完整一轮训练、验证、测试，使用 256×256 输入、800/100/100 对 Kvasir 数据：

```bash
MPLBACKEND=Agg python -u train.py --network unet --datasets kvasir \
    --device mps --epochs 1 --batch_size 2 --num_workers 0 \
    --disable_pretrain --work_dir results/environment_check/unet_epoch1
```

控制台日志分别为 `results/environment_check/csgmamba_attempt.log` 和
`results/environment_check/unet_epoch1.log`。
U-Net 的模型、TensorBoard 日志及预测图保存在
`results/environment_check/unet_epoch1/`。
一轮训练仅用于验证环境和流程，其指标不能作为模型性能结论。

## 本次执行结果

U-Net 一轮训练已完成，进程退出码为 0；完整读取 800 个训练样本、100 个验证样本
和 100 个测试样本。测试 Dice 为 0.5037，mIoU 为 0.3690，loss 为 1.0157。
模型检查点已保存，重新加载校验通过，参数均为有限值，预测图已生成。
结构化报告：`results/environment_check/test_report.json`。
CSG-Mamba 启动失败的原因仍为本机缺少 CUDA selective-scan 扩展。

## 2026-12-08：训练时 watchdog 内核崩溃

用户提供的 panic 显示 watchdogd 连续 92 秒未响应，并报告
`18 swapfiles and LOW swap space`。这是系统级崩溃，单凭这份日志不能确定
唯一根因；16 GB 统一内存上的训练内存压力是主要排查方向。
原命令未指定批大小与加载进程数，会沿用 CUDA 实验配置的 batch size 32、
4 个 DataLoader 进程，并自动选用 MPS。U-Net 约有 3104 万参数，训练时还需
保存梯度、AdamW 状态和中间激活，内存用量远大于模型权重文件。

训练入口现已对 MPS 使用保守默认值：未显式指定时 batch size 至多 2、
num_workers 为 0，关闭 CUDA 专用的 pin_memory，并将 MPS 分配上限设为
Metal 建议工作集的 60%。这个上限仅约束 MPS 分配器，不是整个系统或 Python
进程的内存上限，也不能保证修复操作系统或驱动的问题。
每轮开始释放 MPS 空闲缓存，恢复训练后及时释放检查点引用，每批结束释放输出引用。
CUDA 继续使用原配置默认值。最终生效的设备和批大小会打印并写入日志。

重新运行：

```bash
conda activate polyp_seg
python train.py --network unet --datasets kvasir --loss_type bce_dice --epochs 300
```

此命令在本机使用 MPS / batch size 2 / num_workers 0。内存仍紧张时可追加
`--batch_size 1`；不要通过将 `PYTORCH_MPS_HIGH_WATERMARK_RATIO` 设为 0
来绕过内存保护。更改 batch size 会影响 BatchNorm 和优化过程，正式对比实验
需要记录实际配置。

当前终端的默认 `python` 指向 Conda base（Python 3.13），其 PyTorch 缺少
`libtorch_cpu.dylib`；本项目使用的是 `polyp_seg`（Python 3.11 / PyTorch 2.5.1）。
请先激活该环境。这与 watchdog 内核崩溃是两个独立问题。

修复后使用真实 Kvasir 子集（8 个训练、2 个验证、2 个测试样本）完成了
2 轮训练、验证和测试，8 次优化步骤的 loss 和保存参数均为有限值，
检查点重新加载及预测图生成通过。步骤结束时采样的 MPS 驱动内存最大约
2.54 GiB，Python 进程峰值 RSS 约 0.86 GiB；两种口径不可相加作为系统
总内存，也不代表训练瞬时峰值。未执行完整 300 轮稳定性验证。
验证报告保存在 `results/memory_fix_check/report.json`，
训练日志保存在 `results/memory_fix_check/train.info.log`。
