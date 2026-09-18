#!/usr/bin/env python3
"""多随机种子实验脚本。

对指定的模型列表在 Kvasir-SEG 上训练，在 Kvasir test 和 CVC-ClinicDB 上测试，
每个模型跑 3 个随机种子，收集 mean±std。

用法:
    python scripts/run_multiseed.py              # 所有模型
    python scripts/run_multiseed.py --models unet csgmamba  # 指定模型
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_CONFIGS = {
    "unet": {
        "flags": "--network unet --guide_type none --loss_type bce_dice --epochs 300 --batch_size 32",
        "description": "U-Net",
    },
    "resunet": {
        "flags": "--network resunet --guide_type none --loss_type bce_dice --epochs 300 --batch_size 32",
        "description": "ResUNet",
    },
    "pranet": {
        "flags": "--network pranet --guide_type none --loss_type bce_dice --epochs 300 --batch_size 32",
        "description": "PraNet",
    },
    "transunet": {
        "flags": "--network transunet --guide_type none --loss_type bce_dice --epochs 300 --batch_size 16",
        "description": "TransUNet",
    },
    "csgmamba": {
        # bottleneck-only = 论文最终主模型
        "flags": "--network csgmamba --guide_type csg --csg_kernel 7 --csg_position bottleneck --loss_type bce_dice --epochs 300 --batch_size 32",
        "description": "CSG-Mamba (bottleneck)",
    },
    "vm_unet": {
        "flags": "--network vmunet --guide_type none --loss_type bce_dice --epochs 300 --batch_size 32",
        "description": "VM-UNet (w/o CSG)",
    },
    "vmunetv2": {
        "flags": "--network vmunetv2 --guide_type none --loss_type bce_dice --epochs 300 --batch_size 32",
        "description": "VM-UNetV2 (SDI)",
    },
}

SEEDS = [42, 123, 999]

ZERO_SHOT = (
    "./data/CVC-ClinicDB/val/",
    "./data/CVC-ColonDB/",
)
ZERO_SHOT_NAMES = (
    "CVC-ClinicDB",
    "CVC-ColonDB",
)


def build_cmd(model_key: str, seed: int, work_dir: str) -> str:
    cfg = MODEL_CONFIGS[model_key]
    test_data_path = " ".join(ZERO_SHOT)
    test_data_name = " ".join(ZERO_SHOT_NAMES)
    return (
        f"cd {BASE_DIR} && python train.py "
        f"--datasets kvasir "
        f"--seed {seed} "
        f"--work_dir {work_dir} "
        f"{cfg['flags']} "
        f"--test_data_path {test_data_path} "
        f"--test_data_name {test_data_name}"
    )


def parse_metrics_from_stdout(stdout: str) -> dict:
    """从 train.py 的 stdout 中解析 test/in-domain 和 zero-shot 指标。"""
    result = {}

    # 同域测试: test of best model, loss: ..., miou: ..., dice: ..., hd95: ..., accuracy: ..., specificity: ..., sensitivity: ...
    in_domain_pattern = r"test of best model.*?miou: ([\d.]+).*?dice: ([\d.]+).*?hd95: ([\d.]+).*?accuracy: ([\d.]+).*?sensitivity: ([\d.]+)"
    m = re.search(in_domain_pattern, stdout)
    if m:
        result["kvasir"] = {
            "miou": float(m.group(1)),
            "dice": float(m.group(2)),
            "hd95": float(m.group(3)),
            "accuracy": float(m.group(4)),
            "sensitivity": float(m.group(5)),
        }

    # 零样本测试: test_datasets_name: XXX ... test of best model, ...
    # 用 DOTALL 兼容两种格式: subprocess stdout (仅 \n 分隔) 和 logger 文件 (含时间戳前缀)
    zero_shot_blocks = re.findall(
        r"test_datasets_name: (\S+).*?test of best model.*?miou: ([\d.]+).*?dice: ([\d.]+).*?hd95: ([\d.]+).*?accuracy: ([\d.]+).*?sensitivity: ([\d.]+)",
        stdout,
        re.DOTALL,
    )
    for name, miou, dice, hd95, acc, sens in zero_shot_blocks:
        result[name] = {
            "miou": float(miou),
            "dice": float(dice),
            "hd95": float(hd95),
            "accuracy": float(acc),
            "sensitivity": float(sens),
        }

    return result


def collect_results(model_key: str, work_dirs: list) -> dict:
    """从多个 seed 的日志中收集指标并计算 mean±std。"""
    all_results = defaultdict(lambda: defaultdict(list))

    for work_dir in work_dirs:
        # 从 info.log 中也可以提取，但更简单的是直接用 train.py 输出
        log_path = os.path.join(work_dir, "log", "train.info.log")
        if not os.path.exists(log_path):
            print(f"  [WARN] log not found: {log_path}")
            continue

        with open(log_path) as f:
            content = f.read()

        metrics = parse_metrics_from_stdout(content)
        for dataset, vals in metrics.items():
            for metric, value in vals.items():
                all_results[dataset][metric].append(value)

    summary = {}
    for dataset, metrics in all_results.items():
        summary[dataset] = {}
        for metric, values in metrics.items():
            import numpy as np

            arr = np.array(values)
            summary[dataset][metric] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)),
                "values": [float(v) for v in arr],
            }

    return summary


def run_experiments(models: list, seeds: list, dry_run: bool = False):
    """顺序运行所有实验。"""
    print("=" * 80)
    print("Multi-Seed Experiment Runner")
    print(f"Models: {models}")
    print(f"Seeds: {seeds}")
    print(f"Total runs: {len(models) * len(seeds)}")
    print("=" * 80)

    all_summaries = {}

    for model_key in models:
        cfg = MODEL_CONFIGS[model_key]
        print(f"\n{'='*60}")
        print(f"Model: {cfg['description']} ({model_key})")
        print(f"{'='*60}")

        work_dirs = []
        for seed in seeds:
            model_slug = model_key.replace("_", "-")
            work_dir = os.path.join(BASE_DIR, "results", f"multiseed_{model_slug}_seed{seed}")
            cmd = build_cmd(model_key, seed, work_dir)

            print(f"\n  Seed={seed}: {work_dir}")
            print(f"  CMD: {cmd}")

            if dry_run:
                print("  [DRY-RUN] skipped")
                work_dirs.append(work_dir)
                continue

            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"  [ERROR] returncode={result.returncode}")
                print(f"  STDERR: {result.stderr[-500:]}")
            else:
                print(f"  [OK] completed")
                # Parse and show key metrics
                metrics = parse_metrics_from_stdout(result.stdout)
                for ds, vals in metrics.items():
                    print(f"    {ds}: dice={vals.get('dice', '?'):.4f}, hd95={vals.get('hd95', '?'):.2f}")

            work_dirs.append(work_dir)

        # Collect results
        print(f"\n  Collecting results for {cfg['description']}...")
        summary = collect_results(model_key, work_dirs)
        all_summaries[model_key] = summary

        # Print summary
        for dataset, metrics in summary.items():
            miou = metrics.get("miou", {})
            dice = metrics.get("dice", {})
            hd95 = metrics.get("hd95", {})
            print(f"  {dataset}: mIoU={miou.get('mean', 0):.4f}±{miou.get('std', 0):.4f}, "
                  f"Dice={dice.get('mean', 0):.4f}±{dice.get('std', 0):.4f}, "
                  f"HD95={hd95.get('mean', 0):.2f}±{hd95.get('std', 0):.2f}")

    # Final summary table
    print("\n" + "=" * 80)
    print(f"FINAL SUMMARY (mean±std over {len(seeds)} seeds)")
    print("=" * 80)

    for dataset in ["kvasir", "CVC-ClinicDB", "CVC-ColonDB"]:
        print(f"\n--- {dataset} ---")
        header = f"{'Model':<30} {'mIoU':>18} {'Dice':>18} {'HD95':>18}"
        print(header)
        print("-" * len(header))
        for model_key in models:
            cfg = MODEL_CONFIGS[model_key]
            ds_data = all_summaries.get(model_key, {}).get(dataset, {})
            miou = ds_data.get("miou", {})
            dice = ds_data.get("dice", {})
            hd95 = ds_data.get("hd95", {})
            miou_str = f"{miou.get('mean', 0):.4f}±{miou.get('std', 0):.4f}" if miou else "N/A"
            dice_str = f"{dice.get('mean', 0):.4f}±{dice.get('std', 0):.4f}" if dice else "N/A"
            hd95_str = f"{hd95.get('mean', 0):.2f}±{hd95.get('std', 0):.2f}" if hd95 else "N/A"
            print(f"{cfg['description']:<30} {miou_str:>18} {dice_str:>18} {hd95_str:>18}")

    # Save to JSON
    out_path = os.path.join(BASE_DIR, "results", "multiseed_summary.json")
    with open(out_path, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nSummary saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-seed experiment runner")
    parser.add_argument("--models", nargs="*", default=list(MODEL_CONFIGS.keys()),
                        choices=list(MODEL_CONFIGS.keys()),
                        help="Models to run (default: all)")
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS),
                        help=f"Seeds to run (default: {SEEDS})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--collect-only", action="store_true",
                        help="Only collect results from existing runs")
    args = parser.parse_args()

    if args.collect_only:
        all_summaries = {}
        for model_key in args.models:
            cfg = MODEL_CONFIGS[model_key]
            model_slug = model_key.replace("_", "-")
            work_dirs = [
                os.path.join(BASE_DIR, "results", f"multiseed_{model_slug}_seed{seed}")
                for seed in args.seeds
            ]
            summary = collect_results(model_key, work_dirs)
            all_summaries[model_key] = summary
            print(f"\n{cfg['description']}:")
            for dataset, metrics in summary.items():
                miou = metrics.get("miou", {})
                dice = metrics.get("dice", {})
                hd95 = metrics.get("hd95", {})
                print(f"  {dataset}: mIoU={miou.get('mean', 0):.4f}±{miou.get('std', 0):.4f}, "
                      f"Dice={dice.get('mean', 0):.4f}±{dice.get('std', 0):.4f}, "
                      f"HD95={hd95.get('mean', 0):.2f}±{hd95.get('std', 0):.2f}")

        # Save to JSON
        out_path = os.path.join(BASE_DIR, "results", "multiseed_summary.json")
        with open(out_path, "w") as f:
            json.dump(all_summaries, f, indent=2)
        print(f"\nSummary saved to: {out_path}")

        # Final summary table
        print("\n" + "=" * 80)
        print(f"FINAL SUMMARY (mean±std over {len(args.seeds)} seeds)")
        print("=" * 80)
        for dataset in ["kvasir", "CVC-ClinicDB", "CVC-ColonDB"]:
            print(f"\n--- {dataset} ---")
            header = f"{'Model':<30} {'mIoU':>18} {'Dice':>18} {'HD95':>18}"
            print(header)
            print("-" * len(header))
            for model_key in args.models:
                cfg = MODEL_CONFIGS[model_key]
                ds_data = all_summaries.get(model_key, {}).get(dataset, {})
                miou = ds_data.get("miou", {})
                dice = ds_data.get("dice", {})
                hd95 = ds_data.get("hd95", {})
                miou_str = f"{miou.get('mean', 0):.4f}±{miou.get('std', 0):.4f}" if miou else "N/A"
                dice_str = f"{dice.get('mean', 0):.4f}±{dice.get('std', 0):.4f}" if dice else "N/A"
                hd95_str = f"{hd95.get('mean', 0):.2f}±{hd95.get('std', 0):.2f}" if hd95 else "N/A"
                print(f"{cfg['description']:<30} {miou_str:>18} {dice_str:>18} {hd95_str:>18}")
        return

    run_experiments(args.models, args.seeds, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
