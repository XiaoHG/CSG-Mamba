import os

import numpy as np
import torch
from tqdm import tqdm

from utils import compute_segmentation_metrics, save_imgs


def train_one_epoch(
    train_loader,
    model,
    criterion,
    optimizer,
    scheduler,
    epoch,
    step,
    logger,
    config,
    writer,
    ema_model=None,
):
    """训练一个 epoch。"""
    model.train()
    device = next(model.parameters()).device
    loss_list = []

    for iter_idx, data in enumerate(train_loader):
        step += 1
        optimizer.zero_grad(set_to_none=True)
        images, targets = data
        images = images.to(device=device, dtype=torch.float32, non_blocking=True)
        targets = targets.to(device=device, dtype=torch.float32, non_blocking=True)

        out = model(images)
        if isinstance(out, (tuple, list)):
            if len(out) == 3:
                # CSG-Mamba 深度监督：三个输出对应不同权重
                out_final, out_s2, out_s3 = out
                loss_final = criterion(out_final, targets)
                loss_s2 = criterion(out_s2, targets)
                loss_s3 = criterion(out_s3, targets)
                loss = loss_final + 0.5 * loss_s2 + 0.25 * loss_s3
                del out_final, out_s2, out_s3, loss_final, loss_s2, loss_s3
            else:
                loss = sum(criterion(o, targets) for o in out) / len(out)
        else:
            loss = criterion(out, targets)

        loss.backward()
        optimizer.step()

        if ema_model is not None:
            ema_model.update(model)

        loss_list.append(loss.item())
        now_lr = optimizer.state_dict()["param_groups"][0]["lr"]
        writer.add_scalar("train/loss", loss.item(), global_step=step)
        writer.add_scalar("train/lr", now_lr, global_step=step)

        if iter_idx % config.print_interval == 0:
            log_info = f"train: epoch {epoch}, iter:{iter_idx}, loss: {np.mean(loss_list):.4f}, lr: {now_lr:.8f}"
            print(log_info)
            logger.info(log_info)

        # Release batch outputs before allocating the next forward pass on MPS.
        del images, targets, out, loss, data

    return step


def val_one_epoch(
    test_loader,
    model,
    criterion,
    epoch,
    logger,
    config,
    ema_model=None,
):
    """验证一个 epoch，并输出医学分割常用指标。"""
    eval_model = ema_model.ema if ema_model is not None else model
    eval_model.eval()
    device = next(eval_model.parameters()).device
    preds = []
    gts = []
    loss_list = []

    with torch.no_grad():
        for data in tqdm(test_loader):
            img, msk = data
            img = img.to(device=device, dtype=torch.float32, non_blocking=True)
            msk = msk.to(device=device, dtype=torch.float32, non_blocking=True)

            out = eval_model(img)
            if isinstance(out, (tuple, list)):
                loss = criterion(out[0], msk)
                eval_out = out[0]
            else:
                loss = criterion(out, msk)
                eval_out = out
            loss_list.append(loss.item())

            gts.append(msk.squeeze(1).cpu().detach().numpy())
            preds.append(eval_out.squeeze(1).cpu().detach().numpy())

    metrics = compute_segmentation_metrics(preds, gts, threshold=config.threshold, skip_hd95=True)
    log_info = (
        f"val epoch: {epoch}, loss: {np.mean(loss_list):.4f}, "
        f"miou: {metrics['miou']:.4f}, dice: {metrics['dice']:.4f}, "
        f"accuracy: {metrics['accuracy']:.4f}, specificity: {metrics['specificity']:.4f}, "
        f"sensitivity: {metrics['sensitivity']:.4f}"
    )
    print(log_info)
    logger.info(log_info)

    return np.mean(loss_list), metrics['dice']


def test_one_epoch(
    test_loader,
    model,
    criterion,
    logger,
    config,
    test_data_name=None,
    ema_model=None,
):
    """在测试集上评估，并按间隔保存可视化结果。"""
    eval_model = ema_model.ema if ema_model is not None else model
    eval_model.eval()
    device = next(eval_model.parameters()).device
    preds = []
    gts = []
    loss_list = []

    with torch.no_grad():
        for idx, data in enumerate(tqdm(test_loader)):
            if len(data) == 3:
                img, msk, image_name = data
                image_name = image_name[0] if isinstance(image_name, (tuple, list)) else image_name
            else:
                img, msk = data
                image_name = None
            img = img.to(device=device, dtype=torch.float32, non_blocking=True)
            msk = msk.to(device=device, dtype=torch.float32, non_blocking=True)

            out = eval_model(img)
            if isinstance(out, (tuple, list)):
                loss = criterion(out[0], msk)
                eval_out = out[0]
            else:
                loss = criterion(out, msk)
                eval_out = out
            loss_list.append(loss.item())

            msk_np = msk.squeeze(1).cpu().detach().numpy()
            gts.append(msk_np)
            pred_np = eval_out.squeeze(1).cpu().detach().numpy()
            preds.append(pred_np)

            if image_name is not None or idx % config.save_interval == 0:
                save_imgs(
                    img,
                    msk_np,
                    pred_np,
                    idx,
                    os.path.join(config.work_dir, "outputs"),
                    config.datasets,
                    config.threshold,
                    test_data_name=test_data_name,
                    image_name=image_name,
                )

    metrics = compute_segmentation_metrics(preds, gts, threshold=config.threshold)
    if test_data_name is not None:
        log_info = f"test_datasets_name: {test_data_name}"
        print(log_info)
        logger.info(log_info)
    log_info = (
        f"test of best model, loss: {np.mean(loss_list):.4f}, "
        f"miou: {metrics['miou']:.4f}, dice: {metrics['dice']:.4f}, hd95: {metrics['hd95']:.4f}, "
        f"accuracy: {metrics['accuracy']:.4f}, specificity: {metrics['specificity']:.4f}, "
        f"sensitivity: {metrics['sensitivity']:.4f}"
    )
    print(log_info)
    logger.info(log_info)

    return np.mean(loss_list)
