import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ridgefield_net.config import load_config
from ridgefield_net.data import EVUAVDataset, evuav_collate
from ridgefield_net.losses import RidgeFieldLoss
from ridgefield_net.metrics import MetricAccumulator
from ridgefield_net.models import RidgeFieldNet, build_sparse_input


def parse_args():
    parser = argparse.ArgumentParser(description="Train RidgeField-Net on EV-UAV.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML configuration file.")
    parser.add_argument("--resume", default="",
                        help="Resume training from a checkpoint, such as outputs/latest.pth.")
    parser.add_argument("--reset-lr", type=float, default=0.0,
                        help="Restart the learning rate schedule at this value when resuming.")
    parser.add_argument("--sanity-iters", type=int, default=0,
                        help="Stop after this many training iterations for a quick check.")
    parser.add_argument("--data-root", default="",
                        help="Override data.root with the path to the EV-UAV dataset.")
    parser.add_argument("--opts", nargs="*", default=None,
                        help="Override YAML settings with key=value pairs, e.g. train.epochs=40.")
    return parser.parse_args()


def setup_distributed():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world > 1
    if distributed:
        # Allow GPUs without peer-to-peer access. Set NCCL_P2P_DISABLE to override this default.
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
    else:
        local_rank = 0
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    return distributed, dist.get_rank() if distributed else 0, device


def seed_all(seed, rank):
    value = int(seed) + int(rank)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def is_main(rank):
    return rank == 0


def save_state(path, model, optimizer, scheduler, scaler, epoch, cfg):
    state = {
        "model": (model.module if isinstance(model, DDP) else model).state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(), "epoch": int(epoch), "config": cfg.to_dict(),
    }
    torch.save(state, path)


def load_state(path, model, optimizer=None, scheduler=None, scaler=None, device="cpu"):
    state = torch.load(path, map_location=device)
    target = model.module if isinstance(model, DDP) else model
    target.load_state_dict(state["model"], strict=True)
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and "scaler" in state:
        scaler.load_state_dict(state["scaler"])
    return int(state.get("epoch", -1)) + 1


@torch.no_grad()
def validate(model_ref, loader, cfg, device):
    model_ref.eval()
    accum = MetricAccumulator(cfg)
    query_chunk = int(cfg.eval.event_query_chunk)
    for batch in loader:
        sparse = build_sparse_input(batch, cfg, device)
        dense = model_ref(sparse)
        coords = batch["coords_xyz"].to(device)
        bids = batch["event_batch_ids"].to(device)
        probs = model_ref.query_probs_chunked(dense, coords, bids, query_chunk).cpu().numpy()
        batch_ids = batch["event_batch_ids"].numpy()
        for sample_id in range(len(batch["sample_names"])):
            mask = batch_ids == sample_id
            accum.update(
                probs[mask], batch["labels"].numpy()[mask], batch["coords_xyz"].numpy()[mask],
                batch["coords_raw"].numpy()[mask], batch["inst_ids"].numpy()[mask],
            )
    accum.merge_distributed(device)
    return accum.summary()


def main():
    args = parse_args()
    distributed, rank, device = setup_distributed()
    overrides = list(args.opts or [])
    if args.data_root:
        overrides.append(f"data.root={args.data_root}")
    cfg = load_config(args.config, overrides)
    seed_all(cfg.train.seed, rank)
    output = Path(cfg.experiment.output_dir)
    if is_main(rank):
        output.mkdir(parents=True, exist_ok=True)
        (output / "config_used.json").write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    if args.sanity_iters:
        print(f"rank={rank} device={device} distributed={distributed} initialized", flush=True)

    model = RidgeFieldNet(cfg).to(device)
    if args.sanity_iters:
        print(f"rank={rank} model built", flush=True)
    model_ref = model
    if distributed:
        model = DDP(model, device_ids=[device.index], output_device=device.index, find_unused_parameters=False)
        model_ref = model.module
        if args.sanity_iters:
            print(f"rank={rank} DDP wrapped", flush=True)
    criterion = RidgeFieldLoss(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(cfg.train.epochs), eta_min=float(cfg.train.min_lr)
    )
    # Large initial gradients from sparse convolutions and 3D skeletonization
    # can overflow the first AMP step. Start with a lower loss scale.
    scaler = GradScaler(
        enabled=bool(cfg.train.amp) and device.type == "cuda",
        init_scale=1024.0, growth_interval=2000,
    )
    start_epoch = load_state(args.resume, model, optimizer, scheduler, scaler, device) if args.resume else 0
    if args.resume and args.reset_lr > 0:
        for group in optimizer.param_groups:
            group["lr"] = float(args.reset_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(int(cfg.train.epochs) - start_epoch, 1),
            eta_min=float(args.reset_lr) * 0.1,
        )
    if args.sanity_iters:
        print(f"rank={rank} optimizer ready", flush=True)

    train_set = EVUAVDataset(cfg, "train")
    val_set = EVUAVDataset(cfg, "val")
    train_sampler = DistributedSampler(train_set, shuffle=True) if distributed else None
    # Shard validation by sequence without padding so each sequence counts once.
    val_sampler = range(rank, len(val_set), dist.get_world_size()) if distributed else None
    train_loader = DataLoader(
        train_set, batch_size=int(cfg.train.per_gpu_batch_size), shuffle=train_sampler is None,
        sampler=train_sampler, num_workers=int(cfg.data.num_workers), pin_memory=True,
        collate_fn=evuav_collate, drop_last=False,
    )
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False, sampler=val_sampler,
        num_workers=int(cfg.data.num_workers), pin_memory=True, collate_fn=evuav_collate,
    )
    if args.sanity_iters:
        print(f"rank={rank} loaders ready", flush=True)
    if is_main(rank):
        print(f"train={len(train_set)} val={len(val_set)} params={sum(p.numel() for p in model_ref.parameters()) / 1e6:.3f}M")
    best_iou = -1.0
    history_path = output / "validation.jsonl"
    if is_main(rank):
        history = []
        if args.resume and history_path.is_file():
            history = [json.loads(row) for row in history_path.read_text().splitlines()]
            history = [v for v in history if v["epoch"] <= start_epoch]
            for v in history:
                best_iou = max(best_iou, v["IoU"])
        history_path.write_text("".join(json.dumps(v) + "\n" for v in history))
    sanity_seen = 0

    for epoch in range(start_epoch, int(cfg.train.epochs)):
        train_set.set_epoch(epoch)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        for iteration, batch in enumerate(train_loader):
            if args.sanity_iters:
                print(f"rank={rank} batch={iteration + 1} loaded", flush=True)
            sparse = build_sparse_input(batch, cfg, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=bool(cfg.train.amp) and device.type == "cuda"):
                dense = model(sparse)
                losses = criterion(model_ref, dense, batch)
                loss = losses["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            finite_grads = all(
                p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
            )
            if finite_grads:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip_norm))
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            sanity_seen += 1
            if is_main(rank) and ((iteration + 1) % 10 == 0 or iteration + 1 == len(train_loader)):
                print(f"epoch {epoch + 1:03d} iter {iteration + 1:03d}/{len(train_loader)} "
                      f"loss={loss.item():.5f} seg={losses['seg'].item():.5f} "
                      f"psc={losses['skel'].item():.5f} vol={losses['vol'].item():.5f}", flush=True)
            if args.sanity_iters and sanity_seen >= args.sanity_iters:
                if is_main(rank):
                    torch.save({"model": model_ref.state_dict(), "config": cfg.to_dict()}, output / "sanity.pth")
                if distributed:
                    dist.barrier()
                if distributed:
                    dist.destroy_process_group()
                return
        scheduler.step()
        if (epoch + 1) % int(cfg.train.eval_interval) == 0:
            summary = validate(model_ref, val_loader, cfg, device)
            if is_main(rank):
                print(f"epoch {epoch + 1:03d} val={json.dumps(summary, ensure_ascii=False)}", flush=True)
                with history_path.open("a", encoding="utf-8") as history_file:
                    history_file.write(json.dumps(dict(epoch=epoch + 1, **summary)) + "\n")
                save_state(output / "latest.pth", model, optimizer, scheduler, scaler, epoch, cfg)
                if summary["IoU"] > best_iou:
                    best_iou = summary["IoU"]
                    save_state(output / "best.pth", model, optimizer, scheduler, scaler, epoch, cfg)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
