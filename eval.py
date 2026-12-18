"""Evaluate complete EV-UAV sequences on one or more GPUs."""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from ridgefield_net.config import load_config
from ridgefield_net.data import EVUAVDataset, evuav_collate
from ridgefield_net.metrics import MetricAccumulator
from ridgefield_net.models import RidgeFieldNet, build_sparse_input
from train import setup_distributed


def main():
    parser = argparse.ArgumentParser(description="Evaluate RidgeField-Net on EV-UAV.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML configuration file.")
    parser.add_argument("--checkpoint", default="checkpoints/best.pth",
                        help="Model weights to evaluate (default: checkpoints/best.pth).")
    parser.add_argument("--split", default="test", choices=["val", "test"],
                        help="Dataset split to evaluate (default: test).")
    parser.add_argument("--output", default="",
                        help="Override the output path for the JSON metrics file.")
    parser.add_argument("--data-root", default="",
                        help="Override data.root with the path to the EV-UAV dataset.")
    parser.add_argument("--no-save", action="store_true",
                        help="Print the metrics without writing a JSON file.")
    args = parser.parse_args()
    distributed, rank, device = setup_distributed()
    try:
        evaluate(args, device, rank, dist.get_world_size() if distributed else 1)
    finally:
        if distributed:
            dist.destroy_process_group()


def evaluate(args, device, rank, world_size):
    overrides = [f"data.root={args.data_root}"] if args.data_root else None
    cfg = load_config(args.config, overrides)
    model = RidgeFieldNet(cfg).to(device).eval()
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state, strict=True)
    dataset = EVUAVDataset(cfg, args.split)
    # Keep each trajectory intact for clDice and Frag by assigning whole sequences to ranks.
    indices = range(rank, len(dataset), world_size)
    loader = DataLoader(dataset, batch_size=1, sampler=indices, num_workers=int(cfg.data.num_workers),
                        pin_memory=True, collate_fn=evuav_collate)
    accum = MetricAccumulator(cfg)
    with torch.no_grad():
        for number, batch in enumerate(loader, 1):
            dense = model(build_sparse_input(batch, cfg, device))
            probs = model.query_probs_chunked(
                dense, batch["coords_xyz"].to(device), batch["event_batch_ids"].to(device), int(cfg.eval.event_query_chunk)
            ).cpu().numpy()
            accum.update(
                probs, batch["labels"].numpy(), batch["coords_xyz"].numpy(),
                batch["coords_raw"].numpy(), batch["inst_ids"].numpy(),
            )
            if world_size == 1:
                print(f"{number}/{len(loader)} {batch['sample_names'][0]}", flush=True)
    # Sum event counts and per-sequence scores across ranks before computing global metrics.
    accum.merge_distributed(device)
    if rank != 0:
        return
    result = accum.summary()
    if result["samples"] != len(dataset):
        raise RuntimeError("The number of evaluated sequences does not match the dataset size.")
    result["split"] = args.split
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not args.no_save:
        output = args.output or str(Path(cfg.experiment.output_dir) / f"{args.split}_metrics.json")
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
