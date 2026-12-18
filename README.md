# RidgeField-Net: Continuous Spatio-Temporal Tube Fields for Tiny UAV Detection in Event Streams (ACM MM 2026)

[Paper](https://dl.acm.org/doi/10.1145/3767308.3835089) · [Pretrained weights](checkpoints/best.pth) · [Configuration](config.yaml)

RidgeField-Net represents tiny UAV trajectories as continuous spatio-temporal tube fields. A sparse 3D encoder extracts local features, and an implicit decoder predicts the foreground probability at each event location. During training, patch-wise skeleton consistency and volumetric sparsity regularization help recover fragmented trajectories and suppress background responses.

![RidgeField-Net architecture and training objectives](overview.png)

## EV-UAV Test Results

We retrained RidgeField-Net for this release. The table shows how the included checkpoint performs on the EV-UAV test set.

| Model | IoU (%) ↑ | ACC (%) ↑ | Dice (%) ↑ | clDice (%) ↑ | Pd (%) ↑ | Fa (×10⁻⁴) ↓ | Frag ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| RidgeField-Net | 84.85 | 91.68 | 91.81 | 94.39 | 93.97 | 0.1054 | 0.5375 |

## Installation

We tested RidgeField-Net on Linux with Python 3.8, PyTorch 1.9.1+cu111, spconv-cu113 2.3.6 and NVIDIA RTX 3090 GPUs.

```bash
conda create -n ridgefield-net python=3.8
conda activate ridgefield-net
python -m pip install -r requirements.txt
```

## Data Preparation

Download [EV-UAV](https://github.com/ChenYichen9527/EV-UAV) and keep the official splits. The dataset root should contain `train/`, `val/` and `test/` with 99, 24 and 24 sequences, respectively. Each sequence is a single `.npz` file.

```bash
export EV_UAV_ROOT=/path/to/EV-UAV
```

## Evaluate the Pretrained Model

Run the following commands from the repository root. Evaluation uses [config.yaml](config.yaml) and [checkpoints/best.pth](checkpoints/best.pth) by default.

```bash
# Single GPU
CUDA_VISIBLE_DEVICES=0 python eval.py --data-root "$EV_UAV_ROOT"

# Two GPUs
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run \
  --nproc_per_node=2 eval.py --data-root "$EV_UAV_ROOT"
```

The script writes test results to `outputs/test_metrics.json`. Use `--split val` to evaluate the validation set or `--no-save` to print the metrics without writing a file. With multiple GPUs, each process evaluates complete sequences exactly once. The main process reports the combined results.

### Metrics

We retain all events for validation and testing and apply a foreground probability threshold of 0.9. We compute IoU, target-event accuracy (ACC) and Dice from event counts pooled over the entire split. Detection probability (Pd) and false alarm rate (Fa) follow the [EV-UAV evaluation code](https://github.com/ChenYichen9527/EV-UAV/blob/main/utils/eval.py), with 50 ms time slices and an instance coverage threshold of 0.0001. Each 8-connected component of false positives in a slice counts as one false alarm.

We compute [clDice and Frag](ridgefield_net/metrics.py) for each sequence and average the scores across sequences. We rasterize the predicted and ground-truth foreground events onto separate 96 × 72 × 48 grids, dilate each grid once and run 10 iterations of soft skeletonization. Frag measures the average number of extra predicted fragments per ground-truth skeleton component. It uses a skeleton threshold of 0.1 and 26-connectivity in 3D.

## Train from Scratch

We trained the released model for 80 epochs on two GPUs. For distributed training, set `--nproc_per_node` to the number of GPUs listed in `CUDA_VISIBLE_DEVICES`.

```bash
# Two GPUs
CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 python -m torch.distributed.launch \
  --nproc_per_node=2 --use_env train.py --data-root "$EV_UAV_ROOT"

# Single GPU
CUDA_VISIBLE_DEVICES=0 python train.py --data-root "$EV_UAV_ROOT"
```

The training script saves the checkpoint with the highest validation IoU to `outputs/best.pth`. Run the following command to evaluate it.

```bash
python eval.py --data-root "$EV_UAV_ROOT" --checkpoint outputs/best.pth
```

## Citation

```bibtex
@inproceedings{zhang2026ridgefield,
  author = {Mingjin Zhang and Shuaipeng Fan and Fei Gao and Jie Guo and Yunsong Li},
  title = {{RidgeField-Net}: Continuous Spatio-Temporal Tube Fields for Tiny {UAV} Detection in Event Streams},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year = {2026},
  doi = {10.1145/3767308.3835089}
}
```

## Acknowledgements

We thank the authors of [EV-UAV and EV-SpSegNet](https://github.com/ChenYichen9527/EV-UAV) for releasing the dataset and baseline code.

## Related Work

[THA-Net](https://github.com/Fs9Td/THA-Net) (IEEE TCSVT 2026)
