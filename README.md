<h1 align="center">
  <img src="assets/icons/venue.svg" width="122" height="22" alt="ICLR 2027"><br>
  AfterImage
</h1>

<p align="center">
  <strong>Object-Grounded Attention for Vision–Language–Action Policies</strong>
</p>

<p align="center">
  <a href="https://cyanhaze.github.io/">Kai Cheng</a> &nbsp;·&nbsp;
  <a href="https://yiyiliao.github.io/">Yiyi Liao <img src="assets/icons/mail.svg" height="14" alt="(corresponding author)"></a><br>
  Zhejiang University
</p>

<p align="center">
  <a href="https://cyanhaze.github.io/projects/AfterImage/"><img src="assets/icons/website.svg" height="26" alt="Website"></a>&thinsp;
  <a href="https://arxiv.org/abs/2612.34384" title="arXiv:2612.34384"><img src="assets/icons/arxiv.svg" height="26" alt="arXiv"></a>&thinsp;
  <a href="#citation"><img src="assets/icons/bibtex.svg" height="26" alt="BibTeX"></a>
</p>

<p align="center">
  <img src="assets/afterimage.png" width="100%" alt="A robotic arm reaches for a gold mug, leaving a trail of teal and amber afterimages.">
</p>

## Overview

This repository contains the official [JAX/Flax implementation](docs/architecture.md) of **AfterImage** for π₀ and π₀.₅.
[Conditional Object-Region Attention (CORA)](docs/method.md) adjusts action queries to focus on task-relevant patches.
Each update preserves the total attention that a query head assigns to images.
Only training requires object masks.

## Installation

Use Python 3.11 and [uv](https://docs.astral.sh/uv/) on Linux x86-64. Training targets CUDA 12.

```bash
git clone https://github.com/CyanHaze/AfterImage.git
cd AfterImage
uv sync --locked --extra dev
```

Run the CPU tests with synthetic inputs before downloading data or weights.

```bash
JAX_PLATFORMS=cpu uv run --locked --extra dev python -m pytest -q
```

## Quick Start

### Data preparation

Download and verify the [annotated LIBERO demonstrations](https://huggingface.co/datasets/ybwowen/libero) (about 32 GB).
Compute normalization statistics once per backbone. Stock and CORA share them.

```bash
uv run --locked python scripts/prepare_libero.py
uv run --locked python scripts/compute_norm_stats.py pi05_stock
```

### Training

The following command fine-tunes π₀.₅ with CORA on two GPUs. For a single GPU, append
`--fsdp-devices 1` and adjust `--batch-size` to fit memory.

```bash
uv run --locked python scripts/train.py pi05_cora --exp-name libero
```

| Backbone | Stock | CORA | Initial weights |
| :--- | :--- | :--- | :--- |
| [π₀](configs/pi0.py) | `pi0_stock` | `pi0_cora` | `pi0_base` |
| [π₀.₅](configs/pi05.py) | `pi05_stock` | `pi05_cora` | `pi05_libero` |

See the [training guide](docs/training.md) for local data, checkpoint selection and resuming a run.

### Inference

Serve your trained checkpoint, then run the example client in a second terminal.
This release does not include trained checkpoints or benchmark rollouts.

```bash
uv run --locked python scripts/serve_policy.py policy:checkpoint \
    --policy.config pi05_cora --policy.dir checkpoints/pi05_cora/libero/20000
```

```bash
uv run --locked python examples/libero/infer.py
```

## Citation

```bibtex
@inproceedings{cheng2027afterimage,
  author    = {Cheng, Kai and Liao, Yiyi},
  title     = {{AfterImage}: Object-Grounded Attention for Vision--Language--Action Policies},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://github.com/CyanHaze/AfterImage}
}
```

## Acknowledgments

AfterImage builds on [OpenPI](https://github.com/Physical-Intelligence/openpi) and its
[DexJoCo integration](https://github.com/brave-eai/dexjoco). We use GuidedVLA's object
annotations for [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).

## License

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for upstream attributions.
