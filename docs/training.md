# Training and inference

Run commands from the repository root after [installation](../README.md#installation).
The four [training recipes](../configs/_libero.py) use LoRA, a global batch
of 16, two FSDP devices, seed 0, and an action horizon of 10. The learning rate
warms up for 10,000 updates to 0.00005 and stays constant. EMA is disabled.

| Backbone | Baseline | Region supervision | Initial OpenPI parameters | Normalization |
| --- | --- | --- | --- | --- |
| [π₀](../configs/pi0.py) | `pi0_stock` | `pi0_cora` | `pi0_base` | Mean and standard deviation |
| [π₀.₅](../configs/pi05.py) | `pi05_stock` | `pi05_cora` | `pi05_libero` | Quantiles |

π₀ applies the extra delta transform to the first six action dimensions before
normalization. Its continuous state token precedes the action queries, so CORA
skips that token. π₀.₅ uses the stored actions directly and starts at suffix index zero.

Run `uv run --locked python scripts/train.py --help` to list the four paper recipes.
[Upstream OpenPI presets](../src/openpi/training/configs/upstream.py) remain available
by name. For example, `uv run --locked python scripts/train.py debug --help` shows
the options for a synthetic training run.

## Data

```bash
uv run --locked python scripts/prepare_libero.py
```

The script downloads [GuidedVLA's LIBERO snapshot](https://huggingface.co/datasets/ybwowen/libero/tree/477f79595e4bc55829706fc655419523ae1da3b9)
into `data/libero`. It checks the SHA-256 hashes of 347 Parquet files and two
metadata files, then writes `validation.json` for training and resume checks.
To use an existing snapshot, set `AFTERIMAGE_DATA` to its root and run the
same command with `--verify-only`. Keep that variable set for subsequent commands.

The dataset has 1,722 demonstrations across 40 tasks. Each frame contains
`agentview_attention_object_mask` and `wrist_attention_object_mask`. Each is
a 16 × 16 array of fractional occupancies in [0, 1]. The third camera is padding.
Both methods disable spatial augmentation to preserve alignment and apply color
augmentation only to RGB.

## Fine-tuning

Compute statistics once for each backbone you plan to use. The Stock recipe
reads the same states and actions as its CORA counterpart.

```bash
uv run --locked python scripts/compute_norm_stats.py pi0_stock
uv run --locked python scripts/compute_norm_stats.py pi05_stock
```

The tokenizer and initial parameters download on first use. To reuse local
files, set `OPENPI_DATA_HOME` to the OpenPI cache and `AFTERIMAGE_PI0_PARAMS`
or `AFTERIMAGE_PI05_PARAMS` to the corresponding Orbax `params` directory.

Choose a configuration and a fresh experiment name. For example, run these
commands separately to compare the two π₀ policies.

```bash
uv run --locked python scripts/train.py pi0_stock --exp-name libero
uv run --locked python scripts/train.py pi0_cora --exp-name libero
```

The public recipes run 20,000 optimizer updates. The original experiments
used a 30K schedule and selected the 20K checkpoints for transfer evaluation.
Here checkpoint directory numbers count completed optimizer updates. Training
writes to `checkpoints/<config>/<exp-name>/<step>`. To continue an interrupted
run, repeat the same command with `--resume`. For one GPU, add `--fsdp-devices 1`
and adjust `--batch-size` to fit device memory.

## Inference

Use a checkpoint you trained. Keep the `params` and `assets` directories together.
CORA checks the saved method configuration before loading weights.

```bash
uv run --locked python scripts/serve_policy.py policy:checkpoint \
    --policy.config pi0_cora --policy.dir checkpoints/pi0_cora/libero/20000
```

In another terminal, send a synthetic observation to the local server.

```bash
uv run --locked python examples/libero/infer.py
```

The example checks the interface only. For real observations, pass two HWC
RGB images, an eight-dimensional robot state, and a language instruction.
The response contains a chunk of ten seven-dimensional actions. No masks are
required. The server listens on `127.0.0.1:8000` by default.
