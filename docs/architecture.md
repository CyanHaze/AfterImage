# A guide to the AfterImage implementation

Start with the [π₀](../configs/pi0.py) or [π₀.₅](../configs/pi05.py) recipe. Both use the same [LIBERO training settings](../configs/_libero.py) to create a Stock and a CORA configuration.

The `afterimage` package contains the [adapter configuration](../src/afterimage/config.py) and attention operations. The `openpi` package implements the policy and training loop. The two packages ship together. Older imports under `openpi.cora` still resolve to the same functions and classes. The [method notes](method.md) explain the equations.

## Where the intervention lives

[Gemma](../src/openpi/models/gemma.py) owns the `low24_kernel` parameter and the key/value cache. It calls [`apply_cora`](../src/afterimage/integration.py) between the query–key dot product and the shared softmax.

| Module | Responsibility |
| --- | --- |
| [adapter.py](../src/afterimage/adapter.py) | Project action states into the selected RoPE pairs and score cached image keys. |
| [attention.py](../src/afterimage/attention.py) | Correct the image logits while conserving the total probability on image keys. |
| [losses.py](../src/afterimage/losses.py) | Pool the selected heads, compute the region loss and pack its diagnostics for the layer scan. |
| [integration.py](../src/afterimage/integration.py) | Select active layers and action tokens, then isolate the gradients of the region loss. |

## Trace one training example

1. **Choose a matched pair.** Use `pi0_stock` with `pi0_cora`, or `pi05_stock` with `pi05_cora`. [Pi0Config](../src/openpi/models/pi0_config.py) checks the action-query offset. π₀ skips one continuous state token. π₀.₅ starts with the first suffix token.
2. **Prepare the labels.** [prepare_libero.py](../scripts/prepare_libero.py) verifies the snapshot against [the manifest](../scripts/libero.sha256) and writes `validation.json`. The [LIBERO input transform](../src/openpi/policies/libero_policy.py) uses [patch masks](../src/afterimage/masks.py) for the paper recipes. Each camera supplies 256 row-major patch occupancies. The third camera is padding. Spatial augmentation stays disabled for both members of a matched pair.
3. **Apply the update.** `image_logit_delta` computes a correction for action queries reading image keys. `add_image_delta` applies `preserve_image_mass` before the shared softmax. The guarantee holds at each intervention for fixed incoming logits. Later hidden states may change.
4. **Compute the losses.** [Pi0.compute_loss_components](../src/openpi/models/pi0.py) combines flow matching with the region objective. The latter supervises the first five action queries and uses detached backbone inputs. It only updates the current layer’s adapter. Samples without visible targets still train through flow matching.
5. **Save and resume.** [Checkpoint saving](../src/openpi/training/checkpoints.py) writes `assets/cora_protocol.json`. The [verification code](../src/afterimage/provenance.py) checks method settings and, on resume, the label report. Existing checkpoints use the same parameter path and metadata format.

## Run a trained checkpoint

[Serving](../scripts/serve_policy.py) loads weights through [policy_config.py](../src/openpi/policies/policy_config.py). The JAX sampling path uses the learned query update without object masks or the auxiliary loss. The [example client](../examples/libero/infer.py) sends one synthetic observation and prints the action shape. Use it to check the interface. A benchmark needs a separate simulation loop.

## Find a regression test

| Change | Start here |
| --- | --- |
| Recipe selection, command lines or legacy imports | [test_compatibility.py](../tests/test_compatibility.py) |
| RoPE pair layout, initialization or query bounds | [test_adapter.py](../tests/test_adapter.py) |
| Mass conservation, cache behavior, gradient isolation or sampling | [test_cora.py](../tests/test_cora.py) |
| Patch supervision and data provenance | [π₀.₅](../tests/test_cora_guidedvla.py) and [π₀](../tests/test_cora_guidedvla_pi0.py) |
| Snapshot verification or checkpoint restore | [test_prepare_libero.py](../tests/test_prepare_libero.py) and [test_checkpoint.py](../tests/test_checkpoint.py) |

See [training and inference](training.md) for commands and the [README](../README.md#installation) for the CPU test suite.
