# Monitor an Unsloth SFT run

Use `monitor` with an existing single-device TRL `SFTTrainer`. The monitor observes the training call you make. It never imports Unsloth, applies patches, selects a checkpoint or changes the save policy. Optimized GPU qualification is pending.

Import Unsloth **first** in a fresh process. Build your model and trainer as usual, then wrap the call.

```python
from tensorquill.integrations.unsloth import monitor

with monitor(trainer, run_id="sft-example") as status:
    trainer.train()
print(status)
```

Check `attached` and `reason` if capture did not start. A second attachment leaves the existing TensorQuill callback in charge. On return or interruption the context closes its session and removes its registration. Re-enter it for the next fit. Give independent runs distinct run IDs. The monitor accepts the [Trainer callback](README.md) options. Use `enabled=False` for a control.

## Read the evidence

The status and the run manifest's `config.tensorquill_unsloth` describe the observed stack at attachment. Keep that config key free for the monitor. Versions come from already loaded modules. `import_order=conflict` means an Unsloth warning survived. Restart and import Unsloth before Transformers, TRL and PEFT. If the warning is unavailable, order stays unknown. `patch_state=trainer_methods` identifies Trainer patch bindings. A bound fast projection can still execute its ordinary modules.

- `batching` describes the collator. Check the steps' `batch_units` for physical rows and examples and `data` for valid tokens and supervised targets. Flattened rows can hold multiple documents. Packed and padding-free checks compare reset positions and masked targets to independent document lengths. Missing host lengths leave gaps. A graph bucket can append padding as an extra segment. If it could also be a real document, example counts, boundaries and padding totals stay unknown. Physical input size and observed supervised targets remain available. Position resets alone cannot prove boundaries or attention isolation.
- `training_loss` sums the contributions to backward in that accumulation window. It can be nonfinite even when the separate `trainer/loss` log is finite. This sum does not establish a token-weighted mean. The final group can be short. Evaluation batches are excluded.
- Trainer counts optimizer attempts. A scaler skip can advance the step without updating the model. A skipped or unobserved update has no measured movement. A measured RMS of zero means the parameter was compared and did not move. Compare global norms before clipping separately from parameter gradients at the optimizer.
- The monitor requests descriptive diagnostics by default. It uses Trainer's positive attempt budget when available. Supply `diagnostics={"canary": [0, 20]}` for an explicit half-open interval or `diagnostics=None` to opt out. Partial recordings and resumed tails can lack a baseline. These summaries do not change detector judgments.

Pass detail and expert parameter measurements are separate opt-ins. For experts, verify the optimizer's actual parameter, local IDs, adapter and layout before declaring `expert_parameters`. Flat A uses consecutive rows per expert. Rank-major B interleaves expert columns. Use `lora_b_grouped` only for verified legacy consecutive columns. Automatic discovery may decline an ambiguous B layout. Keep shared factors whole. Requested routes alone never prove dispatch.

## Resume a completed synchronous save

Reuse the same record directory and run ID. Select a completed **training** checkpoint.

```python
with monitor(trainer, run_id="sft-example") as status:
    trainer.train(resume_from_checkpoint="output/checkpoint-10")
```

The preflight distinguishes the configured mode from the initially unknown observed mode. A verified synchronous save updates the context status and records `unsloth/save_synchronous` on the completed step. The monitor pairs the state writer with its matching save notification. A compatible `tensorquill-progress.json` allows continuity. Check `resume_position.source` for `tensorquill` or Trainer-only `trainer` recovery. A rollback starts another attempt and can repeat step numbers.

With asynchronous checkpointing configured or installed, the monitor declines attachment. An extra save reader can force a synchronous fallback. The trainer keeps its own reader checks and background write ordering. The monitor does not wait for, verify or claim recovery from asynchronous saves.

## Try the offline control

Run from `sdk/` with the framework dependencies. Use fresh directories for the first command.

```sh
export PYTHONPATH=src TENSORQUILL_DIR=records HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python examples/unsloth_sft_lora.py --cpu --output-dir first
python examples/unsloth_sft_lora.py --cpu --output-dir resumed --resume-from-checkpoint first/checkpoint-10
python -m tensorquill records/unsloth-sft-lora.rank0.jsonl
```

This runs ordinary TRL and PEFT on a local tiny Llama. It exercises 20 attempts and a rollback. It provides no evidence of CUDA kernel dispatch.

## Manual qualification on one BF16 CUDA device

Use an isolated installation matching `PINS` in [the driver](tests/_unsloth_run.py), including Transformers 5.27.1. Keep model, optimizer, seed and software fixed. The driver builds its own tiny checkpoint. Use a fresh output directory per invocation.

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B tests/_unsloth_run.py --out smoke
python -B tests/_unsloth_run.py --out broken --break
python -B tests/_unsloth_run.py --out restored
python -B tests/_unsloth_run.py --out long --updates 120
python -B tests/_unsloth_run.py --out timing --updates 120 --timing
```

Repeat separately with `--batching packed`, `--batching padding_free` and `--checkpointing`. The deliberate break must fail the active operation check. Inspect `report.json` and local traces from each fresh process, including the resumed phase. Compare two capture-off runs with the existing callback and the monitor. Require matching operation graphs, groups, RNG, unchanged frozen weights, adapter movement, gradients, loss and save history. Require exact tensor agreement for repeatable controls. Otherwise the BF16 tolerance is 0.016 relative and 0.00001 absolute, including between controls. Check graph breaks, recompiles and device waits for increases and inspect the kernels. Reject extra allocated peak memory above 64 MiB for this tiny recipe. The separate timing trial reports end-to-end time including saves, valid tokens per second and save intervals. Report variation between controls before interpreting a difference.

For the fixed-length packed and padding-free trials, the driver disables length buckets in child processes and uses an alignment of one token. Packed trials also use one preprocessing worker to keep the 7-token examples in the same packing shard. The report records these child settings in `batching_env`. These trials do not qualify automatic bucket padding.

Run `--checkpointing` separately on the unpacked recipe. The driver sets `UNSLOTH_GC_KEEP_LAYERS=0` in those children and records it in `checkpointing_env`. This forces recomputation even when the tiny model fits in memory. Each instrumented training microbatch must show both routed checkpoint nodes and completed fused block calls during the original forward and the backward recomputation. A saved training checkpoint alone cannot establish activation checkpointing.

For compiled blocks, the driver starts each instrumented process with a fresh Inductor cache. It matches each live autograd block to the seven fused projection sites in the pinned source and checks the fused loss call for each microbatch. Missing compiler evidence leaves dispatch unverified. The report separates training-thread CUDA waits (`waits`) from other threads (`background_waits`) by native thread ID. Timing runs leave both unset.

Each result applies only to the exact configuration that ran. Optimized Inkling-2-Mini, the `UnslothTrainer` subclass, activation checkpointing and asynchronous recovery need separate evidence. Distributed Unsloth, comprehensive QLoRA and RL are outside this recipe.
