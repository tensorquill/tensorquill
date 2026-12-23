# Framework checks for TensorQuill 0.1.0

Run [framework_check.py](framework_check.py) from the `sdk` directory in an environment with TensorQuill and the selected framework installed. Models, tokens and training data are generated locally. Use a fresh output directory per command. Each run writes per-rank `records.jsonl`, `evidence.json` and `result.json`, plus separate checkpoint directories for the control and capture runs. A failed assertion exits nonzero. Require a passing result for every rank.

Each arm trains for four optimizer steps, rebuilds the model and trainer or engine, restores a checkpoint, and runs two more steps. Each update accumulates two microbatches. The script checks step IDs 0 through 5, rank identity, finite logged losses and exact final parameter equality between capture off and on. For automatic integrations, it requires exactly one checkpoint load on step 4. The DeepSpeed recipe checks the engine's restored counter directly. All arms run in the same launch. These checks measure correctness on tiny models. They do not measure throughput or test recovery from a process crash.

## Local evidence from Dec 14, 2026

These CPU checks used PyTorch 2.15.0 on macOS. Two-rank tests used Gloo. The framework versions in the table are the versions actually executed.

| Path | Passed locally | Additional checks |
| --- | --- | --- |
| TRL 1.19.0, PEFT 0.22.0, Transformers 5.23.0, Datasets 5.2.0 | Single rank, FP32 and BF16 | Real `SFTTrainer`, LoRA on query and value projections, frozen base weights, only adapter gradients recorded, six assistant targets per update including both terminators |
| Transformers 5.23.0 Trainer | Two ranks, FP32, eager and compiled with `aot_eager` | Zero repeated forward compilations. The control and capture each had three graph breaks per training phase, including one in the DDP reducer. The check compares the break reasons and counts separately for each phase. |
| Accelerate 1.16.0 | One rank in FP32 and BF16, two ranks in FP32 | Mean accumulated loss, pre-clip gradient norm and checkpoint load |
| Lightning 2.6.6 | Late restoration on a single CPU in FP32 and BF16, two-rank DDP in FP32 | The single-device strategy selects the same checkpoint callback order as FSDP. Actual FSDP requires GPUs. |
| DeepSpeed 0.20.1+892ed83e4 | Two ranks, ZeRO-2, FP32 | Accumulation boundaries, update outcomes, global gradient norm, learning rates and manual step numbering across resume |

**Coverage matters.** Trainer and TRL reported `degraded` for `resume_data`. The first attempt ends before the resumed step, so the reader lacks an overlapping batch for the comparison. The checks allow this gap and fail on unexpected incidents or other missing checks. A passing result does not certify sample order across a restart.

## GPU runs still needed

Use Python 3.11 or later and CUDA PyTorch. Install the SDK's `huggingface`, `lightning` and `dev` extras as needed. The TRL case also uses `trl`, `datasets` and `peft`. Run the manual ZeRO-2 case in a DeepSpeed environment. GPU results must be recorded separately from the CPU table.

```bash
# Two GPUs. Lightning uses full-state checkpoints and wraps the two linear layers.
torchrun --standalone --nproc-per-node=2 examples/framework_check.py --case lightning --fsdp --device cuda --precision bf16 --out runs/lightning-fsdp
torchrun --standalone --nproc-per-node=2 examples/framework_check.py --case trainer --compile --device cuda --precision bf16 --out runs/trainer-ddp
torchrun --standalone --nproc-per-node=2 examples/framework_check.py --case accelerate --device cuda --precision bf16 --out runs/accelerate-ddp
torchrun --standalone --nproc-per-node=2 examples/framework_check.py --case deepspeed --device cuda --precision fp16 --out runs/zero2

# One GPU. The FP16 Accelerate run compares the scaler's skips with the optimizer.
CUDA_VISIBLE_DEVICES=0 python examples/framework_check.py --case accelerate --device cuda --precision fp16 --out runs/accelerate-fp16
CUDA_VISIBLE_DEVICES=0 python examples/framework_check.py --case trl --device cuda --precision bf16 --out runs/trl-lora

# Require eight CUDA passes. Skips are missing evidence.
CUDA_VISIBLE_DEVICES=0 python -m pytest -q -rs -k cuda tests/test_update_spike_flat_history.py tests/test_stalled_weights_zero_lr.py tests/test_loss_scale_low_start.py
```

The ZeRO-2 FP16 case deliberately overflows at step 2 and checks that the engine and the recorded skip agree. The Trainer run uses Inductor on CUDA. Keep the existing GPU checks for full-model behavior, seeded incidents, compilation and overhead.

## Manual steps on two ZeRO ranks

[zero_manual_check.py](zero_manual_check.py) exercises a single data-parallel group in eager mode.
Use an isolated Python 3.12.3 environment with DeepSpeed built from
`892ed83e417df01d9d4f21f559a0b88183cf5e4c` (0.20.1+892ed83e4). Verify the installed source
against that commit before using the result. The script checks build metadata, actual stage,
optimizer wrapper, partitioning, device, precision and backend. Run from `sdk/` with a new
output directory. CPU uses torch 2.15.0 or 2.15.0+cpu with FP32 and Gloo.
The separate CUDA check needs two A100 GPUs on
one host, torch 2.15.0+cu130, NCCL and Nsight Systems.

**CPU results, Dec 23, 2026.** Both ZeRO-1 and ZeRO-2 passed the clean, overflow and
unread cases on macOS arm64 with torch 2.15.0. Each rank recorded six attempts.
Deliberately reporting every microbatch produced 12 records for six attempts and failed the
comparison for both stages. The largest relative error in a recorded job norm was below 6e-8.

```bash
set -euo pipefail
device=cpu  # Set cuda for the separate two-GPU check.
export DS_ACCELERATOR="$device" OMP_NUM_THREADS=1 TORCH_LOGS=graph_breaks,recompiles
export PYTHONPATH="$PWD/src"
if [[ "$device" == cpu && "$(uname)" == Darwin ]]; then
  export GLOO_SOCKET_IFNAME=lo0
fi
out=$(mktemp -d)
python -m pip check
python -m pip freeze --all > "$out/packages.txt"
git rev-parse HEAD > "$out/revision"
for stage in 1 2; do
  for scenario in clean overflow unread; do
    dir="$out/stage-$stage-$scenario"
    mkdir "$dir"
    for arm in off on; do
      for phase in save resume; do
        profile=(env)
        if [[ "$device" == cuda ]]; then
          profile=(timeout 300 nsys profile --trace=cuda,nvtx,osrt --sample=none --wait=all -o "$dir/$arm-$phase")
        fi
        "${profile[@]}" torchrun --nnodes=1 --nproc-per-node=2 --rdzv-backend=c10d \
          --rdzv-endpoint=127.0.0.1:0 --local-addr=127.0.0.1 examples/zero_manual_check.py \
          --stage "$stage" --device "$device" --case "$scenario" --capture "$arm" \
          --phase "$phase" --out "$dir" > "$dir/$arm-$phase.log" 2>&1
      done
    done
    python examples/zero_manual_check.py --compare "$dir"
  done
done
```

Each rank trains a four-weight linear model with AdamW and linear warmup. Two backward
calls make one attempted update. Read the boundary and rates **before** `engine.step()`.
After a successful return at a boundary, check application separately. The first process pair
saves after four attempts and a new pair restores the same tag and completes two more.
Both ranks must report the same launch ID somewhere in each attempt, with a new ID after
restart. An unreadable boundary stops capture. Training continues and the session counts
later known boundaries. Only records already handed to the writer can survive that stop.
The control and capture traces must agree exactly on losses, counters, rates, total
gradient norms, model parameters, optimizer partitions and state. Each `result.json` includes
per-rank counts, reference norms, checks left open and measurement limits.

* **Clean** applies six updates. Each rank consumes 24 rows across 12 microbatches.
* **Overflow** injects an infinite incoming gradient on rank 1 at attempt 2, starting at 0.
  Both ranks skip once and recover at attempt 3. The scheduler advances only on applications.
  The engine's positive infinity sentinel stays out of the recorded norms. The changed rate
  history leaves `resume_lr` unchecked at 4. CUDA should halve the loss scale from 256 to 128.
* **Unread** withholds the outcome of attempt 2 from capture only. The engine applies six.
  The records show five known applications, zero known skips and one unknown with a
  `step_skipped_not_read` reason. The `skip_flag` check reports degraded coverage.

For successful attempt `t`, the pre-clip job norm is `(2.5 + t) * sqrt(30)`. Each rank records
it with `whole=True`. Never sum those copies. The local pre-reduction norm and reduced shard
norm in the report are analytic references. ZeRO-1 reduces at the boundary and ZeRO-2
partitions gradients during accumulation. Both step copied, flattened master partitions.
Per-parameter gradients, ownership checks and update sizes are disabled in this recording.
The engine flag alone cannot locate a fault. Resume numbering is manual and makes no
sample-order claim. These checks exclude ZeRO-3, offload, compilation, other precision or
optimizer paths, mid-group restart, topology changes and automatic step detection.

The check recomputes each objective from the known inputs and pre-step model weights.
In FP16 the linear output rounds before the mean. Against an uninterrupted unsharded
FP32 reference, relative and absolute tolerances are
1e-6 and 1e-6 for norms and captured losses, 1e-6 and 1e-12 for rates, and 1e-5 and 1e-6
for FP32 weights and moments. FP16 projections allow one adjacent value. For CUDA compare
the per-rank `train-` ranges and compiler logs for added host waits, blocking transfers,
synchronizations, collectives, graph breaks and recompilations. Require none attributable to
capture. Keep native engine waits and writer-thread waits separate. The script checks the
live pinned transfer setting. CUDA verification remains pending.

### Copied master weights on CPU

ZeRO steps a flattened copy of the weights, which is not a parameter of the model.
`tests/_zero_master_diagnostic.py` compares an engine's records with those of a plain loop that
steps the same copies. Pytest does not collect it. Run it from `sdk/` in the CPU environment and
shell set up above, with DeepSpeed at the same commit, torch 2.15.0 or 2.15.0+cpu, Gloo and pytest
installed. Its arguments are the stage and a new directory.

```bash
for stage in 1 2; do
  torchrun --nproc-per-node=2 tests/_zero_master_diagnostic.py "$stage" "$out/master-$stage"
done
```

Each launch trains one engine with weight checks and one with update sizes. The owner of each weight
must stay unknown, no update size may be recorded, and the evidence must give the reason. The
diagnostic runs on CPU only.

## Implementation references

The examples use installed packages. The following source paths are relative to the sibling checkouts used during implementation.

| Checkout | What to inspect |
| --- | --- |
| `peft` at `44614352` | `src/peft/mapping_func.py` and `src/peft/tuners/tuners_utils.py` for model wrapping and trainable adapter selection |
| `trl` at `88640499` | `trl/trainer/sft_trainer.py` for generation spans, assistant masks and labels |
| `transformers` at `3a134bc37f` | `src/transformers/trainer.py` for checkpoint selection and global step restoration |
| `accelerate` at `0aca80e5` | `src/accelerate/accelerator.py` and `optimizer.py` for synchronized updates, clipping, scaler skips and save/load |
| `pytorch-lightning` at `84df182f5` | `src/lightning/pytorch/trainer/trainer.py` and `strategies/fsdp.py` for late checkpoint restoration |
| `deepspeed` at `892ed83e4` | `deepspeed/runtime/engine.py` for accumulation, counters and the result of an update. The local run used this checkout directly. |
| `pytorch` at `7c84e46a525` | `torch/amp/grad_scaler.py` for float32 scale initialization and overflow handling |
