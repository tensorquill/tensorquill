# Capture overhead on the supported configurations

`run.py` runs `sdk/examples/overhead_harness.py` once for each configuration and writes one summary: the default
capture against capture off, judged against 3% of step time, with the memory the capture adds and a verdict on it.

| Configuration | Model | What trains |
| --- | --- | --- |
| `dense` | SmolLM2-360M | every weight |
| `lora` | SmolLM2-360M with a rank-16 `peft` adapter | the adapter only |
| `moe` | Granite, routers read | every weight |
| `dense-1b` | SmolLM2-1.7B at 4 x 1024, ten rounds | every weight |
| `rl` | not built: no RL setup is recorded | |

```sh
python experiments/overhead/run.py --out runs/overhead                 # on one CUDA GPU nothing else uses
python experiments/overhead/run.py --out runs/overhead --resume        # finish a run that stopped
python experiments/overhead/run.py --out runs/overhead-1b --configs dense-1b
python experiments/overhead/run.py --out runs/overhead-toy --toy -- --rounds 1 --steps 50 --compile none
```

It needs `torch`, `transformers` and, for `lora`, `peft`; the real models are downloaded on first use.
Options after `--` go to every harness run. The top of `run.py` says what each file in `--out` holds and what each
exit status means; the top of the harness says how a round is timed and when no verdict is given.

`dense-1b` is in the default set because the percentage limit is meant for models from 1B parameters up: a small
model's step is short, so the same added milliseconds read as a larger percentage. It adds the download of the 1.7B
model (several gigabytes) and, with ten rounds of three arms at 4 x 1024, the longest run of the set. Leave it out
with `--configs dense,lora,moe`.

`--opt-in` also times `updates=True` and a probe pass, each against the default capture and with no limit, so the
two costs are reported apart and neither is counted in the default capture's figure. It adds two arms to every round.

## Memory

Each arm reads its memory outside the timed steps: after the warm-up, after each window and at the end. The result
of each arm and round holds, under `memory`:

- `device`: the CUDA allocator's allocated and reserved bytes, their peaks over the timed steps (reset before the
  first window), and its counts of out-of-memory errors and allocator retries.
- `host_pinned`: the pinned host allocator's counters from `torch.cuda.memory.host_memory_stats()`. PyTorch 2.6 does
  not have them; the block then says `torch.cuda.memory.host_memory_stats unavailable on this PyTorch version`.
- `supplementary_process_memory`: `VmRSS` and `VmLck` on Linux. These are figures of the whole process. They are never
  read as pinned bytes and are part of no ceiling.
- `transfer`: whether the arm asked for the pinned transfer, what the session resolved, and what the live session
  was using after `init`, after the timed steps and after `close()`.
- `capture_buffers`: the sizes of the capture's ring, of the staging tensor of one full block and of the pinned
  buffers its pool keeps, worked out from the session's counts, beside the sizes allocated. The device figure is a
  floor on what capture adds, not an estimate: a compiled model's hooks allocate more.

A reading that could not be made is given as missing with its reason, never as zero.

The default capture then gets a memory verdict against capture off, in every round:

- **not met**: an out-of-memory error; one allocator retry more than capture off's; or allocated bytes that rose
  after every window by more than capture off's own growth.
- **cannot tell**: a reading one of those needs is missing (on a CPU, all of them); the transfer fell back from what
  the session resolved; or the two identical capture-off arms differ in the same checks.
- **met**: otherwise.

No limit on the amount of memory is built in. `--max-vram-delta-mib` and `--max-host-pinned-delta-mib`, given after
`--`, set a ceiling on the default capture's peak of allocated device memory, and of pinned host memory, over capture
off's in the worst round. Without them the two deltas are reported in the summary and not judged.

memray can add a reading of the host heap. It gates nothing and is part of no ceiling. Where memray is installed (it
runs on Linux and macOS), give `--memray` after `--` in a run of its own: memray slows the process it measures, so
that run's timings are not judged, and each arm's result holds the reading under `supplementary_host_heap`. Where
memray is missing the run is refused before it starts.

## What only a GPU can show

Everything about memory above was run on a CPU, where no allocator counter exists, and against planted counters. A
GPU run is needed for the counters themselves, for whether the pinned buffers appear in the host allocator's
statistics, for the size of a logged loss on the device under BF16 (the staging figure takes 8 bytes a step), and
for every delta. The first such run is the one to read the two deltas from before any ceiling is chosen:

```sh
python experiments/overhead/run.py --out runs/overhead-1b --configs dense-1b
```

on one CUDA GPU nothing else uses, with a PyTorch that has `torch.cuda.memory.host_memory_stats` for the host
counters (2.6 does not; which release first has it was not checked here). What to expect in
`runs/overhead-1b/dense-1b/result.json`, under `rounds`, in each `default-r<N>`'s `memory`:

- `device.available` true, `device.peak_reset.reset` true, `device.ooms_delta` 0, four entries in
  `device.after_each_window`;
- `host_pinned.available` true where this PyTorch has the call;
- `transfer`: `requested` "default", `resolved` true, the three live values true, `fallback` false;
- `capture_buffers.agree` true.

`summary.txt` then gives the `dense-1b` line with its timing verdict and, under it, `memory met` with the two deltas.

Signs of a failure: exit status 1 with a `Memory: default: not met` line in `dense-1b/table.txt`; exit status 3
with memory `cannot tell` on a GPU that was not shared; `transfer.fallback` true; `capture_buffers.agree` false
(the arithmetic does not match what was allocated); `host_pinned.available` false on a PyTorch that has the call.

## Results

None on a GPU yet, for time or for memory. The toy run (`--toy`) of `dense`, `lora` and `moe` passed on Dec 10, 2026
on an Apple M-series CPU with PyTorch 2.15.0, and that of `dense-1b` on Dec 25, 2026 on the same machine; a toy run
is a dry run and gives no figure for the overhead or for memory.
