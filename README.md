<h1 align="center">
  <img src=".github/tensorquill.svg" width="72" alt=""><br>
  TensorQuill
</h1>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#use-tensorquill-in-your-training-job">Integrations</a> ·
  <a href="#open-the-dashboard">Dashboard</a>
</p>

**TensorQuill is a debugger for PyTorch training runs.** It records layer activation statistics and gradient norms alongside the metrics you log, even under `torch.compile`. When loss jumps, you can go back to that optimizer step and see which layers behaved unusually, how large the gradients were before clipping, and whether other ranks saw the same change.

![Gradient norm over 20 steps. At step 15 the norm reaches 170 before clipping and stays near 1 after clipping.](.github/gradient-spike.svg)

At **step 15** in the [CPU demo](#quickstart), one large input sends the gradient norm from **1.72 to 170**. After clipping, it still looks like 1. TensorQuill flags both the gradient spike and the jump in the linear layer’s output on that step.

Each finding shows the measurements behind it and suggests what to check next. You can inspect a recording locally, watch a live job in the dashboard, or give a coding agent read-only access. The [Python SDK](sdk/README.md) sends [no usage telemetry](sdk/README.md#no-telemetry).

## What can you investigate?

| Question | Evidence to inspect |
| --- | --- |
| Why did loss jump? | Compare [layer activations, gradient norms and loss](sdk/README.md#what-is-captured) on the same step. Check whether the spike persisted. |
| Are weights changing? | With full capture, look for [stalled weights](sdk/README.md#incident-kinds) even when gradients are present. |
| Are some experts getting almost no tokens? | [Track MoE routers](sdk/README.md#moe-routers) to see token counts by layer and expert. |
| Did a restart change the run? | [Record data progress and checkpoints](sdk/README.md#data-progress-and-checkpoints) to check for replayed batches or a learning rate change after resume. |
| Is one rank holding up the job? | Use the [live server](sdk/README.md#hangs-and-liveness) to compare progress and heartbeats across ranks. A silent rank alone cannot tell you why it stopped reporting. |

See the [detector table](sdk/README.md#incident-kinds) for the measurements and history each check needs.

## Install

TensorQuill 0.1.0 is [in development](CHANGELOG.md). Capture requires **Python 3.11+** and **PyTorch 2.6+**. From the repository root, install the SDK in your training environment.

```bash
python -m pip install -e './sdk[torch]'
```

You can record and analyze a run locally without a GPU or server. See [installation options](sdk/README.md#install) for framework extras and tested versions, and the [compatibility policy](sdk/README.md#what-is-public-and-how-a-name-is-retired) for public APIs and saved runs.

<details>
<summary>Build a wheel from source</summary>

The default wheel build compiles the server and requires Rust and Cargo. To build a wheel without the server, run this command from the repository root.

```bash
TENSORQUILL_BUILD_SKIP_SERVER=1 python -m pip wheel --no-deps ./sdk
```

</details>

## Quickstart

**1. Reproduce the spike on CPU.** Save this as `demo.py` in an empty directory. Use the default TensorQuill settings and run outside any distributed launcher. The input is 1 on every step except step 15, when it jumps to 10.

```python
import torch
import tensorquill as tq

model = torch.nn.Linear(1, 1, bias=False)
torch.nn.init.ones_(model.weight)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

with tq.init(model, run_id="spike") as session:
    for step in range(20):
        x = torch.tensor([[10.0 if step == 15 else 1.0]])
        optimizer.zero_grad()
        loss = model(x).square().mean()
        loss.backward()
        session.record_training_loss(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
```

**2. Inspect the recording.** Run both commands from the directory containing `demo.py`.

```bash
python demo.py
python -m tensorquill tensorquill-out/spike.rank0.jsonl --guidance
```

Look for these two findings in the output.

```text
Gradient spike at step 15: norm 170, 91× the median of recent steps (score 1417.6)
Activation spike at step 15 in Linear: abs_max 9× its recent median (score 127.6); 1 step affected
```

The clipping call gives TensorQuill the norm **before** clipping. The activation spike tells you the change was already visible on the forward pass. In a real job, start by comparing that batch with its neighbors.

**3. Test the explanation.** Copy `demo.py` to `baseline.py`. Change the run ID to `"baseline"` and replace the input line with `x = torch.tensor([[1.0]])`. Keep the optimizer and clipping limit the same.

```bash
python baseline.py
python -m tensorquill compare baseline spike --source tensorquill-out
```

Both findings appear only in `spike`. The comparison also explains why it needs more than 20 steps to identify a sustained difference between the runs.

> [!TIP]
> Check coverage before drawing conclusions. In `tensorquill-out/spike.rank0.evidence.json`, look under `kind_checks`. The gradient spike check ran. The expert imbalance check reads `not_configured` because this model has no experts.

## Use TensorQuill in your training job

In a [plain PyTorch loop](sdk/RUN_ON_YOUR_JOB.md#plain-pytorch), open the session after moving the model to its device and before the first compiled call. Pass the loss you used for backpropagation to `session.record_training_loss(loss)`. By default, `optimizer.step()` marks the end of each step. Exiting the context manager flushes the records.

| Framework | How to connect |
| --- | --- |
| [Hugging Face Trainer](sdk/README.md#hugging-face-trainer) | Add `TensorQuillCallback()` to the trainer’s callbacks. |
| [PyTorch Lightning](sdk/README.md#pytorch-lightning) | Add the Lightning callback to `Trainer`. It opens the session when fitting begins. |
| [Accelerate](sdk/README.md#accelerate) | Bind `watch_accelerator` to your session and accelerator. |
| [OLMo-core](sdk/README.md#olmo-core) | Register the callback on the trainer before training. |
| [TorchTitan 0.4.0](sdk/README.md#torchtitan-040) | Use `build_trainer`. Support is limited to this version. Verification covers CPU only. |

For a longer run, [choose a capture mode](sdk/RUN_ON_YOUR_JOB.md#2-choose-a-capture-mode), [configure multiple ranks](sdk/README.md#several-ranks) and [save the session state](sdk/README.md#quick-start) to preserve step numbering across restarts. Review [measured overhead](sdk/README.md#overhead) and [hardware coverage](sdk/VERIFICATION.md) for your setup.

## Open the dashboard

[Build the Rust server](sdk/RUN_ON_YOUR_JOB.md#1-install) from the same checkout. In the directory containing `tensorquill-out`, start the read-only dashboard.

```bash
python -m tensorquill serve --records tensorquill-out --store ./store --ui
```

Open the printed local address and choose **spike** in **Runs**. Open **Incidents**, select the gradient spike and [pin step 15](server/README.md#investigate-an-update). Compare it with step 16, when the norm fell back to 1.68.

For a remote job, [connect through SSH](sdk/RUN_ON_YOUR_JOB.md#open-the-dashboard). To investigate offline, [save a Markdown or JSON report](sdk/README.md#a-single-run-report). To work with a coding agent, [set up the read-only MCP server](sdk/README.md#for-a-coding-agent-a-read-only-mcp-server) and give it the [investigation instructions](sdk/AGENT_INSTRUCTIONS.md).

## License

[MIT](LICENSE-MIT)
