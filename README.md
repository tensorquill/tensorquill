<h1 align="center">
  <img src=".github/tensorquill.svg" width="72" alt=""><br>
  TensorQuill
</h1>

<p align="center"><strong>Version 0.1.0 · Alpha</strong> · <a href="#report-an-issue">Report an issue</a></p>

<p align="center">
  <a href="#who-is-it-for">Use cases</a> ·
  <a href="#how-it-works">Architecture</a> ·
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#framework-compatibility">Frameworks</a> ·
  <a href="#open-the-dashboard">Dashboard</a> ·
  <a href="#debug-with-ai-coding-agents">MCP</a>
</p>

**TensorQuill is an open-source debugger for PyTorch training runs.** Its Python SDK connects the metrics you log to activations, gradients and optimizer steps, even under `torch.compile`. You can investigate a recording locally, use the optional [Rust backend](#how-it-works) to follow a distributed run in the dashboard, or [ask a coding agent](#debug-with-ai-coding-agents) to inspect the evidence through read-only MCP tools.

![Gradient norm over 20 steps. At step 15 the norm reaches 170 before clipping and stays near 1 after clipping.](.github/gradient-spike.svg)

At **step 15** in the [CPU demo](#quickstart), the gradient norm jumps from **1.72 to 170**. If you logged it only after clipping, you’d see a flat line at 1. TensorQuill records the norm from the clipping call and flags a spike in the linear layer’s output on the same step.

## Who is it for?

| If you work on… | What you can investigate |
| --- | --- |
| Model research | Does a layer’s output drift even when the input stays the same? Use a [fixed-input probe](sdk/README.md#probe-pass) to compare activations and attention over time. |
| Optimizer development | Gradients are present, but are weights moving? Check for stalled weights and [inspect an optimizer update](sdk/README.md#inspect-an-optimizer-update). |
| Fine-tuning with LoRA | [Check which parameters are trainable](sdk/README.md#check-parameter-expectations) before launch. [Sample frozen weights](sdk/README.md#frozen-parameters) during training to catch unexpected changes. |
| Data pipelines | Did padding contribute to the loss? Did each update use the planned microbatches? Check [packed targets](sdk/README.md#packed-targets) and [batch composition](sdk/README.md#declared-batch-plan). |
| Mixture-of-experts training | Find experts that receive almost no tokens. Inspect [router decisions](sdk/README.md#moe-routers) by layer and step to see when the imbalance began. |
| Checkpoint recovery | [Track the loader and checkpoint history](sdk/README.md#data-progress-and-checkpoints) to spot repeated data, a changed learning rate or an incomplete restore. |
| Distributed training and operations | Which rank stopped reporting? Compare [progress and heartbeats](sdk/README.md#hangs-and-liveness) with [evaluation, checkpoint and loader timings](sdk/README.md#phase-and-loader-timing). |

## How it works

**Python SDK and CLI.** Each training process (rank) writes a local JSONL file. Full capture records activation statistics and gradient norms and checks weights periodically. Specifying MoE routers selects [router-only capture](sdk/RUN_ON_YOUR_JOB.md#2-choose-a-capture-mode) by default. The CLI can analyze those files, [compare runs](sdk/README.md#projects-run-names-and-comparing-runs) and generate reports without a server. The [SDK](sdk/README.md) sends [no usage telemetry](sdk/README.md#no-telemetry).

**Rust backend.** For live monitoring, [`tensorquill-server`](server/README.md) follows a shared records folder or receives a stream from each rank over [Apache Arrow Flight](sdk/README.md#streaming-to-an-ingest-server). It tracks [rank progress](server/README.md#rank-states) and stores measurements in local [Parquet files](server/README.md#the-store) by run, rank and training attempt. That keeps repeated step numbers distinguishable after a restart. A rebuildable [SQLite catalog](server/README.md#the-catalog) indexes the store.

**Detection and investigation.** `python -m tensorquill serve` starts the Rust backend alongside the same Python detectors the CLI uses. TensorQuill recognizes [44 kinds of incidents](sdk/README.md#incident-kinds), from non-finite gradients to duplicate batches across ranks. Findings include supporting measurements, coverage gaps and a suggested next check.

The [dashboard](#open-the-dashboard) uses the backend’s [read-only HTTP API](server/README.md#the-read-api) on loopback. The [MCP server](#debug-with-ai-coding-agents) can read saved incidents directly or use the Rust reader to query exact measurements from a recording or live run.

## Install

Capture requires **Python 3.11+** and **PyTorch 2.6+**. From the repository root, install the SDK in your training environment.

```bash
python -m pip install -e './sdk[torch]'
```

The quickstart needs no GPU, dataset or running server. See [installation options](sdk/README.md#install) for framework extras and tested versions, and the [compatibility policy](sdk/README.md#what-is-public-and-how-a-name-is-retired) for public APIs and saved runs.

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

Only `spike` has the two findings. Both runs had enough history to check for them. The separate test for a sustained difference between runs needs 33 shared steps, so it leaves that question open.

> [!TIP]
> Check coverage before drawing conclusions. In `tensorquill-out/spike.rank0.evidence.json`, look under `kind_checks`. The gradient spike check ran. The expert imbalance check reads `not_configured` because this model has no experts.

**4. Save an investigation report.** Generate a [Markdown report and its JSON snapshot](sdk/README.md#a-single-run-report) from the recording.

```bash
python -m tensorquill report tensorquill-out/spike.rank0.jsonl
```

Open `spike.report.md`. The report marks the run `unhealthy` because of the activation spike. It lists the gradient spike as an observation. Both happened on the same step, but the measurements alone can’t tell you why.

## Use TensorQuill in your training job

**Writing your own PyTorch loop?** Use the SDK directly, as in the [quickstart](#quickstart). You don’t need a trainer or a framework adapter.

**Before the first update**, run [`tq.scan(model, optimizer)`](sdk/README.md#check-parameter-expectations) to catch setup mistakes such as a trainable parameter missing from the optimizer. The scan installs no hooks.

**In a [plain PyTorch loop](sdk/RUN_ON_YOUR_JOB.md#plain-pytorch)**, start `tq.init(model)` after moving the model to its device and before wrapping it with `torch.compile`. Pass the loss used for backpropagation to `session.record_training_loss(loss)`. By default, `optimizer.step()` ends each step and leaving the session flushes the records.

**Already using W&B or MLflow?** TensorQuill can [mirror logged scalars](sdk/README.md#logged-scalars) from a tracker imported before initialization. Recording the loss passed to `backward()` separately distinguishes it from a smoothed or averaged metric.

### Framework compatibility

Dedicated integrations ship with the SDK. Recipes show how to connect a specific training setup. Check [what each integration records](sdk/README.md#what-the-training-integrations-record) and [which configurations have been tested](sdk/VERIFICATION.md).

| Framework | Integration | How to use it and what’s verified |
| --- | --- | --- |
| [PyTorch](sdk/RUN_ON_YOUR_JOB.md#plain-pytorch) | Native SDK | Wrap your loop in `with tq.init(model) as session:`. Works with eager and compiled models. |
| [Hugging Face Trainer](sdk/README.md#hugging-face-trainer) | Dedicated | Add `TensorQuillCallback()` to the trainer’s callbacks. GPU checks include DDP. |
| [PyTorch Lightning](sdk/README.md#pytorch-lightning) | Dedicated | Add the Lightning callback to `Trainer`. GPU checks include DDP and FSDP1. |
| [Accelerate](sdk/README.md#accelerate) | Dedicated | Bind `watch_accelerator` to your session and accelerator. Standalone checks cover CPU only. |
| [OLMo-core](sdk/README.md#olmo-core) | Dedicated | Register the callback before training. GPU checks used an earlier revision. |
| [TorchTitan 0.4.0](sdk/README.md#torchtitan-040) | Dedicated | Use `build_trainer`. Only version 0.4.0 is supported. Tested on CPU only. |
| [TRL with PEFT](sdk/README.md#trl-sfttrainer-with-lora) | Recipe | Use the Trainer callback with `SFTTrainer` and LoRA. CPU checks cover assistant-only targets and checkpoint loading. |
| [Axolotl](sdk/examples/axolotl_sft_lora.yaml) | Recipe | Enable the [example plugin](sdk/examples/axolotl_sft_lora.py) in YAML for LoRA fine-tuning. |
| [LLaMA-Factory](sdk/examples/llamafactory_sft.py) | Recipe | Use the single-process launcher for supervised fine-tuning with the standard Hugging Face Trainer. |
| [DeepSpeed](sdk/RUN_ON_YOUR_JOB.md#deepspeed) | Manual | Record optimizer steps explicitly for ZeRO-1 and ZeRO-2. CPU checks cover accumulation and resume on ZeRO-2. |
| [Megatron-LM](sdk/RUN_ON_YOUR_JOB.md#megatron-lm) | Manual | Call `session.record_step(...)` after the optimizer step. The router was tested on GPU. The full training loop remains unverified. |
| [Unsloth](sdk/tests/_unsloth_run.py) | Experimental | GPU verification is pending for optimized LoRA fine-tuning through TRL. |

For a longer job, [configure multiple ranks](sdk/README.md#several-ranks) and [save the session state](sdk/README.md#quick-start) to preserve step numbering across restarts. Check [measured overhead](sdk/README.md#overhead) and [verification limits](sdk/README.md#what-is-not-built-or-not-verified) for your setup.

## Open the dashboard

[Build the Rust server](sdk/RUN_ON_YOUR_JOB.md#1-install) from the same checkout. In the directory containing `tensorquill-out`, start the read-only dashboard.

```bash
python -m tensorquill serve --records tensorquill-out --store ./store --ui
```

Open the printed local address and choose **spike** in **Runs**. Open **Incidents**, select the gradient spike and [pin step 15](server/README.md#investigate-an-update). Compare it with step 16, when the norm fell back to 1.68.

On your own run, follow the same step across views. Inspect a parameter or router in **Model & Internals**, match batches to saves in **Data & Checkpoints**, and compare [GPU memory and data wait](sdk/README.md#gpu-memory-nvml-and-data-wait) across ranks in **Distributed & Performance** when recorded.

For a remote job, [connect through SSH](sdk/RUN_ON_YOUR_JOB.md#open-the-dashboard). For unattended runs, [watch for new incidents](sdk/README.md#compact-evidence-and-the-trigger) and optionally trigger a command or webhook.

## Debug with AI coding agents

TensorQuill’s [Model Context Protocol (MCP) server](sdk/README.md#for-a-coding-agent-a-read-only-mcp-server) lets a coding agent inspect individual steps, compare runs and explain gaps in the evidence. Its tools can read recordings but cannot change your training job or checkpoints.

### Connect to a saved run

The agent can investigate the [quickstart](#quickstart) recording offline without a Rust build. From the repository root, install the MCP extra in the same environment.

```bash
python -m pip install -e './sdk[torch,mcp]'
```

Your MCP client starts TensorQuill over standard input and output (stdio) and manages the connection. For clients that use `mcpServers`, replace the two paths below with the absolute paths to that environment’s Python interpreter and the demo recording.

```json
{
  "mcpServers": {
    "tensorquill": {
      "command": "/path/to/venv/bin/python",
      "args": ["-m", "tensorquill.mcp_server", "/path/to/tensorquill-out/spike.rank0.jsonl"]
    }
  }
}
```

The agent can also list and compare other runs in the recording’s directory. Give it the [investigation instructions](sdk/AGENT_INSTRUCTIONS.md), then try these questions.

- “What changed between steps 14 and 15? Show me the layer and the gradient norm before clipping.”
- “Which findings appear in `spike` but not in `baseline`? Did both runs check for them?”
- “What evidence is missing? Can you tell which input caused the spike from the recording alone?”

In the demo, the agent can see that the largest absolute output of `Linear` rose from **0.86 to 8.50**. The recording contains no batch identifiers, so the agent can pinpoint the step but can’t identify the sample from those measurements alone.

### Inspect measurements and live progress

To use the measurement tools from a source install, [build the Rust server](sdk/RUN_ON_YOUR_JOB.md#1-install) and set `TENSORQUILL_SERVER_BIN` to its absolute path in the MCP server’s environment. Reconnect after changing this setting. Each session handles tool calls in order and releases its idle worker on disconnect.

- **Saved run.** Ask “Show the gradient norm before clipping at steps 14 through 16.” The [measurement tools](sdk/README.md#for-a-coding-agent-a-read-only-mcp-server) can retrieve the individual readings. In the demo they are **1.72, 170 and 1.68**.
- **Distributed run.** Point the agent at the [run folder in the store](sdk/RUN_ON_YOUR_JOB.md#reading-a-run-from-a-servers-store) and ask “Which ranks saw the spike, and which ranks are missing data?”
- **Live job.** With the [dashboard](#open-the-dashboard) running locally, append `"--live-port", "50052", "--live-run", "spike"` to the demo’s `args` array. Use your actual HTTP port and run ID. Ask which ranks are making progress and how current the readings are. Only the measurement and output tools switch to the [live source](sdk/src/tensorquill/guide/setup.md#starting-the-server). Incident and comparison tools still read local files.

For a remote job, [start the agent’s MCP server over SSH](sdk/RUN_ON_YOUR_JOB.md#a-coding-agent-on-a-cluster-through-ssh) or [tunnel live measurements](sdk/RUN_ON_YOUR_JOB.md#reading-live-measurements-through-a-tunnel).

## Report an issue

TensorQuill is in alpha. If you find a bug, see a misleading result or get stuck following the docs, please [open a GitHub issue](https://github.com/tensorquill/tensorquill/issues/new).

For bugs, include the steps to reproduce the problem, what you expected, what happened and your Python, PyTorch and TensorQuill versions. Remove secrets and private training data from any examples or logs you share.

## License

[MIT](LICENSE-MIT)
