# TensorQuill

**TensorQuill is a debugger for PyTorch training runs.** When loss jumps, you can see which layers had unusual activations, how large the gradients were before clipping, and whether other ranks saw the same change.

TensorQuill records statistics during training, including under `torch.compile`. Its [detectors](sdk/README.md#incident-kinds) flag events such as gradient spikes, stalled weights and overloaded experts. Each finding points to the evidence and suggests what to check next.

[Try it on CPU](#install) · [Use your training loop](#use-tensorquill-in-your-training-job) · [Open the dashboard](#reading-a-run) · [Check hardware coverage](sdk/VERIFICATION.md)

## Install

TensorQuill 0.1.0 is in development. To install from source, activate your training environment and run this command from the repository root. Capture requires **Python 3.11+** and **PyTorch 2.6+**.

```bash
python -m pip install -e './sdk[torch]'
```

Local recording and analysis need no GPU or server. See [installation options](sdk/README.md#install) for framework extras and tested versions.

<details>
<summary>Build a wheel from source</summary>

The default wheel build compiles the server and requires Rust and Cargo. To build a wheel without the server, run this command from the repository root.

```bash
TENSORQUILL_BUILD_SKIP_SERVER=1 python -m pip wheel --no-deps ./sdk
```

</details>

## Quickstart

Make one input ten times larger at step 15 and see what changes. Save this as `demo.py` in an empty directory. Use the default TensorQuill settings and run outside any distributed launcher.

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

From that directory, run the demo and inspect its recording.

```bash
python demo.py
python -m tensorquill tensorquill-out/spike.rank0.jsonl --guidance
```

Look for these two lines in the output.

```text
Gradient spike at step 15: norm 170, 91× the median of recent steps (score 1417.6)
Activation spike at step 15 in Linear: abs_max 9× its recent median (score 127.6); 1 step affected
```

**Why is the norm 170 when the clipping limit is 1?** TensorQuill records the norm that PyTorch computes *before* clipping. The output of the linear layer also jumped on that step. In your own run, check the input batch and nearby steps before changing the learning rate.

The CLI saves the findings in `tensorquill-out/spike.rank0.evidence.json`. Look under `kind_checks` to see what the detectors could check. In this run, `grad_spike` reads `checked`. The model has no experts, so `moe_imbalance` reads `not_configured`.

## Use TensorQuill in your training job

In a [plain PyTorch loop](sdk/RUN_ON_YOUR_JOB.md#plain-pytorch), open the session after moving the model to its device and before the first compiled call. Record the loss you used for backpropagation before `optimizer.step()`, which marks the step boundary. The context manager closes the session and flushes the records.

| Training setup | Start here |
| --- | --- |
| Hugging Face Trainer or PyTorch Lightning | Add the [Trainer callback](sdk/README.md#hugging-face-trainer) or [Lightning callback](sdk/README.md#pytorch-lightning). |
| Accelerate or OLMo-core | [Watch the accelerator](sdk/README.md#accelerate) or [register the OLMo-core callback](sdk/README.md#olmo-core). |
| TorchTitan | [Build the trainer](sdk/README.md#torchtitan-040) with version 0.4.0. TensorQuill supports only this version and has verified it on CPU. |
| Mixture-of-experts models | [Choose the routers to watch](sdk/README.md#moe-routers) to see how tokens reach experts. |
| Distributed training | [Set up multiple ranks](sdk/README.md#several-ranks) and check for missing records. |
| Checkpoint resume | [Save the session state](sdk/README.md#quick-start) to continue with the same run ID and step numbering. [Record the save](sdk/README.md#data-progress-and-checkpoints) separately. |

## Reading a run

**Dashboard.** [Build the Rust server](sdk/RUN_ON_YOUR_JOB.md#1-install) from the same checkout. In the directory containing `tensorquill-out`, start the read-only dashboard.

```bash
python -m tensorquill serve --records tensorquill-out --store ./store --ui
```

Open the printed local address. In **Runs**, choose **spike**, then open **Incidents** and pin step 15. [Compare nearby steps](server/README.md#investigate-an-update) or [connect over SSH](sdk/RUN_ON_YOUR_JOB.md#open-the-dashboard). A finished capture means recording ended. Check the training job itself to confirm it succeeded.

**Command line.** [List, watch or compare runs](sdk/README.md#reading-a-run), or [save a Markdown and JSON report](sdk/README.md#a-single-run-report).

**Coding agents.** [Set up the read-only MCP server](sdk/README.md#for-a-coding-agent-a-read-only-mcp-server) and give your agent the [investigation instructions](sdk/AGENT_INSTRUCTIONS.md).

## Reference

- [Python SDK](sdk/README.md) covers capture, detectors, readers and [measured overhead](sdk/README.md#overhead).
- [Rust server](server/README.md) covers streaming, local storage, rank status and the read API.
- [Compatibility policy](sdk/README.md#what-is-public-and-how-a-name-is-retired) covers public names and recorded runs starting with 0.1.0. The server store and SDK–server protocol are outside that guarantee.

## License

[MIT](LICENSE-MIT)
