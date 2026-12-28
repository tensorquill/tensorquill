# TensorQuill

> [!WARNING]
> **In development.** TensorQuill has no release yet: 0.1.0 is being prepared and it is not on PyPI. From 0.1.0, the names [sdk/README.md](sdk/README.md#what-is-public-and-how-a-name-is-retired) lists as public are kept through every 0.1.x release and retired only as it says, and a run recorded with 0.1.0 or later stays readable and comparable by every later 0.x version. A server's store and the protocol between the SDK and the server are not covered.

TensorQuill is a debugger for PyTorch training runs. It records statistics inside a training job on every step (MoE router load, block activations, gradient and weight norms, logged values), cheaply enough to leave on and in a way that survives `torch.compile`, and its detectors say what went wrong, where and from which step: 44 kinds of incident, from expert collapse and gradient spikes to stalled weights and silent ranks. Each kind also says whether it was checked, so "no incidents" is never read as "nothing wrong".

## One package, two parts

- [`sdk/`](sdk/README.md): the Python package `tensorquill`. Capture (`tensorquill.init`), the detectors, and the readers: the command line (`python -m tensorquill`), a read-only MCP server for a coding agent, run comparison, and `python -m tensorquill serve`, which starts the server and runs the detectors beside it.
- [`server/`](server/README.md): the Rust program `tensorquill-server`, which the `tensorquill` wheel carries. It takes each rank's records over Arrow Flight, or reads the folder the SDK writes them to, stores them as Parquet on local disk, judges each rank's liveness and serves what it stored over a read-only HTTP API on loopback. It runs no detector of its own.

The two speak one protocol number (8): `serve` refuses a server program that reports another.

## Install

The package declares version 0.1.0 (`sdk/src/tensorquill/__init__.py`, `server/Cargo.toml`), which is not yet published: there is no release and it is not on PyPI. Once it is, `pip install tensorquill` installs the package, pyarrow and, on Linux x86-64 and arm64 (glibc 2.17 or newer) and macOS arm64, the server program beside the interpreter; elsewhere (Windows, Intel macOS, musl Linux) it installs without the program, which reading local records does not need, and `serve` says how to build one. From a clone, in the training job's environment (Python 3.11 or later, PyTorch 2.6 or later; [sdk/README.md](sdk/README.md#install) says which versions CI tests and how often), as CI installs it:

```bash
python -m pip install -e './sdk[torch,flight]'
```

`torch` is an extra: without it the package installs the readers alone, and `tensorquill.init` says in one line what to install. Other extras are listed in [sdk/README.md](sdk/README.md#install). An install for editing builds no program.

To build a wheel from source, run `python -m build sdk` from the clone. Once the package is published, `pip install --no-binary tensorquill tensorquill` requests a source distribution. pip may reuse a locally cached wheel. Building either wheel from source compiles the server by default and requires Rust and `cargo`. Set `TENSORQUILL_BUILD_SKIP_SERVER=1` to build without the server.

To build the server separately for streaming or serving a store, use a Rust toolchain.

```bash
cargo build --release --manifest-path server/Cargo.toml
export TENSORQUILL_SERVER_BIN=$PWD/server/target/release/tensorquill-server
```

## Quickstart

<!-- invisible-code-block: python
import torch
from torch import nn

torch.manual_seed(0)
device = "cpu"


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(8, 8) for _ in range(4))

    def forward(self, x):
        for block in self.blocks:
            x = torch.relu(block(x))
        return x.pow(2).mean()


model = Model()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
loader = [torch.randn(4, 8) for _ in range(3)]
-->

```python
import torch
import tensorquill

session = tensorquill.init(model)          # after model.to(device), before the first compiled call; routers={...} for MoE
model = torch.compile(model)
for batch in loader:
    loss = model(batch)
    optimizer.zero_grad()
    loss.backward()
    session.log({"train/loss": loss})      # before optimizer.step(), which ends the step
    optimizer.step()
session.close()                            # one JSON line a step in tensorquill-out/<run_id>.rank<rank>.jsonl
```

**Resuming from a checkpoint?** Include `"tensorquill": session.state_dict()` when building your training checkpoint. Restore the model and optimizer first, then call `session = tensorquill.init(model, resume_state=checkpoint)`. A save after step 499 continues at 500 under the same run ID. If progress is unavailable, a requested resume leaves capture off unless you supply a trusted `start_step`. See the [checkpoint example](sdk/README.md). A checkpoint is recorded only where your loop asks for it (`session.checkpoint`) or an integration confirms it, and its folder only where you pass `folder=` (an integration's `record_folder=True`).

A check TensorQuill could not make is listed under `not_checked` with its reason, and its kind reads `unavailable`: a run with no incidents there has not been found clean.

## With a training framework

Each integration makes the calls of the loop above at its framework's own moments, through the same public calls ([what each one records](sdk/README.md#training-frameworks)). Install its extra (`lightning`, or `huggingface` for the Trainer and Accelerate) or, for OLMo-core, the library itself. Importing an integration without its library raises Python's `ModuleNotFoundError`, which names the library.

- **Hugging Face Trainer.** `from tensorquill.integrations.huggingface import TensorQuillCallback`; pass `callbacks=[TensorQuillCallback()]` to `Trainer`. It opens the session when training begins and adds the loss, the norm before clipping, the data wait, evaluation and checkpoint phases and confirmed saves.
- **PyTorch Lightning.** `from tensorquill.integrations.lightning import TensorQuillCallback`; pass `callbacks=[TensorQuillCallback()]` to `Trainer`. It opens the session when fitting begins and adds the trainer's step count, the accumulated loss, the data wait, validation as a phase and saves of the standard writer.
- **Accelerate.** `from tensorquill.integrations.accelerator import watch_accelerator`; after `session = tensorquill.init(model, scaler=accelerator.scaler)`, call `watch_accelerator(session, accelerator=accelerator)`. It adds the loss passed to `accelerator.backward`, the norm `clip_grad_norm_` returns, the fetch time and the main writer's saves and loads.
- **OLMo-core.** `from tensorquill.integrations.olmo_core import TensorQuillCallback`; once the trainer is built, `trainer.add_callback("tensorquill", TensorQuillCallback())`. It opens the session before the first forward and adds OLMo-core's own step numbers and rates, gradients before clipping, its metrics, evaluations and completed saves. CI tests it with OLMo-core 3.0.0 on PyTorch 2.13: OLMo-core 3.0.0 holds its users below PyTorch 2.14.

TorchTitan 0.4.0 has an integration too (`tensorquill.integrations.torchtitan.build_trainer`), tested on the CPU only, with PyTorch 2.15.0; any other TorchTitan, 0.5.0 among them, is refused by name and records nothing. Its hardware proof has not been run on this release ([sdk/README.md](sdk/README.md#training-frameworks)). What has run, and on what, is in [sdk/VERIFICATION.md](sdk/VERIFICATION.md).

## Reading a run

With the command line, on a records file or a run folder in a server's store:

```bash
python -m tensorquill tensorquill-out/<run_id>.rank0.jsonl          # incidents, and <run_id>.rank0.evidence.json
python -m tensorquill runs tensorquill-out                          # every run in the folder
python -m tensorquill serve --records tensorquill-out --store ./store   # a server and its judge over the folder
python -m tensorquill ./store/runs/<run_id> --rank all --watch      # every rank, as the run goes
```

In a web page the server serves itself: add `--ui` to `python -m tensorquill serve` and open the address it prints (port 50052 on 127.0.0.1 unless `--http-listen` names another). It says whether each run needs a look and leads from the verdict to each incident, drawn on its run's steps with the series that shows it; it only reads, loads nothing from the network and listens on loopback, so from another machine you reach it through the SSH tunnel the server prints ("The page" in [server/README.md](server/README.md)).

With a coding agent, through the read-only MCP server over standard input and output: `python -m tensorquill.mcp_server PATH` (installed, also `tensorquill-mcp PATH`; it needs the SDK's `mcp` extra, `tensorquill[mcp]`), where `PATH` is a records file, an evidence file or a run folder in a store. On a cluster that lets you in by SSH, the agent's client starts it on the head node through `ssh` ([RUN_ON_YOUR_JOB.md](sdk/RUN_ON_YOUR_JOB.md), "A coding agent on a cluster, through SSH"). Give the agent [AGENT_INSTRUCTIONS.md](sdk/AGENT_INSTRUCTIONS.md).

## More

- [sdk/RUN_ON_YOUR_JOB.md](sdk/RUN_ON_YOUR_JOB.md): adding TensorQuill to your own job, framework by framework, and reading what it found.
- [sdk/README.md](sdk/README.md): the reference: what is captured, the incident kinds and their thresholds, streaming, serving and the readers.
- [sdk/VERIFICATION.md](sdk/VERIFICATION.md): what has been run, and on what hardware.
- [server/README.md](server/README.md): the server, its store, rank states, the folder route and the read API.

## License

TensorQuill is licensed under the [MIT License](LICENSE-MIT).
