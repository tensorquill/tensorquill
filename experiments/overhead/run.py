"""Capture's added step time on each supported configuration: one run of the overhead harness for each, one summary.

    python experiments/overhead/run.py --out runs/overhead                         # every configuration, on the GPU
    python experiments/overhead/run.py --out runs/overhead-1b --configs dense-1b   # the 1.7B model alone
    python experiments/overhead/run.py --out runs/overhead-opt --configs dense-1b --opt-in
    python experiments/overhead/run.py --out runs/overhead --configs lora -- --rounds 60
    python experiments/overhead/run.py --out runs/overhead --resume                # finish a run that stopped
    python experiments/overhead/run.py --out runs/overhead-toy --toy -- --rounds 1 --steps 50 --compile none

**What is measured.** For each configuration, `sdk/examples/overhead_harness.py` times the same training steps with
capture off and with the default capture (`tensorquill.init(model)`, plus the model's routers where it has them), each
arm in a fresh process, in paired rounds, and judges the median difference against the limit (`--limit`, 3% unless
given): met, not met, or cannot tell. The harness's own page says how a round runs, how the interval is made and when
a verdict is withheld (a shared GPU, identical arms that disagree, fewer than six rounds). Everything after `--` goes
to every harness run as written (`--rounds`, `--steps`, `--warmup`, `--compile`, `--device`, `--seed`,
`--max-vram-delta-mib`, `--max-host-pinned-delta-mib`, `--memray`).

**Memory.** The harness also reads each arm's memory and gives the default capture a memory verdict against capture
off (its page says what is read and when a verdict is withheld): not met for an out-of-memory error, an allocator
retry more than capture off's, or allocated bytes that rise after every window; cannot tell when a reading is
missing. The summary carries each configuration's memory verdict, its peak of allocated device memory and of pinned
host memory over capture off's, and the transfer mode. No ceiling on either delta is built in: one is judged only
when its flag follows `--`. A configuration whose run holds no memory verdict is never read as met.

**Opt-in costs.** `--opt-in` runs the harness's `opt_in` arms: beside the default capture, `updates=True` and a probe
pass, each timed against the default capture and reported with no limit. They add two arm processes to every round
and do not move the configuration's verdict.

**The configurations.**

- `dense`: every weight of SmolLM2-360M trains.
- `lora`: a rank-16 `peft` adapter on SmolLM2-360M; the model's own weights do not train.
- `moe`: Granite, with its routers read.
- `dense-1b`: every weight of SmolLM2-1.7B trains, at 4 x 1024 over ten rounds (on CUDA the harness loads it in
  BF16 and compiles it with Inductor). The percentage limit is meant for models from 1B parameters up, so this is
  the configuration that decides; it downloads the 1.7B model on first use and takes longer than the others.
- `rl`: not built. No RL setup is recorded, so there is nothing to time; the summary lists it as not measured.

`--toy` swaps each model for a small one made on the spot (a two-layer Llama written to `--out`, and the harness's
toy MoE; `dense-1b` gets the same toy at the toy's shape) and runs on the CPU with no download. A toy run shows that
the script runs; the harness scores no limit off a CUDA GPU and reads no allocator counter there, so its status is
`dry_run` and it says nothing of the overhead or of memory.

**The tree measured** is the one this file sits in: `sdk/src` goes first on the harness's import path.

**Files** in `--out`: one folder for each configuration, as the harness writes it (`result.json`, `verdict.json`,
`table.txt`, every arm's raw times), then `summary.json` and `summary.txt`.

**Exit status**, as the harness's: 0 when every configuration asked for is met in time and in memory (or the run is a
dry run), 1 when one is not met in either or an arm failed, 2 for bad arguments or a missing package, 3 when one
cannot be told. A configuration that
is not built is never counted as met: the summary's `not_measured` names it whatever the exit status.

**Measured so far:** nothing on a GPU. On Dec 10, 2026 the toy run of `dense`, `lora` and `moe` passed on an Apple
M-series CPU with PyTorch 2.15.0, and on Dec 25, 2026 the toy run of `dense-1b` on the same machine. No memory figure
has been read on a GPU: on the CPU every allocator counter is unavailable and the memory verdict is "cannot tell".
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
HARNESS = REPO / "sdk" / "examples" / "overhead_harness.py"
SRC = REPO / "sdk" / "src"
LIMIT = 0.03
ARM = "default"
DENSE_MODEL = "HuggingFaceTB/SmolLM2-360M"
LARGE_MODEL = "HuggingFaceTB/SmolLM2-1.7B"
LARGE_SHAPE = ("--batch-size", "4", "--seq-len", "1024", "--rounds", "10", "--compile", "default")
LORA_RANK = 16
TOY_LORA_RANK = 4
TOY_SHAPE = ("--batch-size", "2", "--seq-len", "32")
EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_PROVEN = 0, 1, 2, 3
CONFIGS: dict[str, dict[str, Any]] = {
    "dense": {"what": f"dense SFT: every weight of {DENSE_MODEL} trains", "model": DENSE_MODEL, "lora": 0},
    "lora": {"what": f"LoRA: a rank-{LORA_RANK} peft adapter on {DENSE_MODEL}, whose own weights do not train",
             "model": DENSE_MODEL, "lora": LORA_RANK, "needs": "peft"},
    "moe": {"what": "MoE: Granite with its routers read", "model": "granite", "lora": 0},
    "dense-1b": {"what": f"dense SFT from 1B parameters up: every weight of {LARGE_MODEL} trains, 4 x 1024, ten rounds "
                         "(BF16 and Inductor on CUDA)", "model": LARGE_MODEL, "lora": 0, "harness": LARGE_SHAPE},
}
NOT_BUILT = {"rl": "no RL setup is recorded yet, so there is nothing to time"}
OWN_OPTIONS = ("--out", "--model", "--lora", "--arm", "--arm-set", "--arms-file", "--limit", "--resume", "--extend")


def toy_dense(folder: Path) -> Path:
    """A two-layer Llama with random weights, saved where `from_pretrained` can read it: SmolLM2's class, no download."""
    import torch
    import transformers

    if not (folder / "config.json").exists():
        torch.manual_seed(0)
        config = transformers.LlamaConfig(
            vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=2, max_position_embeddings=64)
        transformers.LlamaForCausalLM(config).save_pretrained(folder)
    return folder


OPT_IN = ("updates", "probe")  # the harness's `opt_in` arms, each over the default capture, reported and not judged


def harness_command(name: str, out: Path, *, toy: bool, limit: float, resume: bool, rest: list[str],
                    opt_in: bool = False) -> list[str]:
    """The harness's command line for one configuration: no arm set of its own, one arm with the default capture;
    with `opt_in`, the harness's `opt_in` set, whose `default` arm is the same one."""
    config = CONFIGS[name]
    model, lora, extra = config["model"], config["lora"], list(config.get("harness", ()))
    if toy:
        extra = ["--device", "cpu"]
        if name == "moe":
            model = "toy"
        else:
            model, lora, extra = str(toy_dense(out / "toy-dense")), TOY_LORA_RANK if lora else 0, extra + list(TOY_SHAPE)
    target = out / name
    arms = (["--arm-set", "opt_in"] if opt_in else
            ["--arm-set", "none", "--arm", f"{ARM}=" + json.dumps({"init": {}, "limit": limit})])
    command = [sys.executable, str(HARNESS), "--out", str(target), "--model", model, *arms, "--limit", str(limit)]
    if lora:
        command += ["--lora", str(lora)]
    if resume and (target / "plan.json").exists():
        command.append("--resume")
    return command + extra + rest


def read_run(folder: Path) -> dict[str, Any]:
    """What one harness run decided, from its `verdict.json` and `result.json`; an unreadable run says why."""
    try:
        verdict = json.loads((folder / "verdict.json").read_text())
        result = json.loads((folder / "result.json").read_text())
    except (OSError, ValueError) as error:
        return {"status": "no_result", "why": f"{type(error).__name__}: {error}"}
    arm = (verdict.get("arms") or {}).get(ARM) or {}
    sizes = [r for key, r in (result.get("rounds") or {}).items() if key.startswith(f"{ARM}-r")]
    return {
        "status": verdict.get("status"), "reasons": verdict.get("reasons") or [], "gpu_check": verdict.get("gpu_check"),
        "median": arm.get("median"), "interval": arm.get("interval"), "limit": arm.get("limit"),
        "verdict": arm.get("verdict"), "why": arm.get("why"), "rounds": arm.get("rounds"),
        "identical_arms": ((verdict.get("arms") or {}).get("off-again") or {}).get("verdict"),
        "device": result.get("device"), "torch": sizes[0].get("torch") if sizes else None,
        "parameters": sizes[0].get("parameters") if sizes else None,
        "trainable": sizes[0].get("trainable") if sizes else None,
        **read_memory(arm.get("memory")),
        "opt_in": {other: {"baseline": entry.get("baseline"), "median": entry.get("median"),
                           "interval": entry.get("interval"), "rounds": entry.get("rounds"),
                           "memory_verdict": read_memory(entry.get("memory"))["memory_verdict"]}
                   for other, entry in (verdict.get("arms") or {}).items() if other in OPT_IN},
    }


def read_memory(memory: Any) -> dict[str, Any]:
    """The arm's memory verdict as the harness gave it; a run without one has None, which is never read as met."""
    memory = memory if isinstance(memory, dict) else {}
    ceilings = memory.get("ceilings") if isinstance(memory.get("ceilings"), dict) else {}
    delta = lambda key: (ceilings.get(key) or {}).get("worst_delta_mib")  # noqa: E731
    return {"memory_verdict": memory.get("verdict"), "memory_why": memory.get("why"),
            "vram_delta_mib": delta("vram"), "host_pinned_delta_mib": delta("host_pinned"),
            "transfer": memory.get("transfer")}


def summarize(runs: dict[str, dict[str, Any]], *, limit: float, toy: bool) -> dict[str, Any]:
    """The summary and the exit status from every configuration's run: the worst of them decides, and a dry run or a
    configuration that is not built is never read as met."""
    codes = [run.get("exit") for run in runs.values()]
    statuses = [run.get("status") for run in runs.values()]
    if not runs or any(code == EXIT_USAGE for code in codes):
        code, status = EXIT_USAGE, "not_run"
    elif (any(code not in (EXIT_PASS, EXIT_NOT_PROVEN) for code in codes) or "no_result" in statuses
          or any(run.get("memory_verdict") == "not met" for run in runs.values())):
        code, status = EXIT_FAIL, "failed"
    elif any(code == EXIT_NOT_PROVEN for code in codes):
        code, status = EXIT_NOT_PROVEN, "not_proven"
    elif all(s == "dry_run" for s in statuses):
        code, status = EXIT_PASS, "dry_run"
    elif all(run.get("verdict") == "met" and run.get("memory_verdict") == "met" for run in runs.values()):
        code, status = EXIT_PASS, "met"
    else:
        code, status = EXIT_NOT_PROVEN, "not_proven"
    return {"status": status, "code": code, "limit": limit, "toy": toy, "arm": ARM,
            "configurations": {name: {"what": CONFIGS[name]["what"], **run} for name, run in runs.items()},
            "not_measured": {**NOT_BUILT, **{n: "not asked for in this run" for n in CONFIGS if n not in runs}}}


def _pct(value: Any) -> str:
    return "none" if not isinstance(value, (int, float)) else f"{value * 100:+.2f}%"


def _mib(value: Any) -> str:
    return "not read" if isinstance(value, bool) or not isinstance(value, (int, float)) else f"{value:+.3f} MiB"


def table(summary: dict[str, Any]) -> str:
    lines = [f"Capture overhead, default capture against capture off; limit {summary['limit'] * 100:g}%"
             + (" (toy models on the CPU: a dry run, nothing is judged)" if summary["toy"] else ""), ""]
    for name, run in summary["configurations"].items():
        interval = run.get("interval")
        span = "none" if not interval else f"[{_pct(interval[0])}, {_pct(interval[1])}]"
        sizes = "" if not run.get("parameters") else f"; trains {run['trainable']:,} of {run['parameters']:,} parameters"
        lines.append(f"{name:6} {str(run.get('verdict') or run.get('status')):12} median {_pct(run.get('median'))}, "
                     f"range {span}, {run.get('rounds') or 0} rounds{sizes}")
        lines.append(f"       memory {run.get('memory_verdict') or 'not judged'}; device peak delta {_mib(run.get('vram_delta_mib'))}, "
                     f"pinned host delta {_mib(run.get('host_pinned_delta_mib'))}")
        for other, entry in (run.get("opt_in") or {}).items():
            lines.append(f"       {other} over {entry.get('baseline')}: median {_pct(entry.get('median'))}, "
                         f"{entry.get('rounds') or 0} rounds, memory {entry.get('memory_verdict') or 'not judged'} "
                         "(reported, not part of the default capture's figure)")
        said = ([run["why"]] if run.get("why") else []) + list(run.get("reasons") or [])
        lines += [f"       {reason}" for reason in dict.fromkeys(said)]
    lines.append("")
    lines += [f"Not measured: {name}: {why}" for name, why in summary["not_measured"].items()]
    lines.append(f"Status: {summary['status']} (exit {summary['code']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    rest: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, rest = argv[:cut], argv[cut + 1:]
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True, help="a new folder (or one to --resume)")
    parser.add_argument("--configs", default=",".join(CONFIGS), help=f"some of {', '.join(CONFIGS)}, comma-separated")
    parser.add_argument("--limit", type=float, default=LIMIT, help="the overhead allowed, as a fraction (0.03)")
    parser.add_argument("--toy", action="store_true", help="small models made here, on the CPU: a dry run")
    parser.add_argument("--resume", action="store_true", help="finish the configurations of a run that stopped")
    parser.add_argument("--opt-in", action="store_true",
                        help="also time updates=True and a probe pass, each over the default capture (two more arms)")
    args = parser.parse_args(argv)
    names = [name for name in args.configs.split(",") if name]
    unknown = [name for name in names if name not in CONFIGS]
    if unknown or not names:
        why = NOT_BUILT.get(unknown[0]) if unknown else "none given"
        print(f"run.py: --configs {args.configs!r}: " + (f"{unknown[0]}: {why}" if why else f"one or more of {', '.join(CONFIGS)}"),
              file=sys.stderr)
        return EXIT_USAGE
    taken = [option for option in rest if option.split("=", 1)[0] in OWN_OPTIONS]
    if taken:
        print(f"run.py: {taken[0]} is set by this script for every configuration; it cannot follow --", file=sys.stderr)
        return EXIT_USAGE
    wanted = ["torch"] + (["transformers"] if set(names) - {"moe"} or not args.toy else [])
    wanted += [CONFIGS[name]["needs"] for name in names if CONFIGS[name].get("needs")]
    missing = [package for package in dict.fromkeys(wanted) if importlib.util.find_spec(package) is None]
    if missing:
        print(f"run.py: not installed here: {', '.join(missing)}", file=sys.stderr)
        return EXIT_USAGE
    if args.out.exists() and not args.resume:
        print(f"run.py: {args.out} exists (use --resume to finish it)", file=sys.stderr)
        return EXIT_USAGE
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    runs: dict[str, dict[str, Any]] = {}
    for name in names:
        command = harness_command(name, args.out, toy=args.toy, limit=args.limit, resume=args.resume, rest=rest,
                                  opt_in=args.opt_in)
        print(f"\n== {name}: {CONFIGS[name]['what']}\n   {' '.join(command[1:])}", flush=True)
        done = subprocess.run(command, env=env)
        runs[name] = {"exit": done.returncode, "command": command[1:], **read_run(args.out / name)}
    summary = summarize(runs, limit=args.limit, toy=args.toy)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    text = table(summary)
    (args.out / "summary.txt").write_text(text + "\n")
    print("\n" + text + f"\n\nSummary: {args.out / 'summary.json'}")
    return summary["code"]


if __name__ == "__main__":
    sys.exit(main())
