"""Data preparation and manual two-H100 controls for the installed Llama 3 debug recipe."""

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torchtitan.components.data.text_datasets import TextProcessor

from _titan_proof import check_recipe, recipe


def documents(length):
    for rank in range(2):
        for group in range(14):
            slots = (8 - rank - 2 * (group % 2)) * length // 16
            for i in range(16):
                number = 224 * rank + 16 * group + i
                yield f"{number:03d}" + (" " + chr(65 + number % 20)) * (slots - 4)


def expected_batch(docs, rank, group, length):
    start = rank * 224 + group * 16
    inputs, targets, positions = [], [], []
    for text in docs[start:start + 16]:
        tokens = [ord(c) for c in text if c != " "]
        inputs.extend([2002, *tokens])
        targets.extend([*tokens, 2003 if length == 128 else -100])
        positions.extend(range(len(tokens) + 1))
    pad = 8 * length - len(inputs)
    assert pad >= 0
    return (torch.tensor(inputs + [0] * pad), torch.tensor(targets + [-100] * pad),
            torch.tensor(positions + [j % length for j in range(pad)]), torch.arange(8 * length) >= len(inputs))


class MaskLast(TextProcessor):
    """Provide a real input without a target in every short document."""

    @dataclass(kw_only=True, slots=True)
    class Config(TextProcessor.Config):
        pass

    def __call__(self, sample, rng):
        row = super().__call__(sample, rng)
        labels = row.labels.copy()
        labels[-1] = -100
        return replace(row, labels=labels)


def configuration(length, selector):
    cfg = recipe(length, selector)
    if length == 64:
        packing = cfg.dataloader.dataset
        cfg.dataloader.dataset = replace(packing, dataset=replace(packing.dataset, processor=MaskLast.Config()))
        cfg.validator.dataloader = replace(cfg.dataloader)
    check_recipe(cfg, length, selector)
    return cfg


def prepare(root, length, assets):
    work = root / str(length)
    folder = work / "tests/assets/c4_test"
    folder.mkdir(parents=True)
    for name, digest in [
        ("tokenizer.json", "a9eb477ec2c2520fa45c2e73078e930ca57d316fe8cce2f45842ac3cc48f5271"),
        ("tokenizer_config.json", "acf745f72b6b8f4dd11ee38fa1931022978d408c0a3477495c8ab27086082697"),
    ]:
        assert hashlib.sha256((assets / name).read_bytes()).hexdigest() == digest
    (folder.parent / "tokenizer").symlink_to(assets.resolve(), target_is_directory=True)
    docs = list(documents(length))
    data = folder / "data.json"
    data.write_text("".join(json.dumps({"text": text}) + "\n" for text in docs))
    (work / "data.sha256").write_text(hashlib.sha256(data.read_bytes()).hexdigest())
    os.chdir(work)
    cfg = configuration(length, -1)
    tokenizer = cfg.tokenizer.build(tokenizer_path=cfg.hf_assets_path)
    for rank in range(2):
        loader = cfg.dataloader.build(dp_world_size=2, dp_rank=rank, tokenizer=tokenizer,
                                      max_context_length=length, num_tokens_per_microbatch=8 * length)
        try:
            iterator = iter(loader)
            for i in range(14):
                batch = next(iterator)
                actual = (batch.input, batch.labels, batch.positions, batch.padding_mask)
                torch.testing.assert_close(actual, expected_batch(docs, rank, i, length), rtol=0, atol=0)
        finally:
            loader.close()


FRESH = ("off", "repeat", "on", "plain_probe", "probe")
RESUMED = (*FRESH, "own")
FAULTS = ("fault_off", "fault_on")
ARMS = (*RESUMED, *FAULTS)


def destination(root, length, selector, arm):
    # Equal-length paths keep checkpoint metadata comparable across arms.
    return root / str(length) / f"run-{selector + 1}-{ARMS.index(arm)}"


def worker(root, length, selector, arm):
    import platform
    from importlib.metadata import version

    import tensorquill as tq
    from _titan_proof import history, records, train
    from _titan_regions import Trace

    rank = int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 2 and int(os.environ["LOCAL_RANK"]) == rank
    assert torch.cuda.device_count() == 2 and torch.cuda.get_device_capability(rank) == (9, 0)
    assert "H100" in torch.cuda.get_device_name(rank)
    assert platform.python_version() == "3.12.3" and torch.__version__ == "2.15.0+cu130"
    for package, expected in {"torchtitan": "0.4.0", "flash-attn-3": "3.0.1", "triton": "3.9.0",
                              "tokenizers": "0.22.2", "numpy": "2.5.5", "pyarrow": "25.0.1", "datasets": "4.7.0",
                              "grain": "0.2.18", "torch-remat": "0.2.2", "spmd-types": "0.3.1",
                              "attn-gym": "0.0.17", "torch-checkpointing": "0.1.1", "renderers": "0.1.12"}.items():
        assert version(package) == expected, package
    assert torch.cuda.nccl.version() == (2, 30, 7)
    assert Path(tq.__file__).resolve().parent == Path(os.environ["PYTHONPATH"]) / "tensorquill"
    for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
        os.environ[key] += f"/rank{rank}"
    run = history(arm, rank, selector, 8 * length)
    trace = Trace()
    work = root / str(length)
    os.chdir(work)
    target = destination(root, length, selector, arm)
    target.mkdir(exist_ok=True)
    if selector > 0:
        source = destination(root, length, -1, "on" if arm == "own" else "off") / "checkpoint" / f"step-{selector}"
        restore(source, target / "checkpoint" / source.name, rank)
    cfg = configuration(length, selector)
    cfg.dump_folder = str(target)
    path = target / f"rank{rank}.jsonl"
    assert not path.exists() and not (target / f"rank{rank}.pt").exists()
    run["launch"] = os.environ["TORCHELASTIC_RUN_ID"]
    run["revision"] = (root / "revision").read_text().strip()
    run["device"] = str(torch.cuda.get_device_properties(rank))
    config = json.dumps(cfg.to_dict(), sort_keys=True, default=str).replace(str(target), "<output>")
    run["config"] = re.sub(r" at 0x[\da-fA-F]+>", ">", config)
    run["data"] = hashlib.sha256(Path("tests/assets/c4_test/data.json").read_bytes()).hexdigest()
    assert run["data"] == (work / "data.sha256").read_text()
    print(run["interpreter"], run["device"], run["launch"], run["config"], flush=True)
    sink = None if arm in ("off", "repeat", "fault_off") else tq.JsonlSink(path)
    try:
        try:
            with torch.cuda.nvtx.range("fit"):
                train(cfg, trace, run, sink)
        except OSError:
            if run.get("failure") != "injected DCP failure":
                raise
        with torch.cuda.nvtx.range("postrun export"):
            if sink is not None:
                records(run, [json.loads(line) for line in path.read_text().splitlines()])
                marker = json.loads(path.with_suffix(".end.json").read_text())
                assert marker["attempt"] == run["rows"][0]["attempt"] and marker["records_bytes"] == path.stat().st_size
                assert marker["outcome"] == ("raised" if arm == "fault_on" else "closed")
            torch.save(run, target / f"rank{rank}.pt")
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def check_shards(pair):
    import math

    left, right = pair
    assert left["launch"] == right["launch"] and left["steps"] == right["steps"]
    assert left["shards"] == right["shards"] and left["shards"]
    assert (left["cuda_index"], right["cuda_index"]) == (0, 1)
    for a, b in zip(left["updates"], right["updates"], strict=True):
        squares = []
        for kind in ("grad", "weights"):
            assert a[kind].keys() == b[kind].keys() == left["shards"].keys()
            for name, (shape, axis) in left["shards"].items():
                full = torch.cat([a[kind][name], b[kind][name]], dim=axis)
                assert tuple(full.shape) == shape and full.dtype == torch.float32
                assert torch.isfinite(full).all()
                if kind == "grad":
                    squares.append(full.double().square().sum().item())
        assert a["norm"].item() == b["norm"].item()
        assert math.isclose(math.sqrt(math.fsum(squares)), a["norm"].item(), rel_tol=1e-5, abs_tol=1e-7)
    assert left["metrics"] == right["metrics"]
    for (step, values) in left["metrics"]:
        if "loss_metrics/global_avg_loss" in values:
            i = left["steps"].index(step)
            losses = [r["updates"][i]["loss"] for r in pair]
            assert values["loss_metrics/global_avg_loss"] == (losses[0] + losses[1]).item()
            counts = [sum(int(b[4]) for b in r["inputs"][i]) for r in pair]
            assert sum(counts) == (3328 if left["size"] == 1024 else 1600)
            assert values["loss_metrics/global_max_loss"] == max(
                (loss * sum(counts) / count).item() for loss, count in zip(losses, counts, strict=True))


def check_worker(run, root, length, selector, arm, rank):
    from _titan_regions import check_regions

    assert (run["arm"], run["rank"], run["selector"], run["size"]) == (arm, rank, selector, length * 8)
    assert run["revision"] == (root / "revision").read_text().strip()
    assert run["data"] == (root / str(length) / "data.sha256").read_text()
    assert run["loaded"] == (selector > 0, max(selector, 0))
    failed = arm.startswith("fault")
    assert run["steps"] == list(range(max(selector, 0) + 1, 3 if failed else 8))
    assert run["validation"] == [n for n in run["steps"] if n in (1, 2, 4, 6) and not (failed and n == 2)]
    assert run["saves"] == run["validation"] + ([] if failed else [7])
    assert run.get("failure") == ("injected DCP failure" if failed else None)
    folder = destination(root, length, selector, arm) / "checkpoint"
    for n in run["saves"]:
        assert (folder / f"step-{n}" / ".metadata").is_file()
    if failed:
        assert not (folder / "step-2" / ".metadata").exists()
    docs = list(documents(length))
    for i, (n, pair, update) in enumerate(zip(run["steps"], run["inputs"], run["updates"], strict=True)):
        assert len(pair) == 2
        for j, batch in enumerate(pair):
            expected = expected_batch(docs, rank, 2 * (n - 1) + j, length)
            torch.testing.assert_close(batch[:4], expected, rtol=0, atol=0)
        multiplier = [1., 1., 1., 1., .75, .5, .25][n - 1]
        assert update["lr"] == [.0008 * multiplier]
        assert torch.isfinite(update["loss"]).all()
        assert all(t.dtype == torch.bfloat16 for output in run["outputs"][2*i:2*i+2] for t in output.values())
    check_regions(run, blocks=6)


def compare(root):
    from _titan_checks import check_history, check_metrics, check_rows
    from _titan_proof import check_match, check_probe

    launches, processes, caches, attempts = set(), set(), set(), set()
    for length in (128, 64):
        original = []
        histories = {}
        for selector in (-1, 2, 1):
            controls = []
            diagnostics = []
            modes = list(FRESH if selector == -1 else RESUMED)
            if length == 128 and selector == -1:
                modes.extend(FAULTS)
            for arm in modes:
                label = f"{length}-{selector}-{arm}" if not arm.startswith("fault") else f"{length}-fresh-{arm}"
                for suffix in (".nsys-rep", ".sqlite"):
                    assert (root / (label + suffix)).stat().st_size > 0
                folder = destination(root, length, selector, arm)
                pair = [torch.load(folder / f"rank{i}.pt", weights_only=True, map_location="cpu") for i in range(2)]
                assert pair[0]["launch"] not in launches
                launches.add(pair[0]["launch"])
                check_shards(pair)
                if arm == "off":
                    controls = pair
                    if selector == -1:
                        original = pair
                if arm == "fault_off":
                    fault = pair
                for rank, run in enumerate(pair):
                    assert run["process"] not in processes and caches.isdisjoint(run["cache"])
                    processes.add(run["process"])
                    caches.update(run["cache"])
                    check_worker(run, root, length, selector, arm, rank)
                    reference = original[rank]
                    check_metrics(reference, run)
                    start = max(0, selector)
                    stop = start + len(run["steps"])
                    for key, stride in (("inputs", 1), ("updates", 1), ("outputs", 2)):
                        torch.testing.assert_close(run[key], reference[key][start*stride:stop*stride], rtol=0, atol=0)
                    if start:
                        saved = reference["updates"][start - 1]
                        torch.testing.assert_close(run["initial"], {k: saved[k] for k in run["initial"]}, rtol=0, atol=0)
                    torch.testing.assert_close(run["final"], reference["updates"][stop - 1]["weights"], rtol=0, atol=0)
                    base = fault[rank] if arm.startswith("fault") else controls[rank]
                    if run is not base:
                        check_match(base, run)
                        assert run["config"] == base["config"]
                    if arm in ("plain_probe", "probe"):
                        check_probe(base, run, 6)
                        if arm == "plain_probe":
                            diagnostics.append(run["probes"])
                        else:
                            assert diagnostics[rank] == run["probes"]
                    else:
                        assert run["events"] == base["events"] and run["caches"] == base["caches"]
                    if arm in ("on", "own", "plain_probe", "probe", "fault_on"):
                        check_rows(base, run, 6)
                        histories[arm, rank, selector] = run["rows"]
                        identity = (rank, run["rows"][0]["attempt"])
                        assert identity not in attempts
                        attempts.add(identity)
                print(label, "numerical and record checks passed")
        for arm in ("on", "own", "plain_probe", "probe"):
            first = "on" if arm == "own" else arm
            for rank in range(2):
                check_history(histories[first, rank, -1], histories[arm, rank, 2], histories[arm, rank, 1])
    print("Review CUDA, FA3, NCCL, compiler logs and host timelines separately before accepting compatibility.")


def restore(source, final, rank, bound=300):
    """Put the fresh run's save at ``final`` for this launch's native load: every rank calls it, before it builds
    its configuration and its trainer, and through files alone (a barrier would add a collective to the launch).

    Rank 0 copies the save to ``final`` with ``.partial`` appended, a name TorchTitan 0.4.0 never takes for a
    step folder (it reads only names that match ``step-(0|[1-9]\\d*)`` whole), compares the bytes, and only then
    renames the copy to ``final``, so no rank ever sees ``final`` before it is whole. A leftover of an earlier
    launch under either name stops it. Every other rank waits for ``final`` and raises after ``bound`` seconds.
    """
    import time

    if rank == 0:
        partial = final.with_name(final.name + ".partial")
        assert not final.exists() and not partial.exists(), final
        copied = shutil.copytree(source, partial)
        for path in source.rglob("*"):
            if path.is_file():
                assert path.read_bytes() == (copied / path.relative_to(source)).read_bytes()
        partial.rename(final)
        return
    deadline = time.monotonic() + bound
    while not final.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"rank {rank} waited {bound} s for rank 0 to copy {final}")
        time.sleep(0.1)
