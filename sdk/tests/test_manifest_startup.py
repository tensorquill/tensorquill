"""Wall-clock observations in a warm interpreter, with no latency threshold."""

import json
import platform
from time import perf_counter

import torch

import tensorquill as tq
from tensorquill.manifest import clean_config


def _report(capsys, case, operation, samples):
    with capsys.disabled():
        print(f"\nmanifest-startup platform={platform.system()} python={platform.python_version()} "
              f"torch={torch.__version__} case={case} operation={operation} "
              f"first_ms={samples[0]:.4f} repeats_ms={[round(ms, 4) for ms in samples[1:]]}", flush=True)


def measure_clean_config(capsys, case, config):
    samples = []
    for _ in range(4):
        start = perf_counter()
        cleaned = clean_config(config)
        samples.append((perf_counter() - start) * 1000)
    _report(capsys, case, "clean_config", samples)
    return cleaned


def test_local_startup_records_bounded_settings_without_initializing_cuda(tmp_path, monkeypatch, capsys):
    calls = []

    def refuse(*args, **kwargs):
        calls.append("CUDA initialization")
        raise AssertionError("CUDA initialization")

    monkeypatch.setattr(torch.cuda, "_lazy_init", refuse)
    monkeypatch.setattr(torch.cuda, "init", refuse)
    for key in ("TENSORQUILL_ENDPOINT", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)

    settings = {"batch_size": 16, "optimizer": {"name": "AdamW", "weight_decay": 0.01},
                "data_url": "https://example.org/data?sig=example", "output_dir": "/tmp/example"}
    oversized = {**settings, "matrix": [[1] * 256 for _ in range(256)]}
    for case, values in (("plain", settings), ("oversized", oversized)):
        samples = {"fresh": [], "restart": []}
        for index in range(4):
            run_id = f"{case}-{index}"
            path = tmp_path / f"{run_id}.rank0.jsonl"
            for seed, phase in enumerate(samples, start=17):
                config = dict(values, lr=0.001, seed=seed)
                model = torch.nn.Linear(8, 4, device="cpu")
                sink = tq.JsonlSink(path)
                start = perf_counter()
                session = tq.init(model, sink=sink, run_id=run_id, config=config, quiet=True)
                samples[phase].append((perf_counter() - start) * 1000)
                session.close()

                assert not calls
                assert path.is_file()
                raw = (tmp_path / f"{run_id}.run.json").read_bytes()
                assert len(raw) <= 60_000
                doc = json.loads(raw)
                assert doc["python_version"] == platform.python_version()
                saved = doc["config"]
                assert len(json.dumps(saved, ensure_ascii=False, separators=(",", ":")).encode()) <= 20_480
                assert saved["lr"] == 0.001 and saved["seed"] == seed
        for phase, times in samples.items():
            _report(capsys, case, phase, times)
        assert measure_clean_config(capsys, case, config) == saved
        assert not calls
