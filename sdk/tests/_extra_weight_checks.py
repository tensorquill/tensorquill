"""A refused weight norm in OLMo-core's trainer and in TorchTitan's engine, each beside a plain loop that makes the same
public calls, for test_olmo_core_callback and test_integration_twins. Importing this file imports neither framework."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import torch
from torch import nn

import tensorquill
from _weight_training import refused_norm

REASON = "weight norm reduction raised NotImplementedError"


@contextmanager
def planted(norms):
    """`refused_norm`, given its weight by the run once the model is built. The optimizer it makes is not used."""
    with refused_norm(norms) as make:
        yield lambda weight: make(SimpleNamespace(net=SimpleNamespace(weight=weight), parameters=lambda: [weight]))


def check_refused_weight(folder, name, run):
    """`run(side, path, plant)` makes three updates of a new model, by the framework ("integration") or by the plain
    loop ("plain"), with a weight check and the update sizes at each. It gives `plant` the weight `name` before the
    first and returns the model. Of three such pairs, the second is refused that weight's norm at its second check."""
    from test_integration_twins import assert_same_records, exact

    hidden = {"integration": [], "plain": []}
    files, trained = {}, []
    for case in ("clean", "refused", "again"):
        files[case] = [folder / case / side / "twins.rank0.jsonl" for side in hidden]
        for side, path in zip(hidden, files[case]):
            with planted(hidden[side]) if case == "refused" else nullcontext(lambda weight: None) as plant:
                trained.append(dict(run(side, path, plant).named_parameters()))

    # Training ends at the same bits in all six runs.
    names = trained[0].keys()
    for weights in trained[1:]:
        assert weights.keys() == names
        assert [key for key in names if not torch.equal(weights[key], trained[0][key])] == []

    clean, refused, again = (assert_same_records(*pair) for pair in files.values())
    assert exact(again) == exact(clean)
    steps = [row for row in clean if row.get("seq") is None]
    assert [row["step"] for row in steps] == [1, 2, 3]
    for row in steps:
        assert row["weight_norms"].keys() == row["update_rms"].keys() == names and len(names) > 1
        assert "weights_not_read" not in row and "update_not_read" not in row
    assert [row.get("weights_unchanged") for row in steps] == [None, [], []]

    # The refusal hides one norm, the one PyTorch still gives there. Everything else is recorded as in the clean pair,
    # the weight's own norm at the next check included.
    norm = steps[1]["weight_norms"].pop(name)
    assert {side: set(norms) for side, norms in hidden.items()} == {"integration": {norm}, "plain": {norm}}
    steps[1]["weights_not_read"] = {name: REASON}
    assert exact(refused) == exact(clean)

    for case, pair in files.items():
        for file in pair:
            evidence = tensorquill.build_evidence(file)
            check = evidence["kind_checks"]["stalled_weights"]
            gaps = [gap for gap in evidence.get("not_checked", []) if gap.get("check") == "weight_norms"]
            assert evidence["kind_checks"]["update_spike"]["value"] == "checked"
            if case != "refused":
                assert check["value"] == "checked" and not gaps
                continue
            gap, = gaps
            assert gap["step"] == 2 and gap["parameters"] == [name] and REASON in gap["reason"]
            assert check["value"] == "unavailable" and check["reason"] == gap["reason"]
            assert evidence["run_state"]["state"] == "degraded"


def titan_run(side, path, plant):
    """Three updates of two weights by TorchTitan's engine, or by the loop that makes its calls."""
    import pytest
    from _titan_cpu import Scale, config, model
    from tensorquill.integrations.torchtitan import build_trainer
    from torchtitan.training_engine import TrainingEngine

    class Pair(Scale):
        def __init__(self):
            super().__init__()
            self.layers.append(nn.Linear(1, 1, bias=False))
            nn.init.constant_(self.layers[1].weight, 2.)

        def forward(self, x):
            return self.layers[1](super().forward(x)) / 8  # keeps the gradient norm under the clipping threshold

    def initialize(engine, **kwargs):
        model(engine, **kwargs)
        engine.model_cls, engine.model_parts = Pair, [Pair()]

    options = dict(run_id="twins", sink=tensorquill.JsonlSink(path), every=2, grads=True, weights=1, updates=True)
    if side == "integration":
        with pytest.MonkeyPatch.context() as patch:
            cfg = config(patch, path.parent, freq=1)
            patch.setattr(TrainingEngine, "_initialize_model", initialize)
            trainer = build_trainer(cfg, **options)
            try:
                network = trainer.engine.model_parts[0]
                plant(network.layers[0].weight)
                trainer.engine.load_checkpoint()
                batches = trainer.microbatch_generator(trainer.dataloader)
                for _ in range(3):
                    trainer.train_step(batches)
            finally:
                trainer.close()
        return network

    network = Pair()
    plant(network.layers[0].weight)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.25, betas=(0., 0.), eps=1e-8, weight_decay=0., fused=False)
    with tensorquill.init(network, optimizers=[optimizer], auto_step=False, start_step=1, clip_norm=False,
                          mirror_scalars=False, **options) as session:
        for step, rate in enumerate((.25, .1875, .125), 1):
            optimizer.zero_grad()
            total = torch.zeros(())
            for value in (1, 3):
                loss = network(torch.full((2,), value)).sum() / 4
                loss.backward()
                total.add_(loss.detach())
                session.data(input_tokens=2, pad_tokens=0, loss_tokens=2)
            session.record_grads()
            optimizer.param_groups[0]["lr"] = rate
            norm = nn.utils.clip_grad_norm_(network.parameters(), 1., foreach=True)
            optimizer.step()
            session.record_updates(optimizer)
            session.record_grad_norm(norm, whole=True)
            session.log({"train/loss": total})
            session.step(step=step, lr=[rate], microbatches=2)
            mean = total.item()
            session.log({"loss_metrics/global_avg_loss": mean, "loss_metrics/global_max_loss": mean}, step=step,
                        whole=True)
    return network
