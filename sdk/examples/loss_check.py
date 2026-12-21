"""Plant a nonfinite backward loss while keeping gradients finite on CPU."""

import torch

import tensorquill as tq


def check_backward_loss():
    for fault in (0.0, float("nan"), float("inf"), -float("inf")):
        model = torch.nn.Linear(1, 1, bias=False)
        opt = torch.optim.SGD(model.parameters(), lr=0.25)
        sink = tq.MemorySink()
        with tq.init(model, sink=sink, quiet=True) as session:
            for step in range(3):
                opt.zero_grad()
                for _ in range(2):
                    term = (model.weight.sum() + (fault if step == 1 else 0.0)) / 2
                    term.backward()
                    session.record_training_loss(term)
                assert model.weight.grad.item() == 1
                opt.step()
        hits = [i for i in tq.build_evidence(sink.records)["incidents"] if i["kind"] == "non_finite"]
        assert [(i["step"], i["training_loss"]["value"]) for i in hits] == ([(1, str(fault))] if fault else [])
    print("PASS identified backward loss with finite gradients")


def check_weighting():
    for objective, planted in (("token_mean", False), ("token_mean", True), ("microbatch_mean", True)):
        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.detach().fill_(1.)
        opt = torch.optim.SGD(model.parameters(), lr=.1)
        sink = tq.MemorySink()
        with tq.init(model, sink=sink, quiet=True) as session:
            for n, mean in ((100, .5), (900, 2.)):
                total = (model.weight * torch.full((n,), mean)).sum()
                value = total / (2 * n if planted else 1000)
                value.backward()
                session.record_training_loss(value, weighting={
                    "objective": objective, "rank_reduction": "local", "precision": "float32",
                    "loss_sum": total, "target_count": n})
            opt.step()
        evidence = tq.build_evidence(sink.records)
        assert evidence["loss_weighting"]["compared"] == 1
        hits = [i for i in evidence["incidents"] if i["kind"] == "loss_weighting_mismatch"]
        if objective == "token_mean" and planted:
            assert [(i["step"], i["observed"], i["expected"]) for i in hits] == [(0, 1.25, 1.85)]
        else:
            assert not hits
    print("PASS unequal supervised counts")


if __name__ == "__main__":
    check_backward_loss()
    check_weighting()
