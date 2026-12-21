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


if __name__ == "__main__":
    check_backward_loss()
