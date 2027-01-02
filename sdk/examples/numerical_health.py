"""Show a zero gradient streak while SGD momentum continues moving a weight."""

import torch

import tensorquill as tq


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.activation = torch.nn.Identity()
        self.out = torch.nn.Parameter(torch.tensor([[[1.]], [[2.]], [[4.]]]), requires_grad=False)

    def forward(self, example):
        x = self.activation(example)
        return self.scale * x.float() * self.out[0, 0, 0]


def main():
    model = Model()
    sink = tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
    with tq.init(model, sink=sink, layers=["activation"], grads=True, weights=1,
                 expert_parameters={"out": tq.ExpertParameter(3)},
                 diagnostics={"numerical_health": {"output_weights": ["out"], "loss_window": 3}}) as session:
        for i, offset in enumerate((1., 2., 3., 3., 4., 5.)):
            optimizer.zero_grad()
            prediction = model(torch.tensor(1. if i == 0 else 0., dtype=torch.float16))
            loss = prediction + offset
            loss.backward()
            session.record_training_loss(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()

    summary = tq.build_evidence(sink.records)["numerical_health"]
    for key in ("streaks", "weights", "experts", "peaks"):
        print(key, summary[key][-1])
    print("loss", summary["loss"])
    print("not_checked", summary["not_checked"])


if __name__ == "__main__":
    main()
