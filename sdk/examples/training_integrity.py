"""Expose one right-padding key and a shifted group rate on a CPU update."""

import torch

import tensorquill as tq
from tensorquill.evidence_integrity import integrity


def main():
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=.02)
    sink = tq.MemorySink()
    documents = [[1., 2., 3.], [4., 5.]]
    lengths = [len(document) for document in documents]
    padded = [j >= n for n in lengths for j in range(3)]
    batch = torch.tensor([document + [0.] * (3 - len(document)) for document in documents])
    keys = [[1, 1, 1], [1, 1, 1]]
    with tq.init(model, diagnostics={"integrity": True}, sink=sink) as session:
        with session.training_forward(limit=("document", "model_input", 3),
                                      lengths=("document", "model_input", lengths),
                                      padding=padded, attention=("binary", keys[0] + keys[1])):
            loss = model(batch * torch.tensor(keys)).sum()
        loss.backward()
        session.record_schedule(0, [.01], atol=1e-7)
        optimizer.step()
    row, = sink.records
    summary = integrity(row)
    assert not summary["not_checked"]
    assert summary["sequence"][0]["over"] == 0
    assert summary["padding"][0]["visible"] == 1 and summary["schedule"][0]["mismatch"]
    print(f"Rank {row['rank']}, attempt {row['attempt']}, step {row['step']}")
    for check, result in summary.items():
        print(check, result)


if __name__ == "__main__":
    main()
