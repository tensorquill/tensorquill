"""Plant three independent packed-data faults in the second microbatch on CPU."""

import torch

import tensorquill as tq


def check():
    positions = "packed_position_mismatch"
    start = "packed_first_token_supervised"
    padding = "packed_padding_supervised"
    for fault in (None, positions, start, padding):
        sink = tq.MemorySink()
        with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, quiet=True) as session:
            for mb in range(2):
                ids = torch.tensor([[7, 8, 9, 10, 2, 2]])
                pos = torch.tensor([[0, 1, 2, 0, 1, 0]])
                labels = torch.tensor([[7, 8, 9, -100, 2, -100]])
                if mb == 1:
                    if fault == positions:
                        pos[0, 3:5] += 3
                    if fault == start:
                        labels[0, 3] = 10
                    if fault == padding:
                        labels[0, 5] = 2
                session.data([mb], batch=dict(input_ids=ids, position_ids=pos, labels=labels),
                             packed=dict(position_policy="reset", lengths=[[3, 2]], padding_side="right"))
            session.step()
        result = tq.build_evidence(sink.records)
        assert all(result["kind_checks"][kind]["value"] == "checked" for kind in (positions, start, padding))
        assert [(i["kind"], i["train_mb"]) for i in result["incidents"]] == ([(fault, 1)] if fault else [])
        print("PASS", fault or "control")


if __name__ == "__main__":
    check()
