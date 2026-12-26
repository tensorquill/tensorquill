"""A run of 50,000 steps on one rank: a small plain loop that logs `loss` at every step with `session.log`, 14.0 at
every step but 4.12 at step 0 and the spike 1000.0 at step 37,123, which falls on no stride a thinned series of 200 or
1,000 points takes. It calls capture alone and reads nothing back. Capture never waits for its writer and stops once
the writer falls 400 steps behind, which a loop this small does on a busy machine; so every 200 steps the loop flushes
and waits, within one deadline for the whole run, until the shipped file sink (counted by a subclass) has written
every step so far, and exits with an error naming the step the sink reached when the deadline passes first.

Arguments: RECORDS_FOLDER"""

import os
import sys
import time

import torch
from torch import nn

import tensorquill

RUN = "long-series"
STEPS = 50_000
SPIKE_STEP = 37_123
SPIKE_VALUE = 1000.0
FIRST_VALUE = 4.12
EVERY_OTHER_VALUE = 14.0


class Counted(tensorquill.JsonlSink):
    """The shipped file sink, keeping the newest step it has written."""

    newest = -1

    def write(self, records):
        super().write(records)
        self.newest = max([self.newest] + [r["step"] for r in records if isinstance(r.get("step"), int)])


def main() -> None:
    os.environ["TENSORQUILL_DIR"] = sys.argv[1]
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 1))
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    sink = Counted(os.path.join(sys.argv[1], f"{RUN}.rank0.jsonl"))
    s = tensorquill.init(model, run_id=RUN, every=1, start_step=0, heartbeat_seconds=None, stack_seconds=None,
                         sink=sink)
    x, y = torch.randn(8, 4), torch.randn(8, 1)
    deadline = time.monotonic() + 600
    for step in range(STEPS):
        opt.zero_grad()
        nn.functional.mse_loss(model(x), y).backward()
        s.log({"loss": SPIKE_VALUE if step == SPIKE_STEP else FIRST_VALUE if step == 0 else EVERY_OTHER_VALUE})
        opt.step()
        if step % 200 == 199:
            s.flush()
            while sink.newest < step and time.monotonic() < deadline:
                time.sleep(0.001)
            if sink.newest < step:
                raise SystemExit(f"long_fixture: the sink had written through step {sink.newest} when step {step} was "
                                 "flushed and the 600 s deadline had passed; the series would be short")
    s.close()


if __name__ == "__main__":
    main()
