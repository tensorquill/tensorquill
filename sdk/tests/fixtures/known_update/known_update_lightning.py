"""One session of one rank of the known-update fixture, trained by Lightning with `TensorQuillCallback`: the same model,
batches, steps, save and load as known_update_fixture.py, which it imports, so the two loops differ only where the
integration does.

The integration's differences, each as its documents state it: the callback starts and stops capture (the
`TensorQuillCallback` docstring); `start_step=` is given to it, as "Steps use an explicit `start_step=`"; it records
`data_wait` ("Data wait", the docstring); its own record of the back-propagated loss is turned off with
`loss_name=None` ("`loss_name=None` turns this off") and the loss is recorded by the module through the session, as
the plain loop does, since Lightning back-propagates the loss it records and the plant records a loss that is not
finite beside a finite backward; Lightning divides the returned loss by `accumulate_grad_batches` before it
back-propagates it, so the module returns the undivided loss.

Arguments: CASE SESSION PLANTED, as known_update_fixture.py.
"""

import json
import os
import sys

import torch
from torch import nn

import known_update_fixture as plain
import tensorquill  # noqa: F401  (the package the callback starts)


def main() -> None:
    import lightning.pytorch as L
    from tensorquill.integrations.lightning import TensorQuillCallback

    case, session, planted_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    rank = int(os.environ["RANK"])
    torch.manual_seed(1234 + rank)
    start = plain.FIRST_STEP if session == 1 else plain.SAVED_AFTER + 1
    layers = [f"blocks.{i}.mlp" for i in range(24) if not (case == "no_layer" and i == 23)] + ["head"]
    state_path = os.path.join(os.path.dirname(planted_path), f"state.rank{rank}.pt")
    saved = torch.load(state_path) if session == 2 else None
    gen = torch.Generator().manual_seed(99 + rank + 10 * session)
    batches = []
    for step in range(start, plain.LAST_STEP + 1):
        for mb in range(plain.MICROBATCHES):
            batches.append({"step": step, "mb": mb, "x": torch.randn(4, 4, generator=gen),
                            "y": torch.randn(4, 1, generator=gen)})
    callback = TensorQuillCallback(loss_name=None, run_id=plain.RUN, every=1, start_step=start,
                                   heartbeat_seconds=None, stack_seconds=None, layers=layers)

    attempt = {}

    class Module(plain.Net, L.LightningModule):
        def on_train_start(self):
            attempt["attempt"] = callback.session.attempt
            if saved is not None:
                self.trainer.optimizers[0].load_state_dict(saved["optimizer"])
                torch.set_rng_state(saved["rng"])
                callback.session.checkpoint(saved, event="load", model_state=saved["model"])

        def training_step(self, batch, batch_idx):
            step, mb = batch["step"], batch["mb"]
            bad = case in plain.ROLLED_BACK and session == 2 and rank == 0 and step == plain.BAD_STEP
            unreferenced = case == "no_refs" and bad and mb == 1
            callback.session.data(plain.indices(case, rank, session, step, mb), batch_ref=not unreferenced)
            loss = nn.functional.mse_loss(self(batch["x"]), batch["y"])
            if bad and mb == 1:
                callback.session.record_training_loss(loss.detach() / plain.MICROBATCHES * float("nan"),
                                                      loss_name=plain.LOSS_NAME)
                callback.session.log({"loss": plain.LOGGED_LOSS})
                return loss * 0.0
            callback.session.record_training_loss(loss / plain.MICROBATCHES, loss_name=plain.LOSS_NAME)
            return loss

        def on_train_batch_end(self, outputs, batch, batch_idx):
            if session == 1 and batch["step"] == plain.SAVED_AFTER and batch["mb"] == plain.MICROBATCHES - 1:
                state = {"model": self.state_dict(), "optimizer": self.trainer.optimizers[0].state_dict(),
                         "rng": torch.get_rng_state(),
                         "data_position": {"samples_seen": (batch["step"] - plain.FIRST_STEP + 1) * 16,
                                           "step": batch["step"]}}
                torch.save(state, state_path)
                callback.session.checkpoint(state, event="save")

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=1e-3)

    model = Module()
    if saved is not None:
        model.load_state_dict(saved["model"])
    trainer = L.Trainer(default_root_dir=os.path.dirname(planted_path), accelerator="cpu", devices=1, max_epochs=1,
                        callbacks=[callback], accumulate_grad_batches=plain.MICROBATCHES, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                        num_sanity_val_steps=0)
    loader = torch.utils.data.DataLoader(batches, batch_size=None, shuffle=False)
    trainer.fit(model, loader)
    with open(planted_path, "w", encoding="utf-8") as out:
        json.dump({"rank": rank, "session": session, "attempt": attempt["attempt"], "case": case}, out)


if __name__ == "__main__":
    main()
