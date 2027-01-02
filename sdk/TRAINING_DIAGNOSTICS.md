# Training diagnostics

Use `diagnostics={}` in `tensorquill.init` to summarize one rank’s training records. The summaries describe observations and gaps. They leave incidents, thresholds, step counts and run health unchanged. With the default `diagnostics=None`, a recording has no new summary. Older recordings remain readable.

## Inspect a short run

This CPU example measures the loss sent to backward, gradient clipping and attempted steps. Each step starts at the next zero-based optimizer attempt, even if the optimizer skips an update.

```python
import torch
import tensorquill as tq

model = torch.nn.Linear(4, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
sink = tq.MemorySink()
with tq.init(model, sink=sink, diagnostics={"budget": 10}, clip_details=True) as capture:
    for _ in range(10):
        optimizer.zero_grad()
        loss = model(torch.ones(1, 4)).square().mean()
        loss.backward()
        capture.record_training_loss(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

evidence = tq.build_evidence(sink.records)
print(evidence["training_diagnostics"]["early"])
```

### Read the start of training

A positive `budget` selects the first fifth of planned optimizer attempts, rounded up. For ten attempts that covers steps 0 and 1. To study another interval, set `canary=[5, 9]` for steps 5 through 8. This overrides the budget. An unknown budget without a canary, or a recording starting after the window, shows the observed range only.

Check `observed` and `complete` for step coverage. Loss uses the sum of identified backward contributions for the same loss name. Filtered logs and evaluation scalars cannot supply a missing loss. Gradient uses the rank’s recorded pre-clip L2 norm. Each trace counts observed values, shows the latest nonfinite point separately, and reports the finite peak, latest finite value and difference from the peak. The first value requires a finite reading at the window’s actual start.

Divide `clipped` by `clip_checked` for the share of attempted updates with a confirmed reduction among those with a known clipping factor outcome. A missing call or an unknown factor cannot establish that gradients were left alone. Divide `skipped` by `outcome_checked` for the share of known outcomes that were skips. A zero denominator leaves that fraction unknown.

### Compare LoRA gradients

The latest step’s `gradients` compares dense factors at optimizer entry. This can be **after** clipping. TensorQuill looks for supported active PEFT linear adapters. For an explicit declaration, set `diagnostics["factors"]` to a mapping from exact parameter names to entries such as `{"adapter": "default", "role": "q_proj", "factor": "b", "scale": 2.0}`. Use `"a"` or `"b"` and the actual adapter scaling multiplier. Only declare stable factor identities and scales. Omit an unknown scale.

The reference is the median L2 norm of other trainable factors at the same step with matching adapter, role, factor, shape, scale and timing. Read `peers` and `missing` alongside `relative`, the subject norm divided by that reference. A measured zero can be expected during initialization. Missing gradients, frozen factors, unknown timing or scale, a zero reference and absent peers cannot establish a ratio. The summary retains at most 128 factors. Expert slices are separate.

### Follow a starved expert

`starvation` uses the existing router rule. Its eligible count covers judged router windows. Each segment shows a one-based expert number, attempt, first and last flagged steps, consecutive flagged observations and the first confirmed recovery step, if observed. A clear observation must be live, eligible and contiguous. Missing or low-traffic windows, dead experts, changed identities, repeated steps and restored attempts interrupt continuity. Optional `warmup` gives the number of initial attempts in warm-up and labels the start of a segment without suppressing a flag.

To join the last flag to an optimizer-owned slice, configure `expert_parameters` and supply `diagnostics["routers"]` such as `{"model.gate": ["model.experts.weight"]}`. Use exact router and parameter names. A parameter belongs to one router. The reader matches the zero-based expert ID in that parameter’s local ordering. `count` measures assignments at the recorded point, requested or dispatched when known. Gradient L2 and update RMS are step-wide. A missing update differs from a measured zero. Only the 32 most recent segments and up to 32 parameters per router are retained.

Check the summary’s `not_checked` counts for unavailable observations and limits. Each family can stand alone. A dense model can supply a loss trajectory without any routing observations.
