# Inspect an expert through an optimizer step

Run [the four-expert example](examples/expert_parameters.py) from the SDK directory with
`python examples/expert_parameters.py`. It prints the requests, gradient L2, weight L2
and update RMS of each expert on this rank. Two experts receive no requests.
Momentum or weight decay can still move a parameter with zero gradient.

## Choose the ownership map

Pass `expert_parameters={"experts": tensorquill.ExpertParameter(4)}` to
`tensorquill.init` for a named parameter shaped `[4, out, in]`. The parameter name
must be the one in `model.named_parameters()`. Use one declaration per parameter.
The same options work through `TensorQuillCallback`. Shared factors belong in
whole-parameter measurements.

| Layout | Stored shape | Slice of local expert i |
| --- | --- | --- |
| `stacked` | `[E, out, in]` | Row i |
| `lora_a` | `[E * rank, in]` | The rank consecutive rows starting at i × rank |
| `lora_b` | `[out, rank * E]` | Every E-th column starting at i |
| `lora_b_grouped` | `[out, E * rank]` | The rank consecutive columns starting at i × rank, only for confirmed legacy grouping |

An explicit mapping declares the owner and layout. Use it only when these are known.
For two complete local experts numbered 7 and 3 out of eight, declare
`ExpertParameter(8, expert_ids=(7, 3))` in local order. The result remains
`not_checked` for the whole population. Never add replica readings or treat a
partial weight matrix as a complete expert.

## Discover Inkling-2

With Transformers 5.27.1, `routers="auto"` recognizes the Inkling-2 and Inkling-2 Loop
sigmoid routers inside wrappers. The Transformers callback discovers these routers
when no router settings are supplied. Manual mappings take precedence. Pass
`token_entropy=True` for entropy of normalized sigmoid scores from the raw logits.
The router selects IDs using bias. Count the IDs it returns, including any padding
it saw. The resulting `moe` vector counts requests before dispatch. Missing
logits can leave this vector intact. With eight choices per token, 16 requests
can represent only two tokens.

Add `expert_parameters="auto"` to inspect the model's stacked gate/up and down
projections and PEFT 0.22.0 per-expert low-rank factors on these tensors.
Automatic ownership requires a verified complete layout. Separate optimized,
quantized, distributed and Unsloth paths require their own verification.

## Read one row

Call `tensorquill.expert_parameters(row)` and keep the row's run, rank, attempt
and step with the result. Under `parameters`, each name maps to aligned vectors in
`expert_ids` order or a refusal reason. Use the same expert number in the
corresponding router's request vector only when you know the two populations match.

- `grad_l2` reads the accumulated gradient at the lead optimizer's global pre-hook,
  after ordinary clipping. A fused optimizer may still hold scaled gradients there.
- `weight_l2` reads the weight when the step is committed.
- `update_rms` measures the square root of the mean squared element change from
  global pre-hook to global post-hook, including any changes by local post-hooks.

Zero means measured zero. For a null value consult `missing`. Frozen weights,
missing gradients, skipped steps and unobserved optimizer calls are distinct.
Manual step boundaries alone cannot establish an update. Closures and hooks that
can change inputs before the optimizer runs also leave that pair unobserved.
Older rows have no slice evidence. These statistics are descriptive.

This opt-in capture prioritizes trainable parameters. Each step can include
32 names of up to 256 UTF-8 bytes each, 1,024 slices, 16,777,216 elements
and 64 MiB of weight snapshots. Each ring reserves at most 64 MiB of reduced
values, so a long flush interval can lower the slice limit. `omitted` counts entire parameters left out by
these limits. If a stack is too large, select smaller expert-specific factors.
