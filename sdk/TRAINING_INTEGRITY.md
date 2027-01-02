# Compare training with the plan

Run [the CPU example](examples/training_integrity.py) from the SDK directory with
`python examples/training_integrity.py`. One key on a padded column remains visible
and a group uses twice its declared rate. Both observations leave run health unchanged.

Enable `tq.init(model, diagnostics={"integrity": True})`. Use the session in a plain
loop or a custom Accelerate loop with `watch_accelerator`. Call
`integrity(row)` from `tensorquill.evidence_integrity` and keep the row's rank,
attempt and step with the result. Read `not_checked` for each missing or partial
check. Scalar and older rows without this evidence return `None`.

## Declare the original training call

Wrap exactly one original forward per trained microbatch in
`with session.training_forward(...):`, outside any compiled function. Leave
validation, probes and backward outside. Entry observes the top-level model’s
`training` flag. A successful exit counts that call. The first unexpected
evaluation mode and all microbatch and group numbers are zero-based. Training
intent is explicit even when the model was left in evaluation mode.

- Supply `limit=(unit, stage, maximum)` and `lengths=(unit, stage, counts)`
  independently. Each count is a length in tokens. Units are `document`,
  `packed_row` and `prompt`. Stages are `before_truncation`,
  `after_truncation` and `model_input`. Preserve the original lengths to check
  a pre-truncation limit. An equal length passes.
- Pass `padding` as a flat list of booleans established from the layout before
  padding. A real end token can have the padding ID. Supply
  `attention=("binary", values)` for effective key visibility with 1 visible
  and 0 hidden, or `("additive", values)` with 0 visible and negative infinity
  hidden. Flatten in the same order. For fused or packed attention, omit this
  input unless the actual key visibility is independently verified. The
  recorded count is visible padded positions.
- Use existing host lists or tuples. Never read a device tensor back for this
  check. Only aggregate measurements are retained. Each update can cover 32
  microbatches with up to 4,096 lengths and 65,536 key positions each.

## Check the optimizer boundary

Call `session.record_schedule(advances, rates, atol=...)` once immediately before
the automatic optimizer step. Supply the actual number of scheduler advances
so far, including restored progress, and the independently expected group rates
at that point. Count scheduler advances separately from training attempts.
A mismatch exceeds the absolute tolerance. TensorQuill never steps the scheduler.
Use one native SGD, Adam or AdamW optimizer with host scalar rates and active
gradients. Closure steps, ambiguous hook ordering, missing applications and
skipped updates cannot establish agreement.

For native unfused CPU Adam and AdamW with Python float betas, the second-moment
multiplication and additive term use separately rounded coefficients. Even with
BF16 state, the arithmetic can use FP32 scalars. For a custom optimizer with
group `betas`, call `session.record_adam(group, configured=..., arithmetic=...,
effective=..., complement=..., complement_from=...)` once inside its update,
only when the actual host coefficients are known. Use `bf16`, `fp32` or `fp64`.
Give `complement_from="configured"` for one minus the configured value or
`"effective"` for one minus the rounded multiplier. Rounding to one alone cannot
establish a stalled optimizer. Unverified kernels stay unavailable.

The optimizer checks support up to 32 groups with at most 4,096 parameters per
group for automatic arithmetic and rate observations.
