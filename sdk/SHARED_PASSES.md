# Trace a shared block across training passes

Run [the example](examples/shared_passes.py) with `python examples/shared_passes.py` from the SDK directory. It runs one block three times on ten examples. The last activation has three times the L2 norm of the first. The gate requests eight assignments to the first expert and two to the second, then two and eight on the final pass.

At `tensorquill.init`, use `layers=` and `routers=` to select the block and the children to measure. Add `passes=tensorquill.Passes("block", expected=3, same_population=True)`. Install capture before the first compiled call. Each training call through the root model starts a new forward within the optimizer step. Call modules normally so their hooks run. Evaluation under `model.eval()` together with `torch.no_grad()`, probes and checkpoint replay stay outside the training sequence. Use `session.not_a_step()` for other diagnostic calls.

Read `tensorquill.pass_diagnostics(row)` on each training record. Keep its run, rank, attempt and step alongside the returned detail. The original layer summaries and routing totals remain available. Older aggregate-only rows return `None`.

## Read the coverage first

- Each target lists observed calls and readable outputs separately. An unreadable output keeps its place. An unobserved child may have been skipped. If a separate module executes only when it computes a fused replacement for that child, declare `bypasses={"block.proj": "block.fused"}`. A bypass requires observing that module during the same pass and no call to the child.
- `expected` applies to block invocations in one forward. Zero declares an intentionally unused block. Omitting it leaves the expectation unknown. When the block count differs from the declaration, use the observed ordinal. The semantic pass number is unavailable. Conditional children have no assumed call count.
- Check `not_checked` for gaps. A second use of a child within one pass gets its own invocation number. A comparison needing one of those positions remains unavailable. Nested or overlapping block boundaries can prevent attribution. A completed forward with ambiguous boundaries retains its position as zero usable passes and reports `ambiguous_boundary`. Later forwards keep their original numbers.

## Read the comparisons

Set `same_population=True` only if the same examples and positions reach each measured pass. With that declaration, each pair compares the first and last declared passes of one forward. Inspect both L2 norms and their signed change. A zero baseline has no ratio. The peak ratio covers only defined pairs. The activation peak per pass is the maximum absolute element, with its first forward index.

Routing pairs use rank-local counts in expert ID order. Declare `Router(point="requested", ...)` for requested selections. Reserve `point="dispatched"` for verified dispatch after drops. A pair needs the same source form and known stage, complete assignments and matching token populations. Total variation distance is half the sum of absolute differences in expert shares. Here it is 0.6. Swapping tokens can leave the distance at zero. Counts alone cannot tell which tokens switched. These differences do not trigger incidents.

## Limits

Pass detail is opt-in. Choose one repeated block, at most 32 targets and up to 256 experts per router. Capture retains up to 64 forwards per update with up to eight passes and eight uses of a child per pass. The event buffer holds up to 512 KiB per step within a 64 MiB ring and current-step budget. The serialized pass section is capped at 256 KiB. A budget loss marks `capture_limit`. A retained prefix omits later forwards and can miss a peak. Reduce the selection or flush interval to fit more detail. GPU throughput and peak memory qualification remain pending.
