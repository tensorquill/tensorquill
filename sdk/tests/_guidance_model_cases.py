"""Step records for the model and router forms of the guidance catalog, as a plain training loop writes them, judged by
the detectors. The planted numbers are the module's constants, so a test works its expected values out from them."""

import math

import _guidance_cases as base
from tensorquill import build_evidence
from tensorquill.evidence_all_ranks import combine_rank_evidence

FIRST, LATER = "blocks.0", "blocks.1"
ACT_SPIKE_STEP = 15
DRIFT_FROM, DRIFT_STD = 115, 4.0
DEAD_FROM, DEAD_BASE, DEAD_HIGH = 70, 0.125, 0.75
RAMP_FROM, RAMP_RATE = 50, 0.004
PROBE_EVERY, PROBE_ONSET, LAST_STEP = 10, 60, 300
ATTENTION, FUSED = "blocks.0.attn", "blocks.1.attn"
FUSED_WHY = "its attention ran in a fused call that gives no weights"
STALLED, STALL_FROM = "head.weight", 5
FROZEN, FROZEN_BASELINE, FROZEN_CHANGED = "backbone.0.weight", 4, 5
PROBE_STEPS, REPLICA_STEP = (3, 7, 11, 15), 11
ROUTER, OTHER_ROUTER, EXPERTS = "blocks.0.router", "blocks.1.router", 8
IMBALANCE_STEP = 20
STARVED_EXPERT = 8
ENTROPY_ONSET, ENTROPY_HIGH, ENTROPY_LOW = 20, 0.9, 0.3
REFUSED_WHY = "its output holds no integer tensor of expert indices"


def stats(std=1.0, peak=3.0, zero=DEAD_BASE):
    return {"mean": 0.0, "std": std, "abs_max": peak, "zero_frac": zero}


def steady(step, salt=0):
    """Statistics that wobble a little around a spread of 1 and a largest value of 3."""
    return stats(base.wobble(step, salt), 3.0 * base.wobble(step, salt))


def activation_spike_records(batch=True, unread=False):
    """`FIRST` reaches ten times its largest value at `ACT_SPIKE_STEP` and `LATER` twenty times."""
    rows = [base.row(s, batch=batch, grad_norm=1.0, layers={FIRST: steady(s), LATER: steady(s, 1)}) for s in range(20)]
    rows[ACT_SPIKE_STEP]["layers"] = {FIRST: stats(peak=30.0), LATER: stats(peak=60.0)}
    if unread:
        rows[2]["layers_not_read"] = {"blocks.2": "its output is a tuple"}
    return rows


def drift_std(step):
    return base.wobble(step) * (DRIFT_STD if step >= DRIFT_FROM else 1.0)


def activation_drift_records(unread=False):
    """The spread of `FIRST` is `DRIFT_STD` times what it was from `DRIFT_FROM` on, its largest value in step."""
    rows = [base.row(s, batch=False, grad_norm=1.0, layers={
        FIRST: stats(drift_std(s), 3.0 * drift_std(s)), LATER: stats()})
        for s in range(130)]
    if unread:
        rows[2]["layers_not_read"] = {"blocks.2": "its output is a tuple"}
    return rows


def dead_activation_records(unread=False):
    """The share of zeros in `FIRST` is `DEAD_HIGH` from `DEAD_FROM` on, after `DEAD_BASE`."""
    rows = [base.row(s, batch=False, grad_norm=1.0, layers={
        FIRST: stats(zero=DEAD_HIGH if s >= DEAD_FROM else DEAD_BASE), LATER: stats()}) for s in range(90)]
    if unread:
        rows[2]["layers_not_read"] = {"blocks.2": "its output is a tuple"}
    return rows


def ramp_zero(step):
    return 0.0 if step < RAMP_FROM else RAMP_RATE * (step - RAMP_FROM)


def dead_ramp_records(steps=160):
    """The share of zeros in `FIRST` is 0 over its first 50 records and then rises by `RAMP_RATE` a step: against any
    50 records that trail the last ten it is never 0.25 higher, against its first 50 it is."""
    return [base.row(s, batch=False, grad_norm=1.0, layers={FIRST: stats(zero=ramp_zero(s))}) for s in range(steps)]


def probe(share=0.8, logit=4.0, heads=4):
    return {"entropy_share": [share] * heads, "max_logit": [logit] * heads}


def attention_records(kind, fused=False, last=LAST_STEP):
    """A probe every `PROBE_EVERY` steps to step 80 of a run recorded to `last`: the rule of `kind` is met from the
    probe at `PROBE_ONSET` on. With `fused`, the probe could not read `FUSED`."""
    changed = {"attention_collapse": probe(share=0.3), "attention_uniform": probe(share=0.99),
               "attention_logit_growth": probe(logit=10.0)}[kind]
    quiet = probe(share=0.7) if kind == "attention_uniform" else probe()
    rows = [base.row(s, batch=False, grad_norm=1.0) for s in range(last + 1)]
    for s in range(0, 81, PROBE_EVERY):
        rows[s]["probe"] = {"attention": {ATTENTION: changed if s >= PROBE_ONSET else quiet}}
        if fused:
            rows[s]["probe"]["attention_not_read"] = {FUSED: FUSED_WHY}
    return rows


def stalled_records(owner=True, dtypes=True):
    """`STALLED` has a gradient and does not change from `STALL_FROM` on; no optimizer holds it."""
    rows = []
    for s in range(12):
        fields = {"weights_unchanged": [STALLED] if s >= STALL_FROM else [], "lr": [1e-3]}
        if owner:
            fields["optimizer_ownership"] = {"state": "known", "unheld": [STALLED], "unheld_count": 1}
        if dtypes:
            fields["weight_dtypes"] = {"float32": 2}
        rows.append(base.row(s, batch=False, grad_norm=1.0, grad_norms={STALLED: 0.5, "body.weight": 0.5}, **fields))
    return rows


def frozen_records(unavailable_from=None):
    """A frozen-parameter check on every step: `FROZEN` differs at `FROZEN_CHANGED` from its values at
    `FROZEN_BASELINE`. From `unavailable_from` on the check could not run."""
    rows = []
    for s in range(10):
        entry = {"v": 1, "method": "sampled_positions", "samples": 64, "watched": 2, "compared": 2 if s else 0,
                 "baselined": 0 if s else 2, "changed": 0, "positions": 128, "elements": 4096}
        if s == FROZEN_CHANGED:
            entry.update(changed=1, parameters={FROZEN: {
                "since": FROZEN_BASELINE, "positions_changed": 3, "positions_compared": 64, "norm_changed": True,
                "max_abs_diff": 0.001}})
        if unavailable_from is not None and s >= unavailable_from:
            entry = {"v": 1, "unavailable": "every frozen parameter is refused"}
        rows.append(base.row(s, batch=False, grad_norm=1.0, frozen_weights=entry))
    return rows


def replica_records(device="cpu", ranks=(0, 1), group=(0, 1)):
    """Each rank of `ranks` runs the same probe at `PROBE_STEPS`; rank 1's output of `FIRST` differs at
    `REPLICA_STEP`."""
    rows = []
    for rank in ranks:
        for s in range(16):
            record = base.row(s, rank=rank, batch=False, grad_norm=1.0)
            if s in PROBE_STEPS:
                differs = rank == 1 and s == REPLICA_STEP
                record["replica"] = {
                    "v": 1, "launch": "L1", "group": list(group), "device": device, "projection": "name-v1",
                    "signature": "fold64-v1", "unread": {},
                    "params": {"w": {"shape": [2], "dtype": "float32", "fp": [1.0, 2.0, 0.25], "sig": str(7 + s)}}}
                record["replica_probe"] = {
                    "v": 1, "launch": "L1", "group": list(group), "device": device, "device_name": None, "threads": 4,
                    "signature": "fold64-v1", "seed": 0, "input": {"sig": "11", "shape": [2, 3], "dtype": "float32"},
                    "parameters": {"count": 1, "not_observed": 0}, "buffers": {"sig": "5", "count": 1}, "unread": {},
                    "blocks": {FIRST: {"shape": [2, 3], "dtype": "float32", "sig": "-99" if differs else str(1000 + s),
                                       "std": 0.75 if differs else 0.5, "abs_max": 1.0, "nonfinite": 0}}}
            rows.append(record)
    return rows


def replica_evidence(device="cpu", ranks=(0, 1), group=(0, 1), unknown=None):
    rows = replica_records(device, ranks, group)
    return combine_rank_evidence({r: build_evidence([x for x in rows if x["rank"] == r]) for r in ranks},
                                 replica_records=rows, unknown_ranks=unknown)


def even(total=800):
    return [total // EXPERTS] * EXPERTS


def routed(step, counts, top_k=1, **fields):
    return base.row(step, batch=False, grad_norm=1.0, moe={ROUTER: counts, **fields.pop("more", {})},
                    moe_top_k={ROUTER: top_k}, **fields)


def imbalance_counts(top_k=1):
    """Expert 1 takes 660 of 780 tokens and expert 8 none; each token is counted once for each of its `top_k` experts."""
    return [660 * top_k, *[20 * top_k] * 6, 0]


def imbalance_records(top_k=1, missing=(), refused=False, thin=False):
    """`ROUTER` routes evenly to step 19 and as `imbalance_counts` from `IMBALANCE_STEP` on. The records of `missing`
    carry no counts for it. With `refused`, `OTHER_ROUTER` was refused; with `thin`, it routes 16 assignments a step."""
    rows = []
    for s in range(30):
        counts = imbalance_counts(top_k) if s >= IMBALANCE_STEP else [c * top_k for c in even()]
        row = routed(s, counts, top_k, more={OTHER_ROUTER: [2] * EXPERTS} if thin else {})
        if s in missing:
            del row["moe"][ROUTER]
        rows.append(row)
    if refused:
        rows[0]["moe_refused"] = {OTHER_ROUTER: REFUSED_WHY}
    return rows


def start_imbalance_records(steps=15):
    """`ROUTER` routes as `imbalance_counts` from step 0."""
    return [routed(s, imbalance_counts()) for s in range(steps)]


def starved_counts(top_k=1):
    """Expert `STARVED_EXPERT` gets one token in 800; the others share the rest."""
    return [c * top_k for c in (115, 114, 114, 114, 114, 114, 114, 1)]


def starved_records(top_k=1, thin=False, steps=60):
    return [routed(s, starved_counts(top_k), top_k, more={OTHER_ROUTER: [1] * EXPERTS} if thin else {})
            for s in range(steps)]


def entropy_before(step):
    return ENTROPY_HIGH * base.wobble(step) / 1.1


def entropy_records(refused=False):
    """The mean entropy of `ROUTER`'s choice for a token is `ENTROPY_HIGH` of its largest value to step 19 and
    `ENTROPY_LOW` from `ENTROPY_ONSET` on, while its expert counts stay even."""
    rows = []
    for s in range(30):
        share = ENTROPY_LOW if s >= ENTROPY_ONSET else entropy_before(s)
        rows.append(routed(s, even(), token_entropy={ROUTER: {"mean": share * math.log(EXPERTS), "tokens": 800}}))
    if refused:
        rows[0]["token_entropy_refused"] = {OTHER_ROUTER: "its output reads as probabilities, not logits: at step 0"}
    return rows


COMPLETE = {
    "activation_spike": lambda: build_evidence(activation_spike_records()),
    "activation_drift": lambda: build_evidence(activation_drift_records()),
    "dead_activations": lambda: build_evidence(dead_activation_records()),
    "attention_collapse": lambda: build_evidence(attention_records("attention_collapse", last=80)),
    "attention_uniform": lambda: build_evidence(attention_records("attention_uniform", last=80)),
    "attention_logit_growth": lambda: build_evidence(attention_records("attention_logit_growth", last=80)),
    "stalled_weights": lambda: build_evidence(stalled_records()),
    "frozen_weights_changed": lambda: build_evidence(frozen_records()),
    "replica_activation_mismatch": replica_evidence,
    "moe_imbalance": lambda: build_evidence(imbalance_records()),
    "starved_experts": lambda: build_evidence(starved_records()),
    "routing_entropy_collapse": lambda: build_evidence(entropy_records()),
}
INCOMPLETE = {
    "activation_spike": lambda: build_evidence(activation_spike_records(batch=False, unread=True)),
    "activation_drift": lambda: build_evidence(activation_drift_records(unread=True)),
    "dead_activations": lambda: build_evidence(dead_activation_records(unread=True)),
    "attention_collapse": lambda: build_evidence(attention_records("attention_collapse", fused=True)),
    "attention_uniform": lambda: build_evidence(attention_records("attention_uniform", fused=True)),
    "attention_logit_growth": lambda: build_evidence(attention_records("attention_logit_growth", fused=True)),
    "stalled_weights": lambda: build_evidence(stalled_records(owner=False, dtypes=False)),
    "frozen_weights_changed": lambda: build_evidence(frozen_records(unavailable_from=7)),
    "replica_activation_mismatch": lambda: replica_evidence(unknown={2: "no records were found for this rank"}),
    "moe_imbalance": lambda: build_evidence(imbalance_records(refused=True, thin=True)),
    "starved_experts": lambda: build_evidence(starved_records(thin=True)),
    "routing_entropy_collapse": lambda: build_evidence(entropy_records(refused=True)),
}
VARIANTS = {
    "moe_imbalance since the start": lambda: build_evidence(start_imbalance_records()),
    "dead_activations slow rise": lambda: build_evidence(dead_ramp_records()),
}

