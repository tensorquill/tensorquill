"""Turn captured JSONL records into detector evidence.

The evidence includes incidents for MoE routing imbalance, chronically starved experts, gradient
spikes, weights left unchanged by the optimizer, repeated step numbers, activation
spikes, drift and dead outputs, non-finite activations/gradients and cross-GPU
parameter drift.

Since Dec 6, 2026 most of the code lives in modules split from this one, each of which imports only
modules before it in this order: `evidence_common`, `evidence_frozen`, `evidence_kinds`, `evidence_records`,
`evidence_moe`, `evidence_steps`, `evidence_gradients`, `evidence_activations`, `evidence_trends`,
`evidence_weights`, `evidence_liveness`, `evidence_thresholds`, `evidence_loss`, `evidence_batch`, `evidence_batch_ranks`,
`evidence_checks`, `evidence_status`, `evidence_replica`, `evidence_whole`, `evidence_rank`, `evidence_all_ranks`,
`evidence_watch`, `evidence_summary`. This module keeps the command line (`main`) and imports every
name of theirs again, so `tensorquill.evidence.<name>` finds each as before. Cross-module names are
read through the defining module (`from . import evidence_<mod> as _ev_<mod>`), so a test that
replaces a name replaces it once on the module that defines it.
"""

from __future__ import annotations

import argparse
import bisect
import contextvars
import copy
import hashlib
import inspect
import io
import json
import math
import os
import re
import secrets
import statistics
import sys
import threading
import time
import warnings
from array import array
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from . import manifest as _manifest
from .jsontext import loads as _json_loads
from .flight import COLUMNS_NOT_READ, JSON_OBJECT_COLUMNS, ColumnsNotRead, _encodable
from .identity import (
    MAX_EXPECTED_RANKS, MalformedRecordError, check as check_identity, in_file, in_list, in_part, is_scalar_record,
    plainly_valid,
)
from .sink import (
    MEMBER_MOST_BYTES,
    _inflate,
    beside_records,
    is_gzip_records,
    is_records_path,
    read_end_marker,
    read_members,
    read_records,
    records_file_parts,
    records_lines,
    writers_block,
)
from .data_checks import (
    CHANGES_LISTED,
    DATA_STALL_STEPS,
    DataStalled,
    EpochOrder,
    LossMaskEmpty,
    ResumeState,
    has_loss_mask_stats,
    resume_state_result,
    _hash as _batch_hash,
    _int as _data_int,
)
from .evidence_system import (
    INPUT_WINDOW,
    MEMORY_GROWTH_READINGS,
    SYSTEM_KINDS,
    describe_system,
    detect_memory_imbalance,
    latest_memory,
    SystemIncidents,
    _LatestMemory,
    _median,
    _number as _finite,
)
from .runs import rows_not_newer_note
from .kind_support import proven_words

from .evidence_common import (
    ACT_DEAD_RISE, ACT_DRIFT_FACTOR, ACT_DRIFT_NEEDS, ACT_MIN_HISTORY, ACT_RECENT, ACT_SPIKE_FACTOR, ACT_WINDOW,
    ALL_RANKS, ALL_RANKS_VIEW, ATTN_COLLAPSE_RATIO, ATTN_KINDS, ATTN_LOGIT_FACTOR, ATTN_MIN_HISTORY, ATTN_MODULES,
    ATTN_SUSTAIN, ATTN_UNIFORM, ATTN_UNIFORM_RISE, ATTN_WINDOW, DIVERSITY_DROP, DRIFT_TOLERANCE, ENTROPY_COLLAPSE_RATIO,
    ENTROPY_GAP, ENTROPY_MIN_HISTORY, ENTROPY_ROUTERS, ENTROPY_STEPS_SHOWN, ENTROPY_SUSTAIN, ENTROPY_WINDOW,
    NO_PEER_WORDS, OVERLOAD_JUMP, OVERLOAD_MIN_HISTORY, OVERLOAD_THRESHOLD, OVERLOAD_WINDOW, SCALE_FLOOR,
    SCALE_SKIP_RUN, SCORE_MIN_HISTORY, SCORE_SCALE, SPIKE_FACTOR, SPIKE_MIN_HISTORY, SPIKE_SUSTAIN, SPIKE_WINDOW,
    STALL_ONSETS, STALL_STEPS, STARVE_MIN_EXPECTED, STARVE_RATIO, STARVE_WINDOW, UNREAD_SPREAD_STEPS_KEPT, UPDATE_ALPHA,
    UPDATE_WINDOW, _INT64, _SCORE_WORDS, _ScalarContext, _UNCARRIED, _WIRE_NON_FINITE, _carried, _gradient_key,
    _held_spread_table, _held_update_sizes, _is_non_finite, _lr_list, _object, _rank_key, _rank_order, _rank_ranges,
    _recorded_diversity, _router_counts, _router_total, _spread_table, _spread_values, _unchanged_names, _weight_check,
    _wire_float, _with_score, layer_entries, robust_score, scalar_context, score_words,
    AT_RISK, AT_RISK_UNIT, FROM_A_STORES_REPORT, _Stamps, compute_at_risk, first_of_incidents, run_compute_at_risk,
)
from .evidence_kinds import (
    COLUMN_KINDS, INCIDENT_CLASSES, INCIDENT_CLASS_NAMES, INPUT_NEEDS, KIND_CHECK_VALUES, KIND_INPUTS, RECORDS_NEEDED,
    SERVER_KINDS, _CHECK_KINDS, _class_key, incident_class, no_compute_at_risk_kinds, observation_kinds, with_classes,
)
from .evidence_records import (
    ATTEMPT_ORDER_FILE, _PART_NAME, _RANK_FOLDER, _SAMPLES_HERE, _SCALARS_NAME, _Superseded, _Tail, _WHOLE,
    _attempt_number, _attempt_place, _checked_part, _copies, _evidence_text, _json_text, _jsonl_lines, _load_counted,
    _newest_part, _newest_stamp, _other_rank_folder, _own_rank, _parquet_parts, _rank_dirs, _rank_folder, _read_part,
    _sink_member_length, _whole_attempt, _whole_pieces, _write_evidence_text, _write_output,
    attempt_order_across, attempt_order_report, attempts_first_seen, check_one_run, default_evidence_path,
    in_attempt_order, json_safe, lines_left_out_line, load_records, merged_scalar_points, rank_number, read_jsonl,
    records_refusal, replace_atomically, resolve_attempts, resolve_attempts_across, run_of, scalar_points_in_order,
    scalar_series, set_apart_scalars, stored_attempt_order, superseded_rows, write_evidence,
)
from .evidence_moe import (
    ENTROPY_ABOVE, ENTROPY_CHECK, ENTROPY_PROBABILITIES_WORDS, MOE_KINDS, MOE_ROUTING_CHECK, MOE_SOURCE_WORDS,
    MOE_START_GRACE, NEGATIVE_COUNTS_SHOWN, _EntropySeries, _LastTopK, _MoeSamples, _MoeSource, _NegativeCounts,
    _RouterStarts, _RoutersRead, _RoutingEntropy, _Said, _StarvedFirsts, _StarvedMarks, _dead_experts_significant,
    _diversity_from_counts, _entropy_idle, _entropy_mean, _entropy_refusals, _flagged_sample, _jump_overloaded,
    _mark_starved, _moe_samples, _name_starting_state, _router_sizes, _router_top_k, _steps_words, _top_k_at_end,
    _top_k_entries, detect_starved_experts, effective_overload_threshold, moe_source, moe_source_words,
    refused_routers_entry, routers_not_read_entry, routers_not_read_not_checked, routers_refused,
)
from .evidence_steps import (
    PARTIAL_STEP_WORDS, RESUME_LR_TOLERANCE, SKIPPED_BY, _LossScale, _NO_ATTEMPT, _NonFinite, _RepeatedSteps, _ResumeLr,
    _SkippedUpdates, _compare_resume, _loss_scale_judged, _lr_values, _non_finite_gradients, partial_step,
    resume_lr_incident, skipped_by, skipped_updates, _Microbatches, microbatches, optimizers_verdict,
    OPTIMIZER_SKIPPED_BY, NOT_THE_SCALERS, SKIP_FLAG_CHECK, SKIP_FLAG_KINDS,
)
from .evidence_gradients import (
    CLIP_GROUPS_NONE_REASON, CLIP_GROUPS_REASON, GRADS_NOT_READ_KINDS, GRADS_NOT_READ_NAMED, _Baseline, _GradSpikes,
    _UpdateSpikes, _clip_calls, _spiking_parameters, _split_totals, _update_spikes_judged, _weight_kind, _window_store,
    detect_grad_spikes, detect_update_spikes, grads_not_read_entry, grads_not_read_not_checked,
    name_gradients_not_judged, update_not_read_entry, update_spike_not_checked,
)
from .evidence_activations import (
    LAYERS_NOT_READ_KINDS, _ActivationAnomalies, _AttentionAnomalies, _AttentionSeries, _attention_hit,
    _attention_values, _first_in_forward_pass_leads, detect_activation_anomalies, detect_attention_anomalies,
    layers_not_read_entry, layers_not_read_not_checked, name_modules_not_judged,
)
from .evidence_trends import (
    HEAD_NUMBERS, MEASUREMENTS_LISTED, MEASUREMENT_BLOCKS, TREND_MIN_POINTS, _Measurements, _TrendSeries,
    _sorted_median, attention_trends, gradient_trend, head_logit_trends, robust_trend, update_trends, weight_jumps,
    weight_norm_trends,
)
from .evidence_weights import (
    BELOW_PRECISION_INCIDENT, BELOW_PRECISION_REASON, BELOW_PRECISION_SHOWN, BELOW_PRECISION_VALUES, SIXTEEN_BIT_DTYPES,
    _StallTrack, _StalledWeights, _class_not_read, _held_as_16bit, _joined_evidence, _optimizer_evidence,
    detect_stalled_weights, weights_not_read_entry,
)
from .evidence_frozen import FROZEN_CHECK, FROZEN_KIND, FrozenWeightsChanged, frozen_input
from .evidence_liveness import (
    STACK_ODD_SHARE, _STACK_CAVEATS, _STOPPED_STATES, _capture_stopped_keys, _capture_stopped_text,
    _check_other_sources, _frame_key, _library_file, _main_frames, _missing_counted, _missing_listed, _missing_omitted,
    _progress_incidents, capture_stopped_step_words, detect_watchdog_incidents, group_stopped_stacks, rank_is_stopped,
    stack_signature, stuck_at,
)
from .evidence_thresholds import (
    BELOW_PRECISION_UNLISTED, THRESHOLD_DEFAULTS, THRESHOLD_NAMES, _count, _given_thresholds, _judged_thresholds,
    _off_default, _read_thresholds, _same_threshold, _same_value, _threshold_problem, _threshold_text,
    _thresholds_by_rank, _thresholds_moved, applied_thresholds, check_thresholds, thresholds_assumed, thresholds_line,
)
from .evidence_checks import (
    COLUMNS_NOT_READ_CHECK, CROSS_RANK_COLUMNS, KIND_NOTES, LIVENESS_KINDS, NOT_RAISED_LISTED, NOT_READ_ROWS_LISTED,
    REPORTED_NOTE, REPORTED_NOTES, UNREAD_RECORD_CHECK, _ColumnsUnread, _InputCounts, _NO_STATUS, _PARTIAL_CHECKS,
    _RowsUnread, _SERVER_STOPPED, _STATUS_NEEDS, _WHOLE_LISTS, _checkpoint_tensors_by_rank, _cross_unread,
    _cross_unread_check, _cross_unread_not_checked, _finite_number, _kinds_not_checked, _liveness_not_checked, _noted,
    _partial_check, _reported_kinds, _stopped_before_the_end, _unavailable, _unread_entry, _withheld_summary,
    _withheld_words, checked_counts, checked_line, checked_where_reported, checkpoint_tensors_block, input_counts,
    kind_checks, kind_history, kinds_by_value, other_kind_checks, records_needed,
)
from .evidence_status import (
    CAPTURE_STOPPED_LOOK, CAPTURE_STOPPED_WHY, EARLIER_ATTEMPT, FRESHNESS_WHY, LISTED_RANKS, MISSING_JUDGE_PENDING,
    MISSING_NO_JUDGE, MISSING_SERVER_STOPPED, RANK_STATES, REPEATS_NOT_SEEN, REPORT_GRACE_SECONDS, RUN_STATES,
    STATUS_RECHECK_BUDGET_SECONDS, STATUS_RECHECK_POLL_SECONDS, STATUS_RECHECK_SECONDS, STATUS_STALE_FACTOR, _AHEAD_MS,
    _EARLIEST_MS, _JUDGE_PENDING_WORDS, _LookedStatus, _STATUS_HEALTHY, _STATUS_LOOKS, _STATUS_UNREAD,
    _STATUS_WAIT_LEFT, _StatusAgeTracker, _StatusLooks, _capture_stopped_ranks, _clock_reason, _clock_said, _detection,
    _dropped_rows_said, _ended_stop, _file_mark, _kinds_judged, _looked, _missing_reason, _not_current_by_status,
    _per_rank_run_state, _rank_dropped_rows_said, _reason, _recheck_seconds, _refresh_seconds, _report_evidence,
    _report_freshness, _rows_not_newer, _rows_not_newer_said, _same_place, _status_age, _status_clock,
    _status_clock_off, _status_old_words, _stop_reason, _stop_said, _watchdog_beside, _written, capture_stopped_in,
    capture_stopped_words, freshness_block, freshness_text, judged_to_stop_words, newest_attempt, read_server_report,
    read_status_once, read_watchdog, run_state, run_state_line, status_age_seconds, status_time_ms, status_wait_budget,
)
from .evidence_replica import (
    REPLICA_NOT_COMPARED_LISTED, REPLICA_SETTINGS_LISTED, _BENCHMARK_SETTING, _DETERMINISTIC_SETTING, _NO_JUDGE_WORDS,
    _ReplicaDrift, _ReplicaObservations, _SETTINGS_COMPARED, _SETTINGS_LAST, _SETTINGS_POOL, _SETTINGS_POOLED,
    _SETTINGS_POOL_CAP, _SPREAD_NAMES, _WARN_ONLY_SETTING, _attributed_by_fingerprints, _attributed_by_signatures,
    _attribution, _compare_one_group, _extra_json_not_read, _fingerprint, _fold_replica, _json_key, _note_unread_over,
    _observation, _observation_read, _over_names, _over_tolerance, _pooled_settings, _replica_drift,
    _replica_from_status, _replica_gap, _replica_incident, _replica_judged, _replica_object, _replica_place,
    _replica_reason, _replica_step_compared, _same_leaves, _settings_compared, _settings_of, _settings_said,
    _settings_table, _spread_scope, _status_says_no_judge, compare_replicas, detect_replica_drift, replica_across_ranks,
    replica_kind_check, replica_line, replica_not_checked,
)
from .evidence_whole import (
    BY_RANK_MOST, LABEL_KEY, MISSING_WHYS, NOT_SENT_WORDS, PARAMETERS_LISTED, PARAMS_MOST, SLICE_WORDS, STEPS_HELD,
    UNLABELLED_WORDS, WHOLE_CHECK, WHOLE_VERSION, RankSlices, SliceWords, combine_step, ended_from_status, fold_whole,
    label_of, newest_whole, not_combined_said, not_sent, stops_from_status, whole_lines, whole_norms, whole_series,
    stops_from_ends, ended_from_ends, said_elsewhere,
)
from .evidence_rank import (
    RankJudge, START_OVER, _AFTER_CAPTURE_STOPPED, _BUILD_OPTIONS, _arrival_mark, _build_evidence, _records_file,
    _whole_run_fact, build_evidence, with_run_end, with_writers,
)
from .evidence_all_ranks import (
    ALL_RANKS_VIEW_VERSION, CHECKED_LINE_KINDS, RANK_BLOCKS, RECORDS_STATES, records_whole_norms, _CROSS_RANK_NEEDS, _DATA_KIND, _MEMORY_KIND, _RankMemory,
    _STATUS_INCIDENT_KINDS, _activation_line, _all_ranks_evidence, _all_ranks_freshness, _all_ranks_kind_checks,
    _all_ranks_reported, _all_ranks_run_state, _all_ranks_source, _all_ranks_status_file, _all_ranks_whole,
    _cross_rank_check, _discover_rank_folders, _earlier_attempt_looks, _fold_activation, _group_incidents,
    _head_trends_by_rank, _incident_identity, _look_at_ranks, _not_checked_by_rank, _on_ranks, _rank_blocks, _rank_look,
    _ranks_by_value, _ranks_compared, _ranks_without_folder, _run_below_precision, _run_check, _run_names_not_judged,
    _run_parameters_not_judged, _run_starting_state, _skipped_updates_by_rank, _some, _without_scalars, _worst_value,
    activation_across_ranks, all_ranks_checked_line, all_ranks_evidence, all_ranks_kinds, combine_rank_evidence,
    run_kind_checks, stated_kind_checks,
)
from .evidence_watch import (
    _INCREMENTAL_WATCH, _Incremental, _grace_alert_key, _omitted_stamp, _other_sources_stamp, _same_record, _stat_key,
    _status_stamp, check_interval, watch, watch_all_ranks,
)
from .evidence_summary import (
    DEAD_COLOR, IDLE_COLOR, MISSING_COLOR, OVERLOADED_COLOR, STARVED_COLOR, routing_colors,
    SUMMARY_PARTIAL_LINES, TENSORS_NAMED, _NO_RANK_NAMED, _PLACED_FROM, _SampleLookup, _TENSOR_WORDS,
    _all_ranks_summary, _attribution_words, _class_line, _classed_words, _describe, _describe_attention,
    _describe_stream, _describe_stuck, _expert_load_text, _finding_words, _group_line, _how_stopped,
    _legend, _lost_text, _missing_sample, _moe_lines, _moe_when, _num, _percent, _proven_lines,
    _scalar_lines, _settings_words, _source_lines, _starved_line, _tensor_words, _where, below_precision_line,
    expert_load_table, first_incident, incident_line, incident_summary, optimizer_words, rank_not_checked, run_end_line,
    stopped_stacks_line, compute_at_risk_line, run_compute_at_risk_line,
)
from . import evidence_batch as _ev_batch
from . import evidence_common as _ev_common
from . import evidence_all_ranks as _ev_all_ranks
from . import evidence_rank as _ev_rank
from . import evidence_records as _ev_records
from . import evidence_status as _ev_status
from . import evidence_summary as _ev_summary
from . import evidence_thresholds as _ev_thresholds
from . import evidence_watch as _ev_watch
from . import evidence_weights as _ev_weights


def _rank_argument(value: str) -> int | str:
    if value == _ev_common.ALL_RANKS:
        return _ev_common.ALL_RANKS
    try:
        rank = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is neither a rank number nor 'all'") from None
    if rank < 0:
        raise argparse.ArgumentTypeError(f"{value!r} is not a rank: a rank is 0 or more, or 'all'")
    return rank


def _store_ranks(source: Path, status: Mapping[str, Any] | None) -> list[int]:
    """The ranks a folder of a server's store has for one look: a `rank=<n>` folder's own; for a run folder, its
    `rank=<n>` folders and the ranks its status lists or expects (`missing_ranks`, or below `world_size`, as
    `run_state` reads them), which are read before their first part is stored. Empty for any other folder and for
    a run folder with neither: nothing says which ranks it has."""
    own = _ev_records._own_rank(source)
    if own is not None:
        return [own]
    ranks = {_ev_records.rank_number(path.name) for path in _ev_records._rank_dirs(source)}
    ranks.update(_ev_all_ranks._status_members(status))
    return sorted(rank for rank in ranks if isinstance(rank, int) and not isinstance(rank, bool) and rank >= 0)


def _main_all_ranks(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """`--rank all`: the all-ranks view, kept up to date with `--watch` and written once without."""
    if args.recompute:
        parser.error("--rank all cannot be combined with --recompute: it would run the detectors here for every rank, "
                     "one after another, on every change; recompute one rank with --rank N --watch --recompute")
    shown: list[str] = []

    def report(evidence: dict[str, Any], path: Path) -> None:
        own = _typed_paths(args)
        summary = _guided_summary(evidence, args.guidance, own, _ev_watch._found_by_now())
        state = _ev_status.run_state_line(evidence, own)
        if [summary, state] != shown:
            shown[:] = [summary, state]
            print(summary)
            if state:
                print(state)
        print(f"updated {path}" if args.watch else f"wrote evidence -> {path}", flush=True)

    if args.watch:
        print(f"watching every rank of {args.input} every {args.interval:g} s; Ctrl-C to stop", flush=True)
    try:
        written = _ev_watch.watch(
            args.input, args.output, interval=args.interval, rank=_ev_common.ALL_RANKS, polls=None if args.watch else 1,
            on_update=report, report_grace=args.report_grace, **args.thresholds,
            flight_recorder=args.flight_recorder, flight_recorder_prefix=args.flight_recorder_prefix,
            traincheck=args.traincheck, compact_window=args.compact_window, trigger=args.trigger,
        )
    except MalformedRecordError:
        raise
    except ValueError as error:
        parser.error(str(error))
    if written is None and not args.watch:
        raise SystemExit(f"no rank=<n> folder under {args.input} and no watchdog.json: nothing to show")


def _records_folder_rank(
    source: Path, rank: int | None, parser: argparse.ArgumentParser,
) -> tuple[Path | _ev_watch._FolderRank, tuple[Path, ...]]:
    """For a folder of records files as `tensorquill.init` writes them (`tensorquill-out`, `runs.records_folder_runs`):
    the records files of one rank of its run written to last that the command reads, said in one line on standard
    output with the run, the rank and the other runs and ranks there: the rank's file the listing names first and its
    further files (a resumed job's file of a name of its own, `more_files`), all read as one rank
    (`compare._rank_reading`). The rank is `rank` when given (a usage error when the run has no file of it), else rank
    0, else the lowest the run has. A rank another writer also wrote (`rank_collision`: a second process's file, or a
    file named for another run or rank holding its records, as the report's listing finds them) is refused, with the
    reason the report of the folder gives for that rank, as `tensorquill report <folder> --rank N` refuses it. The run ID and the file
    names are printed through the sanitizer. Any other input, a store's folders among them, is returned as given,
    alone."""
    from . import evidence_report_runs as _report_runs

    try:
        runs, unread = _report_runs._reader_runs(source, newest=True)
    except _ev_records._PartNotRead:
        raise
    except ValueError as error:
        parser.error(str(error))
    if not runs:
        return source, ()
    if issue := unread.get(runs[0]["run_id"]):
        parser.error(issue)
    try:
        run = _report_runs._selected_sources(runs[0])
    except ValueError as error:
        parser.error(str(error))
    files = run["files"]
    ranks = sorted(files)
    held = f"rank{'s' if len(ranks) > 1 else ''} {_ev_common._rank_ranges(ranks, 8)}"
    if rank is not None and rank not in files:
        said = _ev_common.one_line(_manifest.sanitize_text(run["run_id"]))
        parser.error(f"the run written to last in {source}, {said}, has records of {held}, not of "
                     f"rank {rank}: choose a rank it has with --rank N, or pass a records file")
    chosen = rank if rank is not None else 0 if 0 in files else ranks[0]
    if refused := _report_runs.collision_refused(run, chosen):
        parser.error(refused)
    among = (f"of {len(runs)} runs in {source}, the one written to last; python -m tensorquill runs {source} lists them"
             if len(runs) > 1 else f"the only run in {source}")
    other = (f"; it has records of {held}: choose another with --rank N"
             if rank is None and len(ranks) > 1 else "")
    more = tuple(Path(p) for p in (run.get("more_files") or {}).get(chosen) or ())
    named = ", ".join(str(path.parent / _report_runs._said(path.name)) for path in [Path(files[chosen]), *more])
    print(f"reading run {_report_runs._said(run['run_id'])}, rank {chosen}: {named} ({among}{other})", flush=True)
    return _ev_watch._FolderRank(run.get("record_id", run["run_id"]), _ev_rank._folder_file(run, chosen),
                                 chosen, more, _report_runs._required_files(run, chosen)), more


def _say_nothing_read(source: Path) -> None:
    """On standard error, for a folder the command read nothing from that is none of the folders it reads:
    what was found there and what to pass. A store's folders (one that holds `runs/`, a run folder, a
    `rank=<n>` folder, or a `runs/` folder of run folders) are not said of: a store before its first part
    is read as it was. Never raises."""
    try:
        from .runs import _is_run_folder

        if not source.is_dir() or (source / "runs").is_dir() or _is_run_folder(source) or _ev_records._own_rank(source) is not None:
            return
        if any(entry.is_dir() and _is_run_folder(entry) for entry in source.iterdir()):
            return
        print(f"tensorquill: nothing was read from {source}: it holds no records file (<run_id>.rank<N>.jsonl, which "
              "tensorquill.init writes under tensorquill-out/), no Parquet part and no run of a server's store. Pass a "
              "records file, the folder that holds them, or a store's runs/<run_id> folder; python -m tensorquill runs "
              "<folder> lists the runs a folder or a store holds.", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001  a hint never changes what the command does
        pass


def _typed_paths(args: argparse.Namespace) -> tuple[str, ...]:
    """The paths the command was called with (its input, `-o`, `--traincheck` and `--flight-recorder`), each as
    given, made absolute and with its links followed, longest first: the printed lines keep them where they stand
    as a whole path (`own` of `manifest._safe_text`). A path under one of them is not one of them, and a form with
    no separator in it is left out, as the MCP server's own paths are formed (`mcp_protocol._own_paths`)."""
    found: set[str] = set()
    for given in (args.input, args.output, args.traincheck, args.flight_recorder):
        if given is not None:
            for form in (str, os.path.abspath, os.path.realpath):
                try:
                    found.add(form(given))
                except (OSError, ValueError):
                    pass
    return tuple(sorted((p for p in found if len(p) > 1 and ("/" in p or "\\" in p)), key=len, reverse=True))


def _guided_summary(evidence: Mapping[str, Any], full: bool, own: tuple[str, ...] = (),
                    found_by: Mapping[int, Any] | None = None) -> str:
    """What the command prints of a document's incidents: the summary with one `Next check:` line under each incident
    it tells, and with `--guidance` the full guidance of every incident of the document after it. The guidance is
    read once from the document as it is, each incident given the attempt its judge wrote where the document was made
    from a server's stored reports (`found_by`, `evidence_watch._found_by_now`); the document is not changed, and the
    file written holds none of it. The summary keeps `own`, the paths the command was called with (`_typed_paths`)."""
    from . import evidence_guidance_text as _guide_text

    read = _guide_text._read(evidence, found_by=found_by)
    summary = _ev_summary._summary(evidence, _guide_text._cues(read), own)
    return "\n".join([summary, *_guide_text._full_lines(read)]) if full else summary


def main() -> None:
    """`python -m tensorquill` and the `tensorquill` console script. An input holding a record whose
    identity field is not valid (`MalformedRecordError`, WAVE_AF_CONTRACT.md, section 1) ends the
    command with status 2 and one line, `tensorquill: error: <what, and where>`, and no traceback,
    for every verb: nothing was judged and no evidence file was written, except by `--watch` after its first
    write, which first replaces its evidence file with one that says nothing from that record on is judged
    (`watch`)."""
    try:
        _main()
    except MalformedRecordError as error:
        print(f"tensorquill: error: {error}", file=sys.stderr, flush=True)
        raise SystemExit(2) from None
    except ValueError as error:
        from . import evidence_report as _ev_report

        if not isinstance(error, (_ev_report._Refused, _ev_records._SelectionChanged)):
            raise
        print(f"tensorquill: error: {error}", file=sys.stderr, flush=True)
        raise SystemExit(2) from None
    except _ev_records._NotWritten as error:
        print(f"tensorquill: error: {error}.", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


def _main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ("runs", "compare"):
        from . import runs as _runs

        _runs.main(sys.argv[1], sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        from .judge import serve_main

        raise SystemExit(serve_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "send":
        from .runs import _note_shadowed
        from .send import main as send_main

        _note_shadowed("send")
        raise SystemExit(send_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        from . import evidence_report as _ev_report
        from .runs import _note_shadowed

        _note_shadowed("report")
        raise SystemExit(_ev_report._main(sys.argv[2:]))
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Five verbs take the place of the path: `python -m tensorquill runs <folder or store>` lists the "
        "runs there by project, `python -m tensorquill compare A B` compares runs given by ID or name, "
        "`python -m tensorquill serve <server flags>` starts tensorquill-server with the Python detectors judging "
        "its store, `python -m tensorquill send [<records file or folder> ...] --endpoint URL` sends a run's "
        "records files to a server after the run, and `python -m tensorquill report <evidence or records file, or "
        "folder>` writes a sealed single-run report of a saved evidence file, of one rank's records file or of a run "
        "of a folder of records files, or of a run kept in a server's store (`runs/<run_id>`, or `rank=<N>` in it) "
        "(each has its own --help). A file or folder named "
        "`runs`, `compare`, `serve`, `send` or `report` is read as ./runs, ./compare, ./serve, ./send or ./report.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="captured .jsonl (or .jsonl.gz) file from tensorquill.init, or the folder that holds them "
        "(tensorquill-out: the run written to last is read, rank 0 unless --rank N), or a directory of Parquet parts "
        "written by tensorquill-server (runs/<run_id>, or a rank=<rank> directory in it; "
        "the run directory with --rank all)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="path to write viewer-neutral evidence JSON (default: <input>.evidence.json, "
        "or <run_id>.evidence.json for a directory, <run_id>.all-ranks.evidence.json with --rank all)",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="keep running: re-read the input when it grows and replace the evidence file "
        "(with --rank all: every rank's report and the run's status)",
    )
    parser.add_argument("--interval", type=float, default=2.0, help="seconds between looks with --watch")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="with --watch on a server's store: do not use the incidents.json the server keeps for the rank; "
        "read the parts and run the detectors here (slower; gives per-step samples). One rank at a time: not with "
        "--rank all",
    )
    parser.add_argument(
        "--report-grace",
        type=float,
        default=_ev_status.REPORT_GRACE_SECONDS,
        help="with --watch on a server's store: seconds the server's report may stay behind the stored parts "
        "before it is called stale and the detectors run here (default: 30; a judge started on a store it has not "
        "judged reads each rank from its first part first: 10.7 s for one rank of 6,500 Granite records, measured on an "
        "M1 Pro on Nov 30, 2026). With --rank all it is kept for each "
        "rank, and a stale rank is listed as unknown instead",
    )
    parser.add_argument(
        "--rank",
        type=_rank_argument,
        help="the rank to read (default for a directory holding several ranks: rank 0, or without --watch the lowest "
        "rank stored when nothing is stored of rank 0), or 'all' for the all-ranks "
        "view of a run folder in a server's store (runs/<run_id>): one evidence file for every rank, taken from "
        "each rank's incidents.json and the run's watchdog.json, with identical incidents grouped across ranks and "
        "ranks whose report is not current listed as unknown. It reads no part and runs no detector, so it works "
        "with or without --watch (one look without) and cannot be combined with --recompute; a "
        "threshold option given with it must be the one each rank's server applied; "
        "its default output is <run_id>.all-ranks.evidence.json",
    )
    parser.add_argument(
        "--flight-recorder",
        type=Path,
        help="directory of PyTorch Flight Recorder dumps (one pickle per rank): the first stuck or "
        "mismatched collective becomes an incident (PyTorch 2.10 or later)",
    )
    parser.add_argument(
        "--traincheck",
        type=Path,
        help="TrainCheck's violations_summary.json, or the results directory traincheck-check wrote: "
        "its violated invariants become one incident",
    )
    parser.add_argument(
        "--guidance",
        action="store_true",
        help="after the summary, print the full guidance of every incident: what was observed, the supporting "
        "measurements, where and when, the coverage limits with the proven tier and what was not checked, possible "
        "explanations (hypotheses, not causes), one next check and what cannot be concluded. Without it each incident "
        "of the summary has one Next check line. The evidence file is the same either way",
    )
    parser.add_argument("--flight-recorder-prefix", help="common start of the dump file names, if PyTorch cannot infer it")
    parser.add_argument(
        "--overload-threshold",
        type=float,
        help="base assignment-share threshold for top-1 and top-2 routers (default: 0.35). Reading a server's "
        "report, this and the threshold options below default to what the server applied; one given here that differs "
        "from it makes the report `other_thresholds`",
    )
    parser.add_argument(
        "--drift-tolerance",
        type=float,
        help="largest spread of a replicated parameter's fingerprints across GPUs that is not replica drift "
        "(default: 1e-6)",
    )
    parser.add_argument(
        "--starve-window",
        type=int,
        help="samples of a router over which each expert's assignments are summed for starved experts (default: 50)",
    )
    parser.add_argument(
        "--starve-ratio",
        type=float,
        help="an expert is starved when its share over that window is below this fraction of an even share "
        "(default: 0.1)",
    )
    parser.add_argument(
        "--update-window",
        type=int,
        help="how many of the last step-to-step changes of the update size make the baseline of update_spike (default: 100)",
    )
    parser.add_argument(
        "--below-precision",
        choices=_ev_weights.BELOW_PRECISION_VALUES,
        help="what a stall of a weight held as a 16-bit float (BF16 or float16) is: shown (the default) lists it under "
        "kind_checks.stalled_weights.below_precision with its reason, an update below the weight's precision, and it "
        "neither marks the run unhealthy nor fires --on-incident or --webhook; incident makes it a stalled_weights "
        "incident, as every other stall is. Reading a server's report, it defaults to what the judge applied",
    )
    from . import compact as _compact, trigger as _trigger

    _compact.add_arguments(parser)
    _trigger.add_arguments(parser)
    args = parser.parse_args()
    args.compact_window = _compact.window_from_args(args)
    args.trigger = _trigger.from_args(args, parser)
    args.thresholds = _ev_thresholds._given_thresholds(vars(args))
    try:
        _ev_thresholds.check_thresholds(**args.thresholds)
        if args.watch:
            _ev_watch.check_interval(args.interval)
    except ValueError as error:
        parser.error(str(error))

    more: tuple[Path, ...] = ()
    if args.rank != _ev_common.ALL_RANKS:
        selection, more = _records_folder_rank(args.input, args.rank, parser)
        records_file = selection.file if isinstance(selection, _ev_watch._FolderRank) else selection
        args.input = records_file.path if isinstance(records_file, _ev_rank._ReassignedFile) else records_file
    if args.output is not None:
        from . import evidence_report as _ev_report

        try:
            _ev_report._check_destination(args.output, [args.input], True, what="evidence",
                                          own=_ev_report._EVIDENCE_SUFFIXES, folders_made=True)
        except _ev_report._Refused as refusal:
            parser.error(str(refusal))
    if args.rank == _ev_common.ALL_RANKS:
        _main_all_ranks(args, parser)
        return
    rank = args.rank
    announced_rank = False
    directories = _ev_records._rank_dirs(args.input) if rank is None else []
    if len(directories) > 1:
        stored = sorted(n for path in directories
                        if (n := _ev_records.rank_number(path.name)) is not None)
        rank = 0 if args.watch or not stored or 0 in stored else stored[0]
        owner = None if args.watch else _ev_records._rank_folder(args.input, None, directories)
        training = _ev_records._own_rank(owner) if owner else None
        announced_rank = True
        if training is not None and training != rank:
            rank = training
            print(f"several ranks here; reading rank {rank}, the only one with training parts (choose another with"
                  " --rank N, or every rank with --rank all)")
        elif rank:
            print(f"several ranks here and nothing is stored of rank 0; reading rank {rank}, the lowest stored (choose "
                  "another with --rank N, or every rank with --rank all)")
        else:
            print("several ranks here; reading rank 0 (choose another with --rank N, or every rank with --rank all)")
    if args.watch:
        shown: list[str] = []

        def report(evidence: dict[str, Any], path: Path) -> None:
            nonlocal announced_rank
            if not announced_rank and (chosen := _ev_watch._default_rank_now()) is not None:
                announced_rank = True
                print(f"several ranks here; reading rank {chosen} (choose another with --rank N, or every rank with --rank all)")
            own = _typed_paths(args)
            summary = _guided_summary(evidence, args.guidance, own, _ev_watch._found_by_now())
            state = _ev_status.run_state_line(evidence, own)
            if [summary, state] != shown:
                shown[:] = [summary, state]
                print(summary)
                if state:
                    print(state)
            print(f"updated {path}", flush=True)

        print(f"watching {args.input} every {args.interval:g} s; Ctrl-C to stop", flush=True)
        try:
            _ev_watch.watch(
                args.input, args.output, interval=args.interval, rank=rank,
                default_rank=0 if rank is None else None, on_update=report, records_file=selection,
                server_reports=not args.recompute, report_grace=args.report_grace, **args.thresholds,
                flight_recorder=args.flight_recorder, flight_recorder_prefix=args.flight_recorder_prefix,
                traincheck=args.traincheck, compact_window=args.compact_window, trigger=args.trigger,
            )
        except ValueError as error:
            if isinstance(error, MalformedRecordError) or not isinstance(selection, _ev_watch._FolderRank):
                raise
            parser.error(str(error))
        return

    whole_file = not args.input.is_dir()
    beside = _ev_status._watchdog_beside(args.input)
    looked = _ev_status.read_status_once(beside)
    ended = read_end_marker(args.input) if whole_file else looked
    current, stored_look = looked, None
    score_gaps = []
    from . import compare as _compare
    from .runs_find import RunLookupError

    try:
        if whole_file:
            every, left_out = _ev_records._load_counted(args.input, None, scalars=True)
        else:
            from . import evidence_report as _ev_report, evidence_report_store as _ev_store

            try:
                every, current, stored_look = _ev_store._judgment_records(args.input, rank, looked, score_gaps=score_gaps)
            except _ev_report._Refused as error:
                parser.error(str(error))
            left_out = 0
        if more:
            every, left_out, ended, _ = _compare._rank_reading(
                args.input, more, rank, every, left_out, ended, lambda p: _ev_records._load_counted(p, None, scalars=True),
                required=selection.active)
    except RunLookupError as error:
        parser.error(str(error))
    except OSError as error:
        if not whole_file:
            raise
        unread = Path(getattr(error, "filename", None) or args.input).name
        parser.error(_compare.not_read_just_now(unread, error))
    if not every and not left_out and not whole_file:
        _say_nothing_read(args.input)
    if whole_file and rank is not None and every and rank not in (
            in_file := sorted({int(r.get("rank", 0)) for r in every})):  # noqa: F811 a local list of _main, which never calls identity.in_file
        parser.error(f"{args.input} has records of rank{'s' if len(in_file) > 1 else ''} "
                     f"{_ev_common._rank_ranges(in_file, 8)}, not of rank {rank}: choose a rank it has with --rank N")
    if whole_file and rank is not None and not every and rank != (
            (named := records_file_parts(args.input)) or (None, 0))[1]:
        parser.error(f"{args.input} has no record, and "
                     f"{f'its name says rank {named[1]}' if named else 'a file not named <run_id>.rank<N>.jsonl is read as rank 0'}"
                     f", not rank {rank}: nothing is written for a rank it is not of")
    records, scalar_only = _ev_records.set_apart_scalars(every)
    held = sorted({int(r.get("rank", 0)) for r in records})
    if whole_file and rank is None and len(held) > 1:
        parser.error(f"{args.input} holds ranks {_ev_common._rank_ranges(held, 8)}: choose one with --rank N (the evidence is one "
                     "rank's), or compare every rank with python -m tensorquill compare")
    judged = rank if rank is not None else held[0] if len(held) == 1 else None
    own = records if rank is None else [r for r in records if r.get("rank", 0) == rank]
    try:
        rows = [*own, *(r for r in scalar_only if judged is None or r.get("rank", 0) == judged)]
        expected = selection.run_id if isinstance(selection, _ev_watch._FolderRank) else None
        if rank is None and isinstance(records_file, _ev_rank._ReassignedFile):
            # An automatic read of a replaced writer's file reports its real owner and competing writers.
            expected = None
        if why := _ev_records._other_run(rows, expected, args.input):
            parser.error(why)
    except ValueError as error:
        parser.error(str(error))
    if not whole_file and rank is not None and (here := _store_ranks(args.input, looked)) and rank not in here:
        parser.error(f"{args.input} has rank{'s' if len(here) > 1 else ''} {_ev_common._rank_ranges(here, 8)}, not rank "
                     f"{rank}: choose a rank it has with --rank N, or every rank with --rank all")
    if not whole_file and rank and not every and not _store_ranks(args.input, looked):
        parser.error(f"{args.input} names no rank and nothing of rank {rank} was read from it: nothing is written for a "
                     "rank it is not known to have")
    evidence = _ev_rank._build_evidence(
        every, None, rank=rank, score_gap=bool(score_gaps), score_cut=bool(left_out), **args.thresholds, watchdog=current if current is not None else {} if beside else None,
        flight_recorder=args.flight_recorder, flight_recorder_prefix=args.flight_recorder_prefix,
        traincheck=args.traincheck, run_manifest=args.input, records_file=records_file,
        end=ended if whole_file else _ev_batch.ended_entry(ended, judged or 0) or _ev_batch.STILL_OPEN,
    )
    if current is not looked:
        _ev_status._comparison_pending(evidence["run_state"], looked)
    if left_out:
        evidence["lines_left_out"] = left_out
    out_json = _ev_records._write_output(
        evidence, args.output or _ev_records.default_evidence_path(args.input, records), args.output is not None,
        args.compact_window,
    )
    own = _typed_paths(args)
    print(_guided_summary(evidence, args.guidance, own, {judged: stored_look["found_by"]}
                          if stored_look and stored_look["state"] == "current" and stored_look["found_by"] else None))
    print(_ev_status.run_state_line(evidence, own))
    print(f"wrote {'evidence' if args.compact_window is None else 'compact evidence'} -> {out_json}")


if __name__ == "__main__":
    main()
