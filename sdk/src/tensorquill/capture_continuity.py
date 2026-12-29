"""Report supplied checkpoint facts outside compiled code, without reading state."""

from __future__ import annotations

from . import evidence_continuity as _continuity
from .capture_phases import _compiling, _from_signal_handler
from .measurements import _object


class CheckpointRecorder:
    """Use one session per attempt, or None to disable.

    Choose a distinct nonnegative event_id and increasing ordinal for each
    save or load on this rank. Use the same group number only for unchanged
    membership. Use after_step=None for a position before the first step.
    Use opaque public numbers only. Never include paths, sample IDs or state.

    Returns "invalid" for refused fields, "closed" on an already closed
    session or "capture_failed" for stopped capture or a recording error.
    Check the next training flush for delivery and omissions. No step means
    no attachment.
    An offer returns "pending", or "unconfirmed" if close or stop raced the offer.
    Only a recorded row confirms handoff. None means disabled or compiling.
    """

    def __init__(self, session):
        self._session = session

    def save(self, event_id: int, *, ordinal: int, group: int, after_step: int | None) -> str | None:
        """Record submission. Report completion separately, even for a synchronous save."""
        return self._send("save", event_id, ordinal=ordinal, group=group, after_step=after_step)

    def receipt(self, event_id: int, *, success: bool) -> str | None:
        """Report the save's actual completion or failure, never staging alone."""
        return self._send("receipt", event_id, success=success)

    def load(self, event_id: int, *, ordinal: int, group: int, after_step: int | None,
             parent: tuple[int, int, int] | None = None, saved_after_step: int | None = None,
             saved_before_first: bool = False, remapped: bool = False) -> str | None:
        """Name a known parent by (attempt, rank, event_id) in this run.

        Omit unknown save positions. For a changed membership or rank,
        confirm this particular rank pair with remapped=True.
        """
        return self._send("load", event_id, ordinal=ordinal, group=group, after_step=after_step,
                          parent=parent, saved_after_step=saved_after_step,
                          saved_before_first=saved_before_first, remapped=remapped)

    def observe(self, event_id: int, component: str, facts: dict, *,
                slot: int = 0, post_load: bool = False) -> str | None:
        """Describe a component at save or load, then the independent post-load check.

        Supply a stable slot per component. Report declared, present, inspected,
        missing, refused, unavailable, loaded or redacted as known. Supply
        basis_id for inferred=True. For a direct reading give
        observed=True, source_id, boundary_id (same logical boundary on both
        sides) and before_use=True only before any subsequent consumption.

        model, trainable, optimizer, scheduler and scaler use name_id,
        shape_id, dtype_id, shard_id and a fingerprint_id with algorithm_id.
        optimizer also needs group_id. rng uses stream_id, algorithm_id
        and fingerprint_id. settings uses name_id instead of stream_id.
        cursor uses dataset_id, sampler_id, epoch, partition_id, unit_id
        and next_position. Give value for counter (with name_id and unit_id),
        rate (with group_id), loss_scale or next_step. Use nonnegative
        integers except that rates and scales may also be finite floats.
        Never substitute a placeholder ID for an unknown fact.
        """
        return self._send(component, event_id, facts=facts, slot=slot, post_load=post_load)

    def _send(self, name, event_id, **fields):
        session = self._session
        try:
            if session is None or _compiling() or session.attempt is None:
                return None
            if session.closed:
                return "closed"
            if _stopped(session):
                return "capture_failed"
            packet = {"source": "continuity", "kind": "calls", "version": 1}
            offered = "pending"
            try:
                packet["value"] = _packet(name, event_id, fields)
            except ValueError as error:
                if _from_signal_handler(error):
                    raise
                name, offered = "checkpoint", "invalid"
                packet.update(value=None, reason="unavailable")
            session.record_measurement(name, packet)
            if session.closed or _stopped(session):
                return "unconfirmed"
            return offered
        except Exception as error:
            if _from_signal_handler(error):
                raise
            return "capture_failed"


def _stopped(session):
    """Session stops accepting measurements before its error has lost its traceback."""
    stopped = getattr(session, "_stopped", None)
    return stopped if stopped is not None else getattr(session, "writer_error", None) is not None


def _packet(name, event_id, fields):
    values = []
    if "facts" in fields:
        facts = _object(fields.pop("facts"), 32)
        if not _continuity._facts(name, facts):
            raise ValueError
        values.append(_continuity._public_facts(facts))
    elif name in ("save", "load") and fields["after_step"] is None:
        del fields["after_step"]
        fields["before_first"] = True
    if name == "load":
        parent = fields.pop("parent")
        if parent is not None:
            if type(parent) is not tuple or len(parent) != 3:
                raise ValueError
            fields["parent_attempt"], fields["parent_rank"], fields["parent_id"] = parent
        if fields["saved_after_step"] is None:
            del fields["saved_after_step"]
    value = {"event_id": event_id, **fields}
    if not _continuity._valid(name, value):
        raise ValueError
    return [value, *values]
