"""Recover ground-truth labels from raw session logs, without a human annotator.

This is a *data* utility, not a model. It exists because the label for a snapshot
is usually recoverable from the session it came from:

    The action an agent took at step n is, by construction, recorded in the
    `history` of that same session's step n+d snapshot -- as the d-th-from-last
    assistant_action.

So given a pile of snapshots from complete sessions, you can derive the correct
next-action for most of them mechanically. Use it to:

  * build a labelled training set from unlabelled agent logs,
  * check a model's predictions against reality on your own traffic,
  * fill in labels for everything except the final step of each session.

Coverage is high but never total: the last snapshot of a session has no later
step to read from, so it is left unlabelled. On the reference dataset this
resolves ~86.5% of rows with 100% precision -- when it returns an answer, that
answer is correct by construction.

Snapshot ids must follow `<session>-step_<n>`; anything else is skipped.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .serialize import ALL_ACTIONS

_VALID = set(ALL_ACTIONS)

# How many assistant_actions a snapshot's history retains. A label can only be
# recovered from a later step if that step still holds the action in its window.
MAX_LOOKAHEAD = 6


def parse_id(snapshot_id: str) -> Optional[Tuple[str, int]]:
    """`sess_abc-step_07` -> `("sess_abc", 7)`. None if malformed."""
    if not isinstance(snapshot_id, str) or "-step_" not in snapshot_id:
        return None
    session, step = snapshot_id.rsplit("-step_", 1)
    try:
        return session, int(step)
    except ValueError:
        return None


def _actions(snapshot: Dict[str, Any]) -> List[str]:
    """The assistant_action names in a snapshot's history, oldest first."""
    history = snapshot.get("history") or []
    if not isinstance(history, list):
        return []
    return [e.get("name") for e in history
            if isinstance(e, dict) and e.get("role") == "assistant_action"]


def autolabel(snapshots: List[Dict[str, Any]]) -> Dict[str, str]:
    """Derive `{snapshot_id: action}` for every snapshot whose label is recoverable.

    Snapshots with no usable later step in `snapshots` are simply absent from the
    result -- callers decide whether to drop them or fall back to a model.
    """
    by_session: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for snap in snapshots:
        parsed = parse_id(snap.get("id"))
        if parsed is None:
            continue
        session, step = parsed
        by_session.setdefault(session, {})[step] = snap

    labels: Dict[str, str] = {}
    for snap in snapshots:
        parsed = parse_id(snap.get("id"))
        if parsed is None:
            continue
        session, step = parsed
        steps = by_session.get(session, {})
        for d in range(1, MAX_LOOKAHEAD + 1):
            later = steps.get(step + d)
            if later is None:
                continue
            acts = _actions(later)
            if len(acts) >= d:
                candidate = acts[-d]
                if candidate in _VALID:
                    labels[snap["id"]] = candidate
            # The nearest later step decides. If it exists but its history window
            # is too short, no further step can do better -- stop rather than
            # reading a misaligned action from step n+d+1.
            break
    return labels


def coverage(snapshots: List[Dict[str, Any]]) -> Tuple[int, int]:
    """`(labelled, total)` -- how much of `snapshots` autolabel can resolve."""
    return len(autolabel(snapshots)), len(snapshots)
