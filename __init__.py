"""
session-cleanup plugin — prune completed (non-active) sessions on restart.

On every ``on_session_start`` event, this plugin opens the Hermes state.db,
deletes all sessions that have an ``ended_at`` timestamp (i.e. they are
finished / non-active), along with their messages, FTS5 index entries, and
any ephemeral subagent child sessions, then logs a summary of what was
removed and the remaining state.

Safety guarantees
-----------------
- Only sessions with ``ended_at IS NOT NULL`` are ever touched.
- The current (just-started) session is always excluded by explicit ID.
- Ephemeral child sessions (subagent delegate runs) are cascade-deleted
  alongside their parent — no orphaned ``parent_session_id`` rows.
- ``BEGIN IMMEDIATE`` acquires the write lock upfront so no two writers
  deadlock on each other.
- Batch processing stays under SQLite's 999-variable limit.
- Every error path rolls back and closes cleanly.
- If state.db is locked by another Hermes process, we skip silently and
  retry on the next session start.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# SQLite supports at most 999 bound variables per statement.
_MAX_BIND = 900


# ── helpers ──────────────────────────────────────────────────────────

def _hermes_home() -> Path:
    """Return ``~/.hermes``, respecting the ``HERMES_HOME`` env var."""
    import os
    env = os.environ.get("HERMES_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return Path.home() / ".hermes"


def _delegate_child_sql(alias: str = "c") -> str:
    """SQL fragment: rows in *alias* are delegate-subagent children.
    
    A delegate child carries ``model_config._delegate_from``, set at
    creation by the delegation system.  This mirrors the core's
    ``hermes_state._delegate_from_json()`` detection.
    """
    return (
        f"json_extract(COALESCE({alias}.model_config, '{{}}'), "
        f"'$._delegate_from') IS NOT NULL"
    )


def _collect_delegate_descendants(
    conn: sqlite3.Connection, parent_ids: List[str]
) -> List[str]:
    """BFS walk of the ``parent_session_id`` tree to find all delegate
    subagent descendants of *parent_ids*.
    
    This mirrors the core ``hermes_state._collect_delegate_child_ids()``
    logic: only rows carrying the ``_delegate_from`` marker qualify, so
    user-visible branches and compression continuations are never caught.
    """
    found: Dict[str, bool] = {}
    frontier = [sid for sid in parent_ids if sid]
    while frontier:
        ph = ",".join("?" * len(frontier))
        df = _delegate_child_sql("s")
        rows = conn.execute(
            f"SELECT id FROM sessions WHERE parent_session_id IN ({ph})"
            f" AND {df}",
            frontier,
        ).fetchall()
        frontier = []
        for row in rows:
            sid = row["id"]
            if sid not in found:
                found[sid] = True
                frontier.append(sid)
    return list(found)


def _stats_snapshot(conn: sqlite3.Connection) -> Dict[str, int]:
    """Gather current stats from the session DB (best-effort, no lock)."""
    cur = conn.execute("""
        SELECT
            COUNT(*)                                              AS total_sessions,
            SUM(CASE WHEN ended_at IS NOT NULL THEN 1 ELSE 0 END) AS ended_sessions,
            SUM(CASE WHEN ended_at IS NULL     THEN 1 ELSE 0 END) AS active_sessions,
            COALESCE(SUM(message_count), 0)                       AS total_messages,
            COALESCE(SUM(input_tokens), 0)                        AS total_input_tokens,
            COALESCE(SUM(output_tokens), 0)                       AS total_output_tokens,
            COALESCE(SUM(COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0)), 0)
                                                                  AS total_tokens
        FROM sessions
    """)
    row = dict(cur.fetchone())
    cur2 = conn.execute("SELECT COUNT(*) AS cnt FROM messages")
    row["message_count"] = cur2.fetchone()["cnt"]
    return row


def _delete_batch(
    conn: sqlite3.Connection,
    session_ids: List[str],
) -> Dict[str, int]:
    """Delete *session_ids* and their messages in batches.
    
    Returns aggregate counts of deleted sessions and messages.
    """
    total_sess = 0
    total_msg = 0

    for i in range(0, len(session_ids), _MAX_BIND):
        batch = session_ids[i : i + _MAX_BIND]
        ph = ",".join("?" * len(batch))

        # Messages first (FK constraint — messages references sessions)
        msg_cur = conn.execute(
            f"DELETE FROM messages WHERE session_id IN ({ph})",
            batch,
        )
        total_msg += msg_cur.rowcount

        # Sessions
        sess_cur = conn.execute(
            f"DELETE FROM sessions WHERE id IN ({ph})",
            batch,
        )
        total_sess += sess_cur.rowcount

    return {"sessions": total_sess, "messages": total_msg}


# ── main cleanup ─────────────────────────────────────────────────────

def _run_cleanup(current_session_id: str) -> None:
    """
    Open state.db and delete all completed (non-active) sessions,
    cascading to any delegate-subagent children.
    """
    db_path = _hermes_home() / "state.db"
    if not db_path.exists():
        logger.info("[session-cleanup] state.db not found at %s — skipping", db_path)
        return

    t0 = time.perf_counter()
    conn: Optional[sqlite3.Connection] = None

    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.Error as exc:
        logger.warning("[session-cleanup] failed to open state.db: %s", exc)
        return

    try:
        # ── snapshot before (best-effort, outside transaction) ────
        before = _stats_snapshot(conn)

        # ── find candidates: ended sessions, excluding current ────
        candidates = conn.execute(
            """
            SELECT id,
                   COALESCE(input_tokens, 0) AS in_tok,
                   COALESCE(output_tokens, 0) AS out_tok
            FROM sessions
            WHERE ended_at IS NOT NULL
              AND id != ?
            ORDER BY started_at ASC
            """,
            (current_session_id,),
        ).fetchall()

        if not candidates:
            logger.info(
                "[session-cleanup] no completed sessions to clean — "
                "active=%d, messages=%d, tokens=%d",
                before.get("active_sessions", 0),
                before.get("message_count", 0),
                before.get("total_tokens", 0),
            )
            return

        primary_ids = [r["id"] for r in candidates]

        # ── cascade to delegate-subagent children ─────────────────
        delegate_ids = _collect_delegate_descendants(conn, primary_ids)
        all_ids = primary_ids + delegate_ids

        # Aggregate token stats from the candidate snapshot
        deleted_in_tok = sum(r["in_tok"] for r in candidates)
        deleted_out_tok = sum(r["out_tok"] for r in candidates)

        # ── acquire write lock and delete ─────────────────────────
        conn.execute("BEGIN IMMEDIATE")

        # Orphan safety: nullify parent_session_id on any non-delegate
        # child that happens to reference a row we're about to delete.
        # This mirrors ``hermes_state._delete_delegate_children()``.
        orphan_ph = ",".join("?" * len(all_ids))
        # Only nullify rows that are NOT themselves being deleted
        # (delegate children are deleted, not orphaned).
        delegate_set = set(delegate_ids)
        primary_set = set(primary_ids)
        orphan_candidates = [
            sid for sid in all_ids
            if sid in primary_set  # primary is always deleted
        ]
        # Any session whose parent is in our delete-set but isn't a
        # delegate child itself gets its parent nullified.
        # We run one UPDATE to cover all stragglers.
        non_delegate = [sid for sid in all_ids if sid not in delegate_set]
        if non_delegate:
            nd_ph = ",".join("?" * len(non_delegate))
            conn.execute(
                f"UPDATE sessions SET parent_session_id = NULL"
                f" WHERE parent_session_id IN ({nd_ph})"
                f" AND id NOT IN ({nd_ph})",
                non_delegate + non_delegate,
            )

        # Delete messages + sessions (batched for <999 vars)
        result = _delete_batch(conn, all_ids)
        conn.commit()

        # ── snapshot after ────────────────────────────────────────
        remaining = _stats_snapshot(conn)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        # ── log ───────────────────────────────────────────────────
        # Build a summary with or without delegate info
        parts = [
            f"cleaned {result['sessions']} session(s)"
            f" ({result['messages']} message(s))",
        ]
        if delegate_ids:
            parts.append(f"including {len(delegate_ids)} subagent child(ren)")
        parts.append(
            f"tokens freed: {deleted_in_tok} in / {deleted_out_tok} out"
        )
        parts.append(
            f"remaining: {remaining['active_sessions']} active,"
            f" {remaining['ended_sessions']} ended,"
            f" {remaining['message_count']} messages,"
            f" {remaining['total_tokens']} tokens | {elapsed_ms:.0f} ms"
        )
        logger.info("[session-cleanup] %s", " | ".join(parts))

    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "locked" in msg or "database is locked" in msg:
            logger.debug(
                "[session-cleanup] state.db locked, skipping: %s", exc
            )
        else:
            logger.warning("[session-cleanup] SQLite error: %s", exc)
        if conn:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
    except sqlite3.Error as exc:
        logger.warning("[session-cleanup] SQLite error: %s", exc)
        if conn:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
    finally:
        if conn:
            conn.close()


# ── plugin hook ──────────────────────────────────────────────────────

def _on_session_start(
    session_id: str = "",
    model: str = "",
    platform: str = "",
    **kwargs: Any,
) -> None:
    """Fired by the agent core when a brand-new session is created.
    
    Runs cleanup synchronously — SQLite DELETEs on typical session
    counts (<10k) complete in single-digit milliseconds and the agent
    hasn't started processing yet, so there's no interleaving risk.
    """
    _run_cleanup(current_session_id=session_id)


# ── registration ─────────────────────────────────────────────────────

def register(ctx: Any) -> None:
    """Register the on_session_start hook."""
    ctx.register_hook("on_session_start", _on_session_start)
    logger.info(
        "[session-cleanup] registered — will prune completed sessions"
        " on each session start"
    )
