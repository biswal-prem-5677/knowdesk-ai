"""SQLite metadata store. Every statement is parameterised; datasets, recipes and dashboards are stored encrypted."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL, pw_hash TEXT NOT NULL,
  created_at REAL NOT NULL, disabled INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS login_attempts(email TEXT NOT NULL, ts REAL NOT NULL, ok INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS ix_login ON login_attempts(email, ts);
CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  token_hash TEXT UNIQUE NOT NULL, created_at REAL NOT NULL, last_seen REAL NOT NULL, expires_at REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS workspaces(id TEXT PRIMARY KEY, name TEXT NOT NULL, created_by TEXT NOT NULL, created_at REAL NOT NULL,
  allow_external_ai INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS memberships(workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, role TEXT NOT NULL CHECK(role IN ('viewer','editor','owner')),
  added_by TEXT, created_at REAL NOT NULL, PRIMARY KEY(workspace_id, user_id));
CREATE TABLE IF NOT EXISTS invites(id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  email TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('viewer','editor','owner')), token_hash TEXT UNIQUE NOT NULL, created_by TEXT NOT NULL,
  created_at REAL NOT NULL, expires_at REAL NOT NULL, used_at REAL, used_by TEXT, revoked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
  name TEXT NOT NULL, created_by TEXT NOT NULL, created_at REAL NOT NULL, wrapped_key BLOB NOT NULL, head_commit TEXT);
CREATE TABLE IF NOT EXISTS commits(id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  parent_id TEXT, author_id TEXT NOT NULL, message TEXT NOT NULL, created_at REAL NOT NULL, recipe BLOB NOT NULL, rows INTEGER, cols INTEGER);
CREATE INDEX IF NOT EXISTS ix_commits ON commits(dataset_id, created_at);
CREATE TABLE IF NOT EXISTS dashboards(id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  name TEXT NOT NULL, spec BLOB NOT NULL, version INTEGER NOT NULL, updated_by TEXT NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, actor TEXT, workspace_id TEXT, action TEXT NOT NULL,
  target TEXT, detail TEXT, prev_hash TEXT NOT NULL, hash TEXT NOT NULL);
"""
GENESIS = "0" * 64


def connect(path: Path) -> sqlite3.Connection:
    if not path.exists():
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
    c = sqlite3.connect(path, timeout=15, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA secure_delete=ON")
    return c


def init(path: Path) -> None:
    c = connect(path)
    try:
        c.executescript(SCHEMA)
    finally:
        c.close()


def _digest(prev: str, rec: dict) -> str:
    return hashlib.sha256((prev + json.dumps(rec, sort_keys=True, separators=(",", ":"))).encode()).hexdigest()


def audit_append(c: sqlite3.Connection, ts: float, actor: str | None, ws: str | None, action: str, target: str | None = None,
                 detail: dict | None = None) -> None:
    """Append-only, hash-chained log: editing or deleting a past record breaks every later hash."""
    row = c.execute("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
    prev = row["hash"] if row else GENESIS
    d = json.dumps(detail or {}, sort_keys=True)
    h = _digest(prev, {"ts": ts, "actor": actor, "ws": ws, "action": action, "target": target, "detail": d})
    c.execute("INSERT INTO audit(ts,actor,workspace_id,action,target,detail,prev_hash,hash) VALUES(?,?,?,?,?,?,?,?)",
              (ts, actor, ws, action, target, d, prev, h))


def audit_verify(c: sqlite3.Connection) -> tuple[bool, int | None]:
    prev = GENESIS
    for r in c.execute("SELECT * FROM audit ORDER BY id"):
        want = _digest(prev, {"ts": r["ts"], "actor": r["actor"], "ws": r["workspace_id"], "action": r["action"], "target": r["target"], "detail": r["detail"]})
        if r["prev_hash"] != prev or r["hash"] != want:
            return False, r["id"]
        prev = r["hash"]
    return True, None
