"""Platform service. Every call needs an authenticated Principal and re-checks the caller's role on the target.

Design rules (see docs/SECURITY.md):
  * Ids that do not belong to the caller's workspaces look exactly like ids that do not exist (no IDOR, no enumeration).
  * Passwords: scrypt. Sessions: random tokens, only hashes stored, idle + absolute expiry, revoked on password change.
  * Logins: lockout after repeated failures; unknown emails take the same time and give the same message.
  * Invites: single-use, expiring, bound to one email address, hashed at rest.
  * Datasets: encrypted at rest (per-dataset key wrapped by the master key); every change is a commit; nothing is overwritten.
  * Every security-relevant action is written to a tamper-evident, hash-chained audit log.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..config import LIMITS
from . import security as sec
from . import store

ROLES = {"viewer": 1, "editor": 2, "owner": 3}
SESSION_ABS, SESSION_IDLE = 12 * 3600, 3600
LOCK_AFTER, LOCK_WINDOW = 5, 15 * 60
_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s]{2,}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class PlatformError(Exception): ...
class AuthError(PlatformError): ...
class Forbidden(PlatformError): ...
class NotFound(PlatformError): ...
class ConflictError(PlatformError): ...
class ValidationError(PlatformError): ...


@dataclass(frozen=True)
class Principal:
    user_id: str
    email: str
    name: str
    session_id: str


def _json(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode("utf-8")


class Platform:
    def __init__(self, root, keyring: sec.KeyRing | None = None, clock=time.time):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        (self.root / "blobs").mkdir(exist_ok=True, mode=0o700)
        self.db = self.root / "platform.db"
        store.init(self.db)
        self.keys = keyring or sec.KeyRing.load(self.root / "master.key")
        self.clock = clock
        self._dummy: str | None = None

    # ------------------------------------------------------------------ plumbing
    @contextmanager
    def _tx(self, write: bool = True):
        c = store.connect(self.db)
        try:
            c.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield c
            c.execute("COMMIT")
        except BaseException:
            try:
                c.execute("ROLLBACK")
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            c.close()

    def _audit(self, c, p: Principal | None, ws: str | None, action: str, target: str | None = None, **detail):
        store.audit_append(c, self.clock(), p.user_id if p else None, ws, action, target, detail or None)

    @staticmethod
    def _norm_email(e: str) -> str:
        return (e or "").strip().lower()

    @staticmethod
    def _clean(s: str, field: str, mx: int) -> str:
        s = (s or "").strip()
        if not s or len(s) > mx or any(ord(ch) < 32 for ch in s):
            raise ValidationError(f"{field} must be 1-{mx} printable characters.")
        return s

    def _require(self, c, p: Principal, ws: str, minimum: str) -> str:
        r = c.execute("SELECT role FROM memberships WHERE workspace_id=? AND user_id=?", (ws, p.user_id)).fetchone()
        if r is None:
            raise NotFound("Workspace not found.")
        if ROLES[r["role"]] < ROLES[minimum]:
            raise Forbidden(f"This needs the '{minimum}' role.")
        return r["role"]

    def _dataset(self, c, p: Principal, did: str, minimum: str = "viewer"):
        r = c.execute("SELECT d.*, m.role FROM datasets d JOIN memberships m ON m.workspace_id=d.workspace_id AND m.user_id=? WHERE d.id=?",
                      (p.user_id, did)).fetchone()
        if r is None:
            raise NotFound("Dataset not found.")
        if ROLES[r["role"]] < ROLES[minimum]:
            raise Forbidden(f"This needs the '{minimum}' role.")
        return r

    def _key(self, row) -> bytes:
        return self.keys.unwrap(row["wrapped_key"], row["id"].encode())

    # ------------------------------------------------------------------ accounts
    def register(self, email: str, name: str, password: str) -> str:
        email, name = self._norm_email(email), self._clean(name, "Name", 80)
        if not _EMAIL.match(email):
            raise ValidationError("Enter a valid email address.")
        problems = sec.password_problems(password, email)
        if problems:
            raise ValidationError(" ".join(problems))
        uid, pw = uuid.uuid4().hex, sec.hash_password(password)
        with self._tx() as c:
            try:
                c.execute("INSERT INTO users(id,email,name,pw_hash,created_at) VALUES(?,?,?,?,?)", (uid, email, name, pw, self.clock()))
            except sqlite3.IntegrityError:
                raise ValidationError("Could not create that account. If you already have one, sign in.") from None
            store.audit_append(c, self.clock(), uid, None, "user.register", uid)
        return uid

    def login(self, email: str, password: str) -> str:
        email, now = self._norm_email(email), self.clock()
        c = store.connect(self.db)
        try:
            fails = c.execute("SELECT COUNT(*) n FROM login_attempts WHERE email=? AND ok=0 AND ts>?", (email, now - LOCK_WINDOW)).fetchone()["n"]
            u = c.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        finally:
            c.close()
        if fails >= LOCK_AFTER:
            with self._tx() as c:
                store.audit_append(c, now, u["id"] if u else None, None, "auth.locked", None)
            raise AuthError("Too many failed attempts. Try again in 15 minutes.")
        if self._dummy is None:
            self._dummy = sec.hash_password("timing-equalisation-only")
        ok = sec.verify_password(password or "", u["pw_hash"] if u else self._dummy) and u is not None and not u["disabled"]
        with self._tx() as c:
            c.execute("INSERT INTO login_attempts(email,ts,ok) VALUES(?,?,?)", (email, now, int(ok)))
            if not ok:
                store.audit_append(c, now, u["id"] if u else None, None, "auth.fail", None)
            else:
                c.execute("DELETE FROM login_attempts WHERE email=? AND ok=0", (email,))
                token = sec.new_token()
                c.execute("INSERT INTO sessions(id,user_id,token_hash,created_at,last_seen,expires_at) VALUES(?,?,?,?,?,?)",
                          (uuid.uuid4().hex, u["id"], sec.token_hash(token), now, now, now + SESSION_ABS))
                if sec.needs_rehash(u["pw_hash"]):
                    c.execute("UPDATE users SET pw_hash=? WHERE id=?", (sec.hash_password(password), u["id"]))
                store.audit_append(c, now, u["id"], None, "auth.login", None)
        if not ok:
            raise AuthError("Invalid email or password.")
        return token

    def authenticate(self, token: str) -> Principal:
        if not token or len(token) > 200:
            raise AuthError("Please sign in.")
        now, bad, r = self.clock(), False, None
        with self._tx() as c:
            r = c.execute("SELECT s.id sid, s.last_seen, s.expires_at, s.revoked, u.id uid, u.email, u.name, u.disabled FROM sessions s "
                          "JOIN users u ON u.id=s.user_id WHERE s.token_hash=?", (sec.token_hash(token),)).fetchone()
            if r is None or r["revoked"] or r["disabled"] or now > r["expires_at"] or now - r["last_seen"] > SESSION_IDLE:
                bad = True
                if r is not None and not r["revoked"]:
                    c.execute("UPDATE sessions SET revoked=1 WHERE id=?", (r["sid"],))
            else:
                c.execute("UPDATE sessions SET last_seen=? WHERE id=?", (now, r["sid"]))
        if bad:
            raise AuthError("Your session has expired. Please sign in again.")
        return Principal(r["uid"], r["email"], r["name"], r["sid"])

    def logout(self, p: Principal) -> None:
        with self._tx() as c:
            c.execute("UPDATE sessions SET revoked=1 WHERE id=?", (p.session_id,))
            self._audit(c, p, None, "auth.logout")

    def change_password(self, p: Principal, old: str, new: str) -> None:
        c = store.connect(self.db)
        try:
            u = c.execute("SELECT pw_hash FROM users WHERE id=?", (p.user_id,)).fetchone()
        finally:
            c.close()
        if not sec.verify_password(old or "", u["pw_hash"]):
            raise AuthError("The current password is not correct.")
        problems = sec.password_problems(new, p.email)
        if problems:
            raise ValidationError(" ".join(problems))
        with self._tx() as c:
            c.execute("UPDATE users SET pw_hash=? WHERE id=?", (sec.hash_password(new), p.user_id))
            c.execute("UPDATE sessions SET revoked=1 WHERE user_id=? AND id<>?", (p.user_id, p.session_id))
            self._audit(c, p, None, "auth.password_changed")

    # ------------------------------------------------------------------ workspaces, members, invites
    def create_workspace(self, p: Principal, name: str) -> str:
        name, wid, now = self._clean(name, "Workspace name", 80), uuid.uuid4().hex, self.clock()
        with self._tx() as c:
            c.execute("INSERT INTO workspaces(id,name,created_by,created_at) VALUES(?,?,?,?)", (wid, name, p.user_id, now))
            c.execute("INSERT INTO memberships(workspace_id,user_id,role,added_by,created_at) VALUES(?,?,?,?,?)", (wid, p.user_id, "owner", p.user_id, now))
            self._audit(c, p, wid, "workspace.create", wid)
        return wid

    def list_workspaces(self, p: Principal) -> list[dict]:
        with self._tx(False) as c:
            rows = c.execute("SELECT w.id, w.name, m.role FROM workspaces w JOIN memberships m ON m.workspace_id=w.id WHERE m.user_id=? ORDER BY w.name", (p.user_id,)).fetchall()
        return [dict(r) for r in rows]

    def members(self, p: Principal, ws: str) -> list[dict]:
        with self._tx(False) as c:
            self._require(c, p, ws, "viewer")
            rows = c.execute("SELECT u.id user_id, u.email, u.name, m.role FROM memberships m JOIN users u ON u.id=m.user_id WHERE m.workspace_id=? ORDER BY u.email", (ws,)).fetchall()
        return [dict(r) for r in rows]

    def _owners(self, c, ws: str) -> int:
        return c.execute("SELECT COUNT(*) n FROM memberships WHERE workspace_id=? AND role='owner'", (ws,)).fetchone()["n"]

    def set_role(self, p: Principal, ws: str, user_id: str, role: str) -> None:
        if role not in ROLES:
            raise ValidationError("Unknown role.")
        with self._tx() as c:
            self._require(c, p, ws, "owner")
            cur = c.execute("SELECT role FROM memberships WHERE workspace_id=? AND user_id=?", (ws, user_id)).fetchone()
            if cur is None:
                raise NotFound("Member not found.")
            if cur["role"] == "owner" and role != "owner" and self._owners(c, ws) <= 1:
                raise ValidationError("A workspace needs at least one owner.")
            c.execute("UPDATE memberships SET role=? WHERE workspace_id=? AND user_id=?", (role, ws, user_id))
            self._audit(c, p, ws, "member.role", user_id, role=role)

    def remove_member(self, p: Principal, ws: str, user_id: str) -> None:
        with self._tx() as c:
            self._require(c, p, ws, "owner" if user_id != p.user_id else "viewer")
            cur = c.execute("SELECT role FROM memberships WHERE workspace_id=? AND user_id=?", (ws, user_id)).fetchone()
            if cur is None:
                raise NotFound("Member not found.")
            if cur["role"] == "owner" and self._owners(c, ws) <= 1:
                raise ValidationError("A workspace needs at least one owner.")
            c.execute("DELETE FROM memberships WHERE workspace_id=? AND user_id=?", (ws, user_id))
            self._audit(c, p, ws, "member.remove", user_id)

    def invite(self, p: Principal, ws: str, email: str, role: str, ttl_hours: int = 72) -> str:
        email = self._norm_email(email)
        if not _EMAIL.match(email) or role not in ROLES:
            raise ValidationError("Enter a valid email address and role.")
        token, now = sec.new_token(), self.clock()
        with self._tx() as c:
            self._require(c, p, ws, "owner")
            c.execute("INSERT INTO invites(id,workspace_id,email,role,token_hash,created_by,created_at,expires_at) VALUES(?,?,?,?,?,?,?,?)",
                      (uuid.uuid4().hex, ws, email, role, sec.token_hash(token), p.user_id, now, now + ttl_hours * 3600))
            self._audit(c, p, ws, "invite.create", None, role=role)
        return token

    def list_invites(self, p: Principal, ws: str) -> list[dict]:
        with self._tx(False) as c:
            self._require(c, p, ws, "owner")
            rows = c.execute("SELECT id,email,role,created_at,expires_at,used_at,revoked FROM invites WHERE workspace_id=? ORDER BY created_at DESC", (ws,)).fetchall()
        return [dict(r) for r in rows]

    def revoke_invite(self, p: Principal, ws: str, invite_id: str) -> None:
        with self._tx() as c:
            self._require(c, p, ws, "owner")
            c.execute("UPDATE invites SET revoked=1 WHERE id=? AND workspace_id=?", (invite_id, ws))
            self._audit(c, p, ws, "invite.revoke", invite_id)

    def accept_invite(self, p: Principal, token: str) -> str:
        now, generic = self.clock(), AuthError("This invite is not valid for your account.")
        with self._tx() as c:
            r = c.execute("SELECT * FROM invites WHERE token_hash=?", (sec.token_hash(token or ""),)).fetchone()
            if r is None or r["used_at"] or r["revoked"] or now > r["expires_at"] or r["email"] != p.email:
                store.audit_append(c, now, p.user_id, r["workspace_id"] if r else None, "invite.rejected", None)
                bad = True
            else:
                bad = False
                cur = c.execute("SELECT role FROM memberships WHERE workspace_id=? AND user_id=?", (r["workspace_id"], p.user_id)).fetchone()
                if cur is None:
                    c.execute("INSERT INTO memberships(workspace_id,user_id,role,added_by,created_at) VALUES(?,?,?,?,?)", (r["workspace_id"], p.user_id, r["role"], r["created_by"], now))
                elif ROLES[r["role"]] > ROLES[cur["role"]]:
                    c.execute("UPDATE memberships SET role=? WHERE workspace_id=? AND user_id=?", (r["role"], r["workspace_id"], p.user_id))
                c.execute("UPDATE invites SET used_at=?, used_by=? WHERE id=?", (now, p.user_id, r["id"]))
                store.audit_append(c, now, p.user_id, r["workspace_id"], "invite.accept", r["id"], {"role": r["role"]})
        if bad:
            raise generic
        return r["workspace_id"]

    def set_policy(self, p: Principal, ws: str, allow_external_ai: bool) -> None:
        with self._tx() as c:
            self._require(c, p, ws, "owner")
            c.execute("UPDATE workspaces SET allow_external_ai=? WHERE id=?", (int(allow_external_ai), ws))
            self._audit(c, p, ws, "workspace.policy", ws, allow_external_ai=bool(allow_external_ai))

    def policy(self, p: Principal, ws: str) -> dict:
        with self._tx(False) as c:
            self._require(c, p, ws, "viewer")
            r = c.execute("SELECT allow_external_ai FROM workspaces WHERE id=?", (ws,)).fetchone()
        return {"allow_external_ai": bool(r["allow_external_ai"])}

    # ------------------------------------------------------------------ dataset repos
    def _blob_path(self, did: str, sha: str) -> Path:
        if not _SHA.match(sha) or not re.fullmatch(r"[0-9a-f]{32}", did):
            raise ValidationError("Invalid blob reference.")
        return self.root / "blobs" / did / f"{sha}.enc"

    def _write_blob(self, did: str, key: bytes, raw: bytes) -> str:
        sha = hashlib.sha256(raw).hexdigest()
        path = self._blob_path(did, sha)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not path.exists():
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(sec.seal(key, raw, f"{did}:{sha}".encode()))
        return sha

    def _seal_json(self, key: bytes, did: str, kind: str, obj) -> bytes:
        return sec.seal(key, _json(obj), f"{did}:{kind}".encode())

    def _open_json(self, key: bytes, did: str, kind: str, blob: bytes):
        return json.loads(sec.open_sealed(key, bytes(blob), f"{did}:{kind}".encode()))

    @staticmethod
    def _check_recipe(r: dict) -> dict:
        if not isinstance(r, dict) or not isinstance(r.get("steps", []), list) or len(r.get("steps", [])) > 500:
            raise ValidationError("Invalid recipe.")
        if len(_json(r)) > 1_000_000:
            raise ValidationError("Recipe is too large.")
        src = r.get("source") or {}
        if not _SHA.match(str(src.get("sha256", ""))):
            raise ValidationError("Recipe must reference a source file.")
        return r

    def create_dataset(self, p: Principal, ws: str, name: str, filename: str, raw: bytes, mapping: dict | None = None,
                       steps: list | None = None, message: str = "Initial upload") -> dict:
        name = self._clean(name, "Dataset name", 120)
        if len(raw) > LIMITS.max_upload_mb * 1024 * 1024:
            raise ValidationError(f"File is larger than {LIMITS.max_upload_mb} MB.")
        did, cid, now = uuid.uuid4().hex, uuid.uuid4().hex, self.clock()
        key = os.urandom(32)
        wrapped = self.keys.wrap(key, did.encode())
        try:
            with self._tx() as c:
                self._require(c, p, ws, "editor")
                sha = self._write_blob(did, key, raw)
                recipe = {"v": 1, "source": {"sha256": sha, "filename": (filename or "upload")[:200], "size": len(raw)}, "mapping": mapping, "steps": steps or []}
                c.execute("INSERT INTO datasets(id,workspace_id,name,created_by,created_at,wrapped_key,head_commit) VALUES(?,?,?,?,?,?,?)", (did, ws, name, p.user_id, now, wrapped, cid))
                c.execute("INSERT INTO commits(id,dataset_id,parent_id,author_id,message,created_at,recipe,rows,cols) VALUES(?,?,?,?,?,?,?,?,?)",
                          (cid, did, None, p.user_id, message[:300], now, self._seal_json(key, did, "recipe", recipe), None, None))
                self._audit(c, p, ws, "dataset.create", did, bytes=len(raw))
        except BaseException:
            shutil.rmtree(self.root / "blobs" / did, ignore_errors=True)
            raise
        return {"id": did, "commit": cid}

    def list_datasets(self, p: Principal, ws: str) -> list[dict]:
        with self._tx(False) as c:
            self._require(c, p, ws, "viewer")
            rows = c.execute("SELECT id, name, created_at, head_commit FROM datasets WHERE workspace_id=? ORDER BY name", (ws,)).fetchall()
        return [dict(r) for r in rows]

    def head(self, p: Principal, did: str) -> str:
        with self._tx(False) as c:
            return self._dataset(c, p, did)["head_commit"]

    def _commit_dict(self, key, did, r) -> dict:
        return {"id": r["id"], "parent": r["parent_id"], "author": r["author_name"] if "author_name" in r.keys() else r["author_id"], "message": r["message"],
                "time": r["created_at"], "rows": r["rows"], "cols": r["cols"], "recipe": self._open_json(key, did, "recipe", r["recipe"])}

    def get_commit(self, p: Principal, did: str, commit_id: str | None = None) -> dict:
        with self._tx(False) as c:
            d = self._dataset(c, p, did)
            r = c.execute("SELECT m.*, u.name author_name FROM commits m JOIN users u ON u.id=m.author_id WHERE m.id=? AND m.dataset_id=?", (commit_id or d["head_commit"], did)).fetchone()
            if r is None:
                raise NotFound("Commit not found.")
            return self._commit_dict(self._key(d), did, r)

    def history(self, p: Principal, did: str) -> list[dict]:
        with self._tx(False) as c:
            d = self._dataset(c, p, did)
            rows = {r["id"]: r for r in c.execute("SELECT m.*, u.name author_name FROM commits m JOIN users u ON u.id=m.author_id WHERE m.dataset_id=?", (did,))}
            out, cur = [], d["head_commit"]
            while cur and cur in rows:
                r = rows[cur]
                out.append({"id": r["id"], "parent": r["parent_id"], "author": r["author_name"], "message": r["message"], "time": r["created_at"], "rows": r["rows"], "cols": r["cols"]})
                cur = r["parent_id"]
        return out

    def read_source(self, p: Principal, did: str, sha: str) -> bytes:
        with self._tx(False) as c:
            d = self._dataset(c, p, did)
            key = self._key(d)
        path = self._blob_path(did, sha)
        if not path.exists():
            raise NotFound("Source file not found.")
        raw = sec.open_sealed(key, path.read_bytes(), f"{did}:{sha}".encode())
        if hashlib.sha256(raw).hexdigest() != sha:
            raise sec.IntegrityError("Source file does not match its fingerprint.")
        with self._tx() as c:
            self._audit(c, p, d["workspace_id"], "data.read", did)
        return raw

    def commit(self, p: Principal, did: str, message: str, recipe: dict, expected_head: str, rows: int | None = None, cols: int | None = None) -> str:
        message, recipe = self._clean(message, "Commit message", 300), self._check_recipe(recipe)
        cid, now = uuid.uuid4().hex, self.clock()
        with self._tx() as c:
            d = self._dataset(c, p, did, "editor")
            if d["head_commit"] != expected_head:
                raise ConflictError("Someone else changed this dataset since you opened it. Reload, or let the app re-apply your change on top.")
            if not self._blob_path(did, recipe["source"]["sha256"]).exists():
                raise ValidationError("The recipe references a source file that is not stored in this dataset.")
            c.execute("INSERT INTO commits(id,dataset_id,parent_id,author_id,message,created_at,recipe,rows,cols) VALUES(?,?,?,?,?,?,?,?,?)",
                      (cid, did, expected_head, p.user_id, message, now, self._seal_json(self._key(d), did, "recipe", recipe), rows, cols))
            c.execute("UPDATE datasets SET head_commit=? WHERE id=?", (cid, did))
            self._audit(c, p, d["workspace_id"], "dataset.commit", did, commit=cid)
        return cid

    def append_steps(self, p: Principal, did: str, steps: list, message: str, expected_head: str | None = None,
                     rows: int | None = None, cols: int | None = None) -> tuple[str, bool]:
        """Add steps on top of the latest recipe. If someone committed meanwhile, re-apply on top of their work (rebased=True)."""
        for _ in range(3):
            head = self.head(p, did)
            recipe = self.get_commit(p, did, head)["recipe"]
            recipe = {**recipe, "steps": list(recipe.get("steps", [])) + list(steps)}
            try:
                return self.commit(p, did, message, recipe, head, rows, cols), bool(expected_head and expected_head != head)
            except ConflictError:
                continue
        raise ConflictError("The dataset is changing too quickly. Try again.")

    def add_source_version(self, p: Principal, did: str, filename: str, raw: bytes, message: str, expected_head: str, keep_steps: bool = True) -> str:
        with self._tx(False) as c:
            d = self._dataset(c, p, did, "editor")
            key = self._key(d)
        cur = self.get_commit(p, did, d["head_commit"])["recipe"]
        sha = self._write_blob(did, key, raw)
        recipe = {**cur, "source": {"sha256": sha, "filename": (filename or "upload")[:200], "size": len(raw)}, "steps": cur.get("steps", []) if keep_steps else []}
        return self.commit(p, did, message, recipe, expected_head)

    def revert(self, p: Principal, did: str, to_commit: str, expected_head: str, message: str | None = None) -> str:
        """Non-destructive: creates a new commit whose recipe equals an older one. History is never rewritten."""
        old = self.get_commit(p, did, to_commit)
        return self.commit(p, did, message or f"Revert to {to_commit[:8]}: {old['message'][:80]}", old["recipe"], expected_head, old["rows"], old["cols"])

    def diff(self, p: Principal, did: str, a: str, b: str) -> dict:
        ra, rb = self.get_commit(p, did, a), self.get_commit(p, did, b)
        sa, sb = [_json(s) for s in ra["recipe"]["steps"]], [_json(s) for s in rb["recipe"]["steps"]]
        return {"steps_removed": [json.loads(s) for s in sa if s not in sb], "steps_added": [json.loads(s) for s in sb if s not in sa],
                "source_changed": ra["recipe"]["source"]["sha256"] != rb["recipe"]["source"]["sha256"],
                "rows": (ra["rows"], rb["rows"]), "cols": (ra["cols"], rb["cols"])}

    def delete_dataset(self, p: Principal, did: str) -> None:
        with self._tx() as c:
            d = self._dataset(c, p, did, "owner")
            c.execute("DELETE FROM datasets WHERE id=?", (did,))      # removes the wrapped key: the data is now unrecoverable
            self._audit(c, p, d["workspace_id"], "dataset.delete", did)
        shutil.rmtree(self.root / "blobs" / did, ignore_errors=True)

    # ------------------------------------------------------------------ dashboards
    def save_dashboard(self, p: Principal, did: str, name: str, spec: dict, dashboard_id: str | None = None, expected_version: int | None = None) -> dict:
        name, now = self._clean(name, "Dashboard name", 120), self.clock()
        with self._tx() as c:
            d = self._dataset(c, p, did, "editor")
            sealed = self._seal_json(self._key(d), did, "dashboard", spec)
            if dashboard_id is None:
                dash = uuid.uuid4().hex
                c.execute("INSERT INTO dashboards(id,dataset_id,name,spec,version,updated_by,updated_at) VALUES(?,?,?,?,?,?,?)", (dash, did, name, sealed, 1, p.user_id, now))
                ver = 1
            else:
                r = c.execute("SELECT version FROM dashboards WHERE id=? AND dataset_id=?", (dashboard_id, did)).fetchone()
                if r is None:
                    raise NotFound("Dashboard not found.")
                if expected_version is not None and r["version"] != expected_version:
                    raise ConflictError("Someone else edited this dashboard. Reload to see their changes.")
                dash, ver = dashboard_id, r["version"] + 1
                c.execute("UPDATE dashboards SET name=?, spec=?, version=?, updated_by=?, updated_at=? WHERE id=?", (name, sealed, ver, p.user_id, now, dash))
            self._audit(c, p, d["workspace_id"], "dashboard.save", dash, version=ver)
        return {"id": dash, "version": ver}

    def list_dashboards(self, p: Principal, did: str) -> list[dict]:
        with self._tx(False) as c:
            self._dataset(c, p, did)
            rows = c.execute("SELECT id,name,version,updated_at FROM dashboards WHERE dataset_id=? ORDER BY name", (did,)).fetchall()
        return [dict(r) for r in rows]

    def load_dashboard(self, p: Principal, did: str, dashboard_id: str) -> dict:
        with self._tx(False) as c:
            d = self._dataset(c, p, did)
            r = c.execute("SELECT * FROM dashboards WHERE id=? AND dataset_id=?", (dashboard_id, did)).fetchone()
            if r is None:
                raise NotFound("Dashboard not found.")
            return {"id": r["id"], "name": r["name"], "version": r["version"], "spec": self._open_json(self._key(d), did, "dashboard", r["spec"])}

    def delete_dashboard(self, p: Principal, did: str, dashboard_id: str) -> None:
        with self._tx() as c:
            d = self._dataset(c, p, did, "editor")
            c.execute("DELETE FROM dashboards WHERE id=? AND dataset_id=?", (dashboard_id, did))
            self._audit(c, p, d["workspace_id"], "dashboard.delete", dashboard_id)

    # ------------------------------------------------------------------ audit and key management
    def audit_log(self, p: Principal, ws: str, limit: int = 200) -> list[dict]:
        with self._tx(False) as c:
            self._require(c, p, ws, "owner")
            rows = c.execute("SELECT a.id, a.ts, a.action, a.target, a.detail, u.email actor FROM audit a LEFT JOIN users u ON u.id=a.actor "
                             "WHERE a.workspace_id=? ORDER BY a.id DESC LIMIT ?", (ws, int(limit))).fetchall()
        return [dict(r) for r in rows]

    def verify_audit(self) -> tuple[bool, int | None]:
        with self._tx(False) as c:
            return store.audit_verify(c)

    def rotate_master_key(self, new_key: bytes) -> int:
        new = sec.KeyRing(new_key)
        n = 0
        with self._tx() as c:
            for r in c.execute("SELECT id, wrapped_key FROM datasets").fetchall():
                dk = self.keys.unwrap(r["wrapped_key"], r["id"].encode())
                c.execute("UPDATE datasets SET wrapped_key=? WHERE id=?", (new.wrap(dk, r["id"].encode()), r["id"]))
                n += 1
            store.audit_append(c, self.clock(), None, None, "keys.rotate", None, {"datasets": n})
        self.keys = new
        kf = self.root / "master.key"
        if kf.exists() and not os.getenv("INSIGHTFLOW_MASTER_KEY"):
            kf.write_text(new.export())
            os.chmod(kf, 0o600)
        return n
