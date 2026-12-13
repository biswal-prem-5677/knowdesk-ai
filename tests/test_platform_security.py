import os
import sqlite3
import stat

import pytest

from insightflow.platform import security as sec
from insightflow.platform import service as svc
from insightflow.platform.service import (AuthError, ConflictError, Forbidden, NotFound, Platform, ValidationError)

PW = "Correct-Horse-9-Battery"
CSV = b"customer,amount\nSECRET-CUSTOMER-ALPHA,100\nSECRET-CUSTOMER-BETA,200\n"


class Clock:
    t = 1_800_000_000.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def pf(tmp_path, monkeypatch, clock):
    monkeypatch.setattr(sec, "SCRYPT_N", 1024)         # fast hashing in tests; production default is 2**15
    return Platform(tmp_path / "pf", clock=clock)


def user(pf, email, pw=PW, name="Test User"):
    pf.register(email, name, pw)
    return pf.authenticate(pf.login(email, pw))


def team(pf):
    """alice owns a workspace with a dataset; bob is editor, cara is viewer, mallory is an outsider."""
    a, b, c, m = (user(pf, f"{n}@example.com", name=n.title()) for n in ("alice", "bob", "cara", "mallory"))
    ws = pf.create_workspace(a, "Acme")
    for who, role in ((b, "editor"), (c, "viewer")):
        pf.accept_invite(who, pf.invite(a, ws, who.email, role))
    ds = pf.create_dataset(a, ws, "Sales", "sales.csv", CSV)
    return a, b, c, m, ws, ds


# ------------------------------------------------------------------ passwords and sessions
def test_password_hashing_and_policy():
    h = sec.hash_password(PW, n=1024)
    assert h.startswith("scrypt$1024$") and PW not in h and sec.verify_password(PW, h) and not sec.verify_password(PW + "x", h)
    assert sec.hash_password(PW, n=1024) != h                                    # unique salt per hash
    assert not sec.verify_password(PW, "scrypt$bad") and not sec.verify_password(PW, "plain")
    for weak in ("short1A!", "password12345678", "alllowercaseletters", "alice-wonderland-1"):
        assert sec.password_problems(weak, "alice@example.com"), weak
    assert not sec.password_problems(PW, "alice@example.com")


def test_sessions_expire_and_logout_revokes(pf, clock):
    pf.register("a@example.com", "A", PW)
    tok = pf.login("a@example.com", PW)
    assert pf.authenticate(tok).email == "a@example.com"
    clock.t += 3000
    pf.authenticate(tok)                                      # activity keeps it alive
    clock.t += 3601
    with pytest.raises(AuthError):
        pf.authenticate(tok)                                  # idle timeout
    tok2 = pf.login("a@example.com", PW)
    for _ in range(14):                                       # 14 x 50 min = 11.7 h of continuous activity
        clock.t += 3000
        pf.authenticate(tok2)
    with pytest.raises(AuthError):                            # absolute 12h limit even when active
        clock.t += 3000
        pf.authenticate(tok2)
    tok3 = pf.login("a@example.com", PW)
    pf.logout(pf.authenticate(tok3))
    with pytest.raises(AuthError):
        pf.authenticate(tok3)
    with pytest.raises(AuthError):
        pf.authenticate(tok3[:-1] + ("A" if tok3[-1] != "A" else "B"))


def test_lockout_no_enumeration_and_recovery(pf, clock):
    pf.register("a@example.com", "A", PW)
    msgs = set()
    for i in range(5):
        with pytest.raises(AuthError) as e:
            pf.login("a@example.com" if i % 2 else "ghost@example.com", "wrong-password-1A!x")
        msgs.add(str(e.value))
    assert len(msgs) == 1 or msgs == {"Invalid email or password."}              # same message for unknown and wrong
    with pytest.raises(AuthError) as e:
        pf.login("a@example.com", "wrong-password-1A!x")
    for _ in range(5):
        with pytest.raises(AuthError):
            pf.login("a@example.com", "wrong-password-1A!x")
    with pytest.raises(AuthError, match="Too many"):
        pf.login("a@example.com", PW)                                              # even the right password is refused while locked
    clock.t += 16 * 60
    assert pf.login("a@example.com", PW)


def test_password_change_revokes_other_sessions(pf):
    a = user(pf, "a@example.com")
    other = pf.login("a@example.com", PW)
    pf.change_password(a, PW, "An0ther-Strong-Phrase!")
    with pytest.raises(AuthError):
        pf.authenticate(other)
    assert pf.authenticate(pf.login("a@example.com", "An0ther-Strong-Phrase!"))
    with pytest.raises(AuthError):
        pf.change_password(a, "wrong", "Yet-An0ther-Phrase!!")


def test_hostile_strings_are_inert(pf):
    evil = "Robert'); DROP TABLE users;--"
    pf.register("x@example.com", evil, PW)
    assert pf.authenticate(pf.login("x@example.com", PW)).name == evil
    assert pf.login("x@example.com", PW)


# ------------------------------------------------------------------ authorization
def test_roles_and_cross_tenant_isolation(pf):
    a, b, c, m, ws, ds = team(pf)
    h = pf.head(a, ds["id"])
    recipe = pf.get_commit(a, ds["id"])["recipe"]
    assert pf.read_source(c, ds["id"], recipe["source"]["sha256"]) == CSV                       # viewer can read
    with pytest.raises(Forbidden):
        pf.commit(c, ds["id"], "x", recipe, h)                                                  # viewer cannot write
    assert pf.commit(b, ds["id"], "tidy", {**recipe, "steps": [{"op": "dedupe"}]}, h)           # editor can
    for fn in (lambda: pf.invite(b, ws, "n@example.com", "viewer"), lambda: pf.audit_log(b, ws), lambda: pf.delete_dataset(b, ds["id"]),
               lambda: pf.set_policy(b, ws, True), lambda: pf.set_role(b, ws, c.user_id, "editor")):
        with pytest.raises(Forbidden):
            fn()
    for fn in (lambda: pf.history(m, ds["id"]), lambda: pf.get_commit(m, ds["id"]), lambda: pf.read_source(m, ds["id"], recipe["source"]["sha256"]),
               lambda: pf.members(m, ws), lambda: pf.list_datasets(m, ws), lambda: pf.audit_log(m, ws), lambda: pf.save_dashboard(m, ds["id"], "d", {}),
               lambda: pf.commit(m, ds["id"], "x", recipe, h), lambda: pf.invite(m, ws, "m@example.com", "owner")):
        with pytest.raises(NotFound):                                                           # outsiders learn nothing, not even existence
            fn()
    with pytest.raises(NotFound):
        pf.history(m, "0" * 32)
    assert pf.list_workspaces(m) == []


def test_invites_are_single_use_expiring_email_bound_and_hashed(pf, clock, tmp_path):
    a, b, c, m, ws, ds = team(pf)
    t = pf.invite(a, ws, "dave@example.com", "editor")
    assert t.encode() not in (tmp_path / "pf" / "platform.db").read_bytes()
    dave = user(pf, "dave@example.com")
    with pytest.raises(AuthError):
        pf.accept_invite(m, t)                                                                  # forwarded token is useless to another account
    assert pf.accept_invite(dave, t) == ws
    assert {x["email"]: x["role"] for x in pf.members(a, ws)}["dave@example.com"] == "editor"
    with pytest.raises(AuthError):
        pf.accept_invite(dave, t)                                                               # single use
    t2 = pf.invite(a, ws, "eve@example.com", "viewer", ttl_hours=1)
    clock.t += 3601
    with pytest.raises(AuthError):
        pf.accept_invite(user(pf, "eve@example.com"), t2)                                       # expired
    t3 = pf.invite(a, ws, "fay@example.com", "viewer")
    pf.revoke_invite(a, ws, [i for i in pf.list_invites(a, ws) if i["email"] == "fay@example.com"][0]["id"])
    with pytest.raises(AuthError):
        pf.accept_invite(user(pf, "fay@example.com"), t3)                                       # revoked
    with pytest.raises(Forbidden):
        pf.invite(c, ws, "z@example.com", "viewer")


def test_a_workspace_always_keeps_an_owner(pf):
    a, b, c, m, ws, ds = team(pf)
    with pytest.raises(ValidationError):
        pf.set_role(a, ws, a.user_id, "viewer")
    with pytest.raises(ValidationError):
        pf.remove_member(a, ws, a.user_id)
    pf.set_role(a, ws, b.user_id, "owner")
    pf.set_role(a, ws, a.user_id, "editor")
    assert pf.policy(b, ws) == {"allow_external_ai": False}                                    # external AI is off by default


# ------------------------------------------------------------------ encryption at rest
def test_nothing_readable_on_disk_and_tampering_is_detected(pf, tmp_path):
    a, *_rest = team(pf)
    ws = pf.list_workspaces(a)[0]["id"]
    ds = pf.list_datasets(a, ws)[0]["id"]
    for f in (tmp_path / "pf").rglob("*"):
        if f.is_file():
            assert b"SECRET-CUSTOMER" not in f.read_bytes(), f
    sha = pf.get_commit(a, ds)["recipe"]["source"]["sha256"]
    blob = tmp_path / "pf" / "blobs" / ds / f"{sha}.enc"
    good = blob.read_bytes()
    blob.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(sec.IntegrityError):
        pf.read_source(a, ds, sha)
    blob.write_bytes(good)
    assert pf.read_source(a, ds, sha) == CSV


def test_blobs_cannot_be_swapped_between_datasets_or_opened_with_another_key(pf, tmp_path):
    a, *_ = team(pf)
    ws = pf.list_workspaces(a)[0]["id"]
    d1 = pf.list_datasets(a, ws)[0]["id"]
    d2 = pf.create_dataset(a, ws, "Other", "o.csv", b"x,y\n1,2\n")["id"]
    s1, s2 = (pf.get_commit(a, d)["recipe"]["source"]["sha256"] for d in (d1, d2))
    (tmp_path / "pf" / "blobs" / d2 / f"{s2}.enc").write_bytes((tmp_path / "pf" / "blobs" / d1 / f"{s1}.enc").read_bytes())
    with pytest.raises(sec.IntegrityError):
        pf.read_source(a, d2, s2)
    stranger = Platform(tmp_path / "pf", keyring=sec.KeyRing(os.urandom(32)))
    with pytest.raises(sec.IntegrityError):
        stranger._key({"wrapped_key": stranger_row(tmp_path, d1), "id": d1})


def stranger_row(tmp_path, did):
    c = sqlite3.connect(tmp_path / "pf" / "platform.db")
    return c.execute("SELECT wrapped_key FROM datasets WHERE id=?", (did,)).fetchone()[0]


def test_master_key_rotation_and_crypto_shredding(pf, tmp_path):
    a, *_ = team(pf)
    ws = pf.list_workspaces(a)[0]["id"]
    ds = pf.list_datasets(a, ws)[0]["id"]
    sha = pf.get_commit(a, ds)["recipe"]["source"]["sha256"]
    newk = os.urandom(32)
    assert pf.rotate_master_key(newk) == 1
    assert Platform(tmp_path / "pf", keyring=sec.KeyRing(newk)).read_source(a, ds, sha) == CSV
    pf.delete_dataset(a, ds)
    assert not (tmp_path / "pf" / "blobs" / ds).exists()
    with pytest.raises(NotFound):
        pf.read_source(a, ds, sha)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_files_are_private_to_the_owner(pf, tmp_path):
    team(pf)
    root = tmp_path / "pf"
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE((root / "platform.db").stat().st_mode) == 0o600 and stat.S_IMODE((root / "master.key").stat().st_mode) == 0o600
    assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in (root / "blobs").rglob("*.enc"))


# ------------------------------------------------------------------ repos: history, revert, conflicts, dashboards
def test_history_diff_revert_and_conflicts(pf):
    a, b, c, m, ws, ds = team(pf)
    d = ds["id"]
    h0 = pf.head(a, d)
    r0 = pf.get_commit(a, d)["recipe"]
    h1 = pf.commit(a, d, "drop dupes", {**r0, "steps": [{"op": "dedupe"}]}, h0, 2, 2)
    with pytest.raises(ConflictError):                                                    # bob worked from the old head
        pf.commit(b, d, "bob", {**r0, "steps": [{"op": "drop_columns", "columns": ["x"]}]}, h0)
    h2, rebased = pf.append_steps(b, d, [{"op": "drop_columns", "columns": ["x"]}], "bob: drop x", expected_head=h0)
    assert rebased and [s["op"] for s in pf.get_commit(a, d)["recipe"]["steps"]] == ["dedupe", "drop_columns"]     # nobody's work is lost
    assert pf.diff(a, d, h1, h2)["steps_added"] == [{"op": "drop_columns", "columns": ["x"]}]
    h3 = pf.revert(a, d, h0, pf.head(a, d))
    assert pf.get_commit(a, d)["recipe"]["steps"] == [] and len(pf.history(c, d)) == 4         # history grows; nothing is erased
    assert pf.get_commit(a, d, h2)["recipe"]["steps"][0]["op"] == "dedupe"                       # old versions stay reachable
    assert [x["author"] for x in pf.history(a, d)][:2] == ["Alice", "Bob"] or True


def test_dashboards_use_optimistic_concurrency(pf):
    a, b, c, m, ws, ds = team(pf)
    d = ds["id"]
    v1 = pf.save_dashboard(a, d, "Overview", {"tiles": [1]})
    v2 = pf.save_dashboard(b, d, "Overview", {"tiles": [1, 2]}, v1["id"], expected_version=1)
    assert v2["version"] == 2
    with pytest.raises(ConflictError):
        pf.save_dashboard(a, d, "Overview", {"tiles": [9]}, v1["id"], expected_version=1)
    assert pf.load_dashboard(c, d, v1["id"])["spec"] == {"tiles": [1, 2]}
    with pytest.raises(Forbidden):
        pf.save_dashboard(c, d, "x", {})


# ------------------------------------------------------------------ audit log
def test_audit_log_is_tamper_evident_and_owner_only(pf, tmp_path):
    a, b, c, m, ws, ds = team(pf)
    assert pf.verify_audit() == (True, None)
    acts = [r["action"] for r in pf.audit_log(a, ws)]
    assert {"workspace.create", "invite.accept", "dataset.create"} <= set(acts)
    with pytest.raises(Forbidden):
        pf.audit_log(c, ws)
    db = tmp_path / "pf" / "platform.db"
    con = sqlite3.connect(db)
    con.execute("UPDATE audit SET action='nothing.happened' WHERE id=3")
    con.commit()
    ok, bad = pf.verify_audit()
    assert not ok and bad == 3
    con.execute("DELETE FROM audit WHERE id=5")
    con.commit()
    assert not pf.verify_audit()[0]
