"""Team & security: members and roles, invites, workspace policy, tamper-evident audit log, account security."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from insightflow.platform.service import PlatformError
from ui import common as C

from . import core


def render_team(p) -> None:
    S, pf = st.session_state, core.platform()
    ws = S["ws"]
    is_owner = S.get("role") == "owner"
    C.page_header("Team & security", "Who can see your data, and what has happened to it", "Access is per workspace: viewers read, editors change data and dashboards, owners manage people and policy.")
    st.markdown("**Members**")
    mem = pf.members(p, ws)
    C.show_df(pd.DataFrame(mem)[["name", "email", "role"]].rename(columns={"name": "Name", "email": "Email", "role": "Role"}))
    if is_owner:
        a, b, c = st.columns([2, 1, 1])
        who = a.selectbox("Change a member's role", [m["user_id"] for m in mem], format_func=lambda i: next(m["email"] for m in mem if m["user_id"] == i), key="role_who")
        new = b.selectbox("New role", ["viewer", "editor", "owner"], key="role_new")
        if c.button("Update role", key="role_go"):
            try:
                pf.set_role(p, ws, who, new)
                st.rerun()
            except PlatformError as e:
                st.error(str(e))
        if st.button("Remove the selected member", key="mem_rm"):
            try:
                pf.remove_member(p, ws, who)
                st.rerun()
            except PlatformError as e:
                st.error(str(e))
        st.markdown("**Invite someone**")
        i1, i2, i3 = st.columns([2, 1, 1])
        em = i1.text_input("Their email", key="inv_email")
        rl = i2.selectbox("Role", ["viewer", "editor", "owner"], key="inv_role")
        if i3.button("Create invite", key="inv_go", disabled=not em.strip()):
            try:
                S["new_invite"] = pf.invite(p, ws, em, rl)
            except PlatformError as e:
                st.error(str(e))
        if S.get("new_invite"):
            st.success("Invite created. This code is shown once; send it over a secure channel. It works only for that email address, once, within 72 hours.")
            st.code(S["new_invite"])
        inv = [i for i in pf.list_invites(p, ws) if not i["used_at"] and not i["revoked"] and i["expires_at"] > time.time()]
        if inv:
            st.caption("Pending invites")
            for i in inv:
                x, y = st.columns([3, 1])
                x.write(f"{i['email']} · {i['role']} · expires {time.strftime('%d %b %H:%M', time.localtime(i['expires_at']))}")
                if y.button("Revoke", key=f"rv_{i['id']}"):
                    pf.revoke_invite(p, ws, i["id"])
                    st.rerun()
        st.markdown("**Workspace policy**")
        cur = pf.policy(p, ws)["allow_external_ai"]
        new_pol = st.toggle("Allow external AI models for this workspace", cur, key="pol_ai", help="Off by default. Studio's built-in assistant runs fully on this server and never sends data out. This switch is the gate any future AI connector must respect.")
        if new_pol != cur:
            pf.set_policy(p, ws, new_pol)
            st.rerun()
        st.markdown("**Audit log**")
        log = pf.audit_log(p, ws, 300)
        C.show_df(pd.DataFrame([{"When": time.strftime("%d %b %H:%M:%S", time.localtime(r["ts"])), "Who": r["actor"] or "system", "Action": r["action"], "Target": (r["target"] or "")[:12]} for r in log]))
        if st.button("Verify the log has not been tampered with", key="audit_verify"):
            ok, bad = pf.verify_audit()
            (st.success("Integrity verified: every record matches its hash chain.") if ok else st.error(f"The log has been altered at record {bad}."))
    else:
        st.info("Owners manage members, invites, policy and the audit log.")
    st.markdown("**Your account**")
    with st.expander("Change password"):
        old = st.text_input("Current password", type="password", key="pw_old")
        n1 = st.text_input("New password (12+ characters)", type="password", key="pw_new")
        if st.button("Change password", key="pw_go"):
            try:
                pf.change_password(p, old, n1)
                st.success("Password changed. Your other sessions were signed out.")
            except PlatformError as e:
                st.error(str(e))
    with st.expander("How your data is protected"):
        st.markdown("- **Encryption at rest:** AES-256-GCM with a separate key per dataset, wrapped by a master key. Files on disk contain no readable data.\n- **Access control:** every action checks your role; other workspaces' data is invisible, not merely forbidden.\n"
                    "- **Passwords:** scrypt hashes. Lockout after 5 failed attempts. Sessions expire after 60 idle minutes or 12 hours.\n- **Versioning:** nothing is overwritten; every change is a restorable version.\n"
                    "- **Audit:** a hash-chained log makes after-the-fact edits detectable.\n- **Queries:** read-only, parameterised, time-limited.\n- **Not covered here:** transport encryption (serve behind HTTPS), SSO/MFA, and an independent security audit. See docs/SECURITY.md.")
