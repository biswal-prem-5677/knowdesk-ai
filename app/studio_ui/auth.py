"""Sign in / create account. Errors never reveal whether an email exists; passwords are checked against a policy."""
from __future__ import annotations

import streamlit as st

from insightflow.platform.service import AuthError, PlatformError, ValidationError

from . import core


def render_auth() -> None:
    pf = core.platform()
    st.markdown("<p class='if-brand' style='font-size:2.2rem'>InsightFlow Studio</p><p class='if-tag'>Private by design: every dataset is encrypted, versioned and access-controlled.</p>", unsafe_allow_html=True)
    left, _ = st.columns([1.3, 1])
    with left:
        tab_in, tab_up = st.tabs(["Sign in", "Create account"])
        with tab_in:
            email = st.text_input("Email", key="login_email")
            pw = st.text_input("Password", type="password", key="login_pw")
            if st.button("Sign in", type="primary", key="login_submit"):
                try:
                    st.session_state["token"] = pf.login(email, pw)
                    st.rerun()
                except AuthError as e:
                    st.error(str(e))
        with tab_up:
            name = st.text_input("Your name", key="reg_name")
            email2 = st.text_input("Email", key="reg_email")
            pw1 = st.text_input("Password (12+ characters)", type="password", key="reg_pw")
            pw2 = st.text_input("Repeat password", type="password", key="reg_pw2")
            if st.button("Create account", key="reg_submit"):
                if pw1 != pw2:
                    st.error("The passwords do not match.")
                else:
                    try:
                        pf.register(email2, name, pw1)
                        st.session_state["token"] = pf.login(email2, pw1)
                        st.rerun()
                    except (ValidationError, PlatformError) as e:
                        st.error(str(e))
        st.caption("Passwords are hashed with scrypt and never stored or logged. Sessions expire after 60 minutes of inactivity. Repeated failed sign-ins lock the account for 15 minutes.")
