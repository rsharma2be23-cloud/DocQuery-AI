"""Streamlit AppTest smoke test for frontend/app.py.

This is the regression test for the Phase 1 critical bug found in the
audit: `st.session_state.all_chunks` / `all_metadatas` being read before
initialization, which raised AttributeError on every "Process & Build
Memory" click. A cold run of the app (no PDF uploaded yet) must not raise
any exception, and the session-state keys the upload handler depends on
must exist immediately.

Full PDF upload can't be simulated through AppTest's file_uploader (it
does not support injecting file bytes), so the actual ingestion flow is
covered by tests/test_integration_pipeline.py instead. This test targets
exactly the class of bug that broke the UI: uninitialized session state
raising on first access.
"""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(__file__), "..", "frontend", "app.py")


def test_app_loads_without_exception_on_cold_start():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception, f"Cold start raised: {[str(e) for e in at.exception]}"


def test_app_initializes_required_session_state_keys():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    for key in ("db_ready", "chat_history", "active_documents", "all_chunks", "all_metadatas"):
        assert key in at.session_state, f"session_state.{key} was not initialized on cold start"
    assert at.session_state["all_chunks"] == []
    assert at.session_state["all_metadatas"] == []


def test_app_shows_upload_prompt_before_processing():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    info_texts = " ".join(i.value for i in at.info)
    assert "upload" in info_texts.lower()
