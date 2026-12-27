from threading import Event
from time import sleep
import pytest
from backend.services.branches import dispatch
from backend.services.scope import generation, scoped


@pytest.mark.parametrize("mode", ["serial", "thread", "async"])
def test_branch_scope_and_failure(mode, tmp_path):
    with generation(tmp_path):
        d, s, info = dispatch(lambda: scoped("p"), lambda: 1 / 0, mode)
        assert d == str(tmp_path / "p") and not s and "bm25_error" in info


def test_deadline_and_cancel():
    d, s, info = dispatch(lambda: sleep(0.1), lambda: 42, "thread", 0.04)
    assert s == 42 and info["dense_error"] == "TimeoutError"
    e = Event()
    e.set()
    assert (
        dispatch(lambda: 1, lambda: 2, "thread", cancel=e)[2]["bm25_error"]
        == "CancelledError"
    )
