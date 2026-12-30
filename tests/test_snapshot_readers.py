from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from backend.services import snapshots, branches
from backend.workspaces import Workspaces


def test_writer_drains_late_native_branch():
    gate = snapshots.Readers()
    started, finish, published = Event(), Event(), Event()

    def branch():
        started.set()
        assert finish.wait(5)

    def write():
        with gate.publish():
            published.set()

    with ThreadPoolExecutor(2) as pool:
        with gate.read(object()):
            task = branches.submit(branch)
            assert started.wait(2)
        try:
            writer = pool.submit(write)
            assert not published.wait(0.1)
            assert gate.readers == 1
        finally:
            finish.set()
        task.result(3)
        writer.result(3)
        assert published.is_set() and gate.readers == 0


def test_concurrent_snapshots_block_publication_and_release_on_error(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DOCQUERY_READERS", "shared")
    store = Workspaces(tmp_path)
    generation = "a" * 32
    directory = store.location("alpha", generation)
    directory.mkdir(parents=True)
    (directory / "snapshot.json").write_text("{}")
    with store.db() as db:
        db.execute("INSERT INTO live VALUES (?,?)", ("alpha", generation))

    def read():
        with store.snapshot("alpha") as (index, data):
            data["mutated"] = True
            return index

    try:
        with ThreadPoolExecutor(2) as pool:
            with pytest.raises(ValueError):
                with store.snapshot("alpha") as (_, data):
                    assert pool.submit(read).result(3) == generation
                    assert "mutated" not in data
                    upload = pool.submit(store.document, "alpha", "second.pdf", b"data")
                    assert pool.submit(
                        store.document, "beta", "second.pdf", b"data"
                    ).result(3)
                    assert not upload.done()
                    raise ValueError
            assert upload.result(3)
    finally:
        store.close()


def test_client_budget_never_evicts_active(monkeypatch):
    import chromadb

    closed = []

    class Client:
        def __init__(self, path, settings):
            assert settings.chroma_server_host is None
            self.path = path

        def close(self):
            closed.append(self.path)

    monkeypatch.setattr(chromadb, "PersistentClient", Client)
    pool = snapshots.Clients(1)
    with pool.acquire("alpha") as first:
        with pool.acquire("beta"):
            assert not closed
        assert closed == ["beta"]
        with pool.acquire("alpha") as other:
            assert first is other
    pool.close()
    assert closed == ["beta", "alpha"]
