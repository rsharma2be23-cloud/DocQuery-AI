from concurrent.futures import ThreadPoolExecutor
from backend.services import vector_store as vs


def test_isolated_handles(tmp_path, monkeypatch):
    monkeypatch.setattr(vs, "Chroma", lambda **kw: object())
    vs.invalidate_handles()
    model = object()
    with ThreadPoolExecutor(max_workers=4) as pool:
        handles = list(pool.map(lambda _: vs.handle("a", "c", model), range(16)))
    assert len(set(map(id, handles))) == 1
    assert vs.handle("b", "c", model) is not handles[0]
    vs.invalidate_handles()
    assert vs.handle("a", "c", model) is not handles[0]
