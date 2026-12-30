import pytest
from backend.services.local_chroma import persistent


@pytest.mark.parametrize(
    "key", ["CHROMA_SERVER_HOST", "CHROMA_API_IMPL", "CHROMA_CLIENT_AUTH_PROVIDER"]
)
def test_no_remote_or_custom_provider(tmp_path, monkeypatch, key):
    monkeypatch.setenv(key, "remote.invalid")
    with pytest.raises(RuntimeError, match="embedded"):
        persistent(tmp_path)
    assert not list(tmp_path.iterdir())


def test_embedded_settings_ignore_dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("CHROMA_SERVER_HOST=remote.invalid\n")
    with persistent(tmp_path / "index") as db:
        assert db.get_settings().chroma_server_host is None
        assert not db.get_settings().anonymized_telemetry
