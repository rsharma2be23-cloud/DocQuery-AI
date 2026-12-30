"""Storage for the private API must stay embedded in the workspace owner."""


def persistent(path):
    import chromadb
    from chromadb.config import Settings

    settings = Settings(_env_file=None, anonymized_telemetry=False)
    # Refuse server endpoints and environment-selected provider classes.
    if (
        settings.chroma_server_host is not None
        or any(
            getattr(settings, key) != field.default
            for key, field in Settings.model_fields.items()
            if key.endswith(("_impl", "_provider"))
        )
        or settings.chroma_api_impl != "chromadb.api.rust.RustBindingsAPI"
    ):
        raise RuntimeError("Only embedded Chroma with built-in providers is supported")
    return chromadb.PersistentClient(path=str(path), settings=settings)
