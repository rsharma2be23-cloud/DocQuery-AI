def track(metrics, fingerprint):
    """Optional local-only tracking. Never use an ambient tracking URI."""
    import mlflow
    from pathlib import Path

    path = Path(".phase1/mlflow.db").resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + path.as_posix())
    with mlflow.start_run():
        mlflow.set_tag("input_sha256", fingerprint)
        mlflow.log_metrics(
            {k.replace("@", "_at_"): v for k, v in metrics.items() if isinstance(v, (float, int))}
        )
