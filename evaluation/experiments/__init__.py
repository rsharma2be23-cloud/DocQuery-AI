def track(metrics, fingerprint, *, tags=None):
    """Optional local-only tracking. Never use an ambient tracking URI."""
    import mlflow
    from pathlib import Path

    path = Path(".phase1/mlflow.db").resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + path.as_posix())
    with mlflow.start_run():
        mlflow.set_tag("input_sha256", fingerprint)
        if tags:
            mlflow.set_tags(tags)
        mlflow.log_metrics(
            {
                k.replace("@", "_at_"): v
                for k, v in metrics.items()
                if isinstance(v, (float, int))
            }
        )
        return mlflow.active_run().info.run_id
