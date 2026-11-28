"""Operational plumbing for the trader and watcher processes.

``structured_logging``  JSON-lines logs, trace IDs and secret redaction (OBS-01).
``metrics``             Thread-safe Prometheus registry (OBS-03).
``status_server``       ``/healthz`` and ``/metrics`` on 127.0.0.1 (OBS-03).
``trader_metrics``      Hook functions the trading loop calls.
``watcher_metrics``     Per-source metrics for the watcher fleet.

Nothing here imports the trading stack at module load, so any process can use
it without pulling in the exchange client or the model SDKs.
"""
