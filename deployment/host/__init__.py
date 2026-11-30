"""Reference Harness host for the governed workflow (blueprint AGT-01).

``create_bindings`` is the factory named by
``MARKET_AGENT_HARNESS_HOST_FACTORY=deployment.host:create_bindings``. See
``docs/harness-host-factory.md`` for what each part does and what production
must replace (key service signer, trusted keys, calibrated artifact, shared
event store).
"""

from __future__ import annotations

from typing import Any


def create_bindings(**kwargs: Any) -> Any:
    from deployment.host.bindings import create_bindings as build

    return build(**kwargs)


__all__ = ["create_bindings"]
