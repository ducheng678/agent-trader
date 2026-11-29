"""Separate signer process for the Hyperliquid signing key (blueprint SAFE-03).

- :mod:`.daemon`: the signer daemon (``python -m market_agent.execution.signer``),
  the only process that holds the key;
- :mod:`.policy`: what it signs (known action types; halt and hard caps for
  risk-increasing actions; exits and cancels always);
- :mod:`.client`: ``RemoteSigner`` and the gateway's exchange client used by
  the trading process when ``HL_SIGNER=remote``;
- :mod:`.protocol`: the newline-delimited JSON wire format over the socket.
"""

from market_agent.execution.signer.client import RemoteSigner, RemoteSignerError, signer_mode
from market_agent.execution.signer.policy import ActionClass, ActionRefused, SignerPolicy, classify_action

__all__ = [
    "ActionClass",
    "ActionRefused",
    "RemoteSigner",
    "RemoteSignerError",
    "SignerPolicy",
    "classify_action",
    "signer_mode",
]
