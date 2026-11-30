"""The privileged halt helper: the only way an operator requests or approves a resume in production.

Operators never run the halt-control steps as themselves and never as an
arbitrary command of the service user. One sudoers rule lets each operator
run exactly this helper, through a root-owned wrapper, as the trader's
service user (deploy/README.md, ops/runbooks/trading-halted.md)::

    sudo -u agent-trader /usr/local/sbin/agent-trader-halt status
    sudo -u agent-trader /usr/local/sbin/agent-trader-halt request --reason "cause fixed" --operator alice
    sudo -u agent-trader /usr/local/sbin/agent-trader-halt approve resume-1a2b3c4d5e6f --operator bob
    sudo -u agent-trader /usr/local/sbin/agent-trader-halt list

What the helper guarantees:

* **Who is acting comes from the kernel.** The caller's audit login uid
  (``/proc/self/loginuid``) survives ``sudo``; it is mapped to an operator
  through ``os_users`` in the committed registry (``ops/operators.json``).
  ``SUDO_USER`` is never read, there is no token-file option and no option
  that points at another registry or configuration file.
* **Requests and approvals are signed** with the halt-control key
  (``HALT_CONTROL_KEY_FILE``), owner-only for the service user. Operators
  cannot read it, so a request or approval they wrote or edited by hand is
  refused.
* **Two people:** the approver is another registered operator with another
  login uid; :class:`market_agent.execution.halt_control.HaltControl` checks
  it and journals every step.
* **Configuration from root-owned files only.** sudo resets the environment;
  the helper loads :data:`HELPER_ENV_FILES` (the same files the systemd units
  load), each of which must be owned by root and not writable by group or
  others. ``python -I`` ignores ``PYTHON*`` variables and the user site.

``halt`` is not here: halting only tightens, any operator may run
``python -m market_agent.execution halt`` as the service user or call the
authenticated API.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any, MutableMapping, Optional, Sequence

from market_agent.execution.halt_control import (
    DEFAULT_RESUME_TTL_SECONDS,
    HaltControl,
    HaltControlError,
    authenticate,
)
from market_agent.execution.risk_guard import HaltSwitch, halt_path_from_env
from market_agent.ops.invoker_identity import InvokerIdentity

#: Root-owned environment files the helper loads (later files override earlier ones).
HELPER_ENV_FILES: tuple[str, ...] = ("/etc/agent-trader/agent-trader.env", "/etc/agent-trader/stage.env")


class HelperConfigError(RuntimeError):
    """A helper configuration file is not safe to load."""


def _parse_env_line(line: str) -> Optional[tuple[str, str]]:
    text = line.strip()
    if not text or text.startswith("#") or "=" not in text:
        return None
    name, value = text.split("=", 1)
    name = name.strip()
    if name.startswith("export "):
        name = name[len("export "):].strip()
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return (name, value) if name.isidentifier() else None


def load_root_env_files(paths: Sequence[str | os.PathLike[str]], environ: MutableMapping[str, str], *,
                        require_root: bool = True) -> list[str]:
    """Load ``KEY=VALUE`` files into ``environ``; each must be root-owned and not group/other-writable."""

    loaded: list[str] = []
    for item in paths:
        path = Path(item)
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode):
            raise HelperConfigError(f"{path} is not a regular file")
        if require_root and info.st_uid != 0:
            raise HelperConfigError(f"{path} must be owned by root (it configures the halt helper)")
        if info.st_mode & 0o022:
            raise HelperConfigError(f"{path} is writable by group or others")
        for line in path.read_text(encoding="utf-8").splitlines():
            parsed = _parse_env_line(line)
            if parsed is not None:
                environ[parsed[0]] = parsed[1]
        loaded.append(str(path))
    return loaded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-trader-halt",
                                     description="Two-person trading-halt resume (privileged helper)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Show the halt and its causes")
    sub.add_parser("list", help="Pending resume requests")
    request = sub.add_parser("request", help="Ask for a resume (step 1 of 2)")
    request.add_argument("--reason", required=True, help="Why trading may resume")
    request.add_argument("--operator", required=True, help="Your registered operator id (ops/operators.json)")
    request.add_argument("--ttl-minutes", type=float, default=None, help="Request lifetime (default 30)")
    approve = sub.add_parser("approve", help="Approve another operator's request and clear the halt (step 2 of 2)")
    approve.add_argument("request_id")
    approve.add_argument("--operator", required=True, help="Your registered operator id (ops/operators.json)")
    return parser


def main(argv: Optional[Sequence[str]] = None, *, identity: Optional[InvokerIdentity] = None,
         env_files: Sequence[str | os.PathLike[str]] = HELPER_ENV_FILES) -> int:
    args = build_parser().parse_args(None if argv is None else list(argv))
    try:
        load_root_env_files(env_files, os.environ)
    except (HelperConfigError, OSError) as exc:
        print(json.dumps({"ok": False, "refused": f"halt helper configuration: {exc}"}), file=sys.stdout)
        return 2
    switch = HaltSwitch(halt_path_from_env())
    control = HaltControl(switch)
    result: dict[str, Any]
    try:
        if args.command == "status":
            result = {"ok": True, "status": switch.status()}
        elif args.command == "list":
            result = {"ok": True, "pending": control.pending(), "status": switch.status()}
        else:
            # No token file and no registry override: the kernel says who is running this.
            operator = authenticate(args.operator, identity=identity)
            if args.command == "request":
                ttl = float(args.ttl_minutes) * 60.0 if args.ttl_minutes else DEFAULT_RESUME_TTL_SECONDS
                result = control.request_resume(args.reason, operator, ttl_seconds=ttl)
            else:
                result = control.approve_resume(args.request_id, operator)
    except HaltControlError as exc:
        print(json.dumps({"ok": False, "refused": str(exc), "status": switch.status()}, sort_keys=True, default=str))
        return 1
    print(json.dumps(result, sort_keys=True, default=str))
    return 0 if result.get("ok") is not False else 1


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())


__all__ = ["HELPER_ENV_FILES", "HelperConfigError", "build_parser", "load_root_env_files", "main"]
