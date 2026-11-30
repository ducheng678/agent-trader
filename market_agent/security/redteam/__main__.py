"""``python -m market_agent.security.redteam <run|frozen-check|promote> ...``.

Shorthand for ``python -m market_agent.security.maintenance redteam ...``.
"""

from __future__ import annotations

import sys

from market_agent.security.maintenance import main

if __name__ == "__main__":
    sys.exit(main(["redteam", *sys.argv[1:]]))
