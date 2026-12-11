"""Module execution adapter for ``python -m semclore``.

Keep argument handling in :mod:`semclore.cli` so module execution and the installed
console script have identical behavior and exit codes.
"""

from semclore.cli import main

raise SystemExit(main())
