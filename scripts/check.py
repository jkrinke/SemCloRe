"""Run reproducible offline assurance with the current virtual environment."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Stop at the first failed quality gate; never install or download dependencies."""
    root = Path(__file__).resolve().parents[1]
    checks = [
        ["ruff", "format", "--check", "."],
        ["ruff", "check", "."],
        ["mypy", "src/semclore"],
        ["bandit", "-q", "-r", "src/semclore"],
        ["pytest", "--cov=semclore", "--cov-report=term-missing"],
        ["pip", "check"],
    ]
    for arguments in checks:
        print("Checking: " + " ".join(arguments), flush=True)
        subprocess.run([sys.executable, "-m", *arguments], cwd=root, check=True)


if __name__ == "__main__":
    main()
