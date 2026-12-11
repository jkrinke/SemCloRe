"""Select CI work conservatively and enforce aggregate required-check results."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

JOBS = {
    "assurance": ("quality", "python", "tested-pins", "indexing", "audit", "portability"),
    "codeql": ("analyze",),
}


def documentation_only(paths: list[str]) -> bool:
    """Only known prose locations may bypass code checks; empty changes run everything."""
    return bool(paths) and all(
        path in {"README.md", "AGENTS.md"}
        or (PurePosixPath(path).parts[0] == "docs" and path.endswith(".md"))
        for path in paths
    )


def revision(value: str) -> str:
    """Never let event data become git options or arbitrary revision expressions."""
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("Expected a full commit SHA")
    return value


def scope(event_name: str, event: dict) -> tuple[bool, bool]:
    """Use the entire PR diff, not only its last push, and inspect both sides of renames."""
    if event_name in {"schedule", "workflow_dispatch"}:
        return True, True
    if event_name == "pull_request":
        pr = event["pull_request"]
        comparison = revision(pr["base"]["sha"]) + "..." + revision(pr["head"]["sha"])
    elif event_name == "push":
        before, after = revision(event["before"]), revision(event["after"])
        if before == "0" * 40:
            return True, False
        comparison = before + ".." + after
    else:
        raise ValueError(f"Unsupported CI event: {event_name}")
    subprocess.run(["git", "diff", "--check", comparison, "--"], check=True)
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "-z", comparison, "--"]
    )
    paths = [os.fsdecode(path) for path in changed.split(b"\0") if path]
    return not documentation_only(paths), False


def check_gate(workflow: str, needs: dict) -> None:
    """Fail on missing, failed, cancelled or unexpectedly skipped dependencies."""
    jobs = JOBS[workflow]
    if set(needs) != {"changes", *jobs}:
        raise ValueError("Missing or unexpected gate dependencies")
    if needs["changes"]["result"] != "success":
        raise ValueError("Change detection did not succeed")
    outputs = needs["changes"]["outputs"]
    if any(outputs.get(key) not in {"true", "false"} for key in ("full", "portability")):
        raise ValueError("Missing or invalid scope outputs")
    if outputs["portability"] == "true" and outputs["full"] != "true":
        raise ValueError("Portability requires full checks")
    for job in jobs:
        required = outputs["portability" if job == "portability" else "full"] == "true"
        expected = "success" if required else "skipped"
        if needs[job]["result"] != expected:
            raise ValueError(f"{job}: expected {expected}, got {needs[job]['result']}")


def main(arguments: list[str] | None = None) -> int:
    """Read GitHub event/needs data from files or environment, never shell interpolation."""
    args = sys.argv[1:] if arguments is None else arguments
    if args == ["scope"]:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        full, portability = scope(os.environ["GITHUB_EVENT_NAME"], event)
        output = f"full={str(full).lower()}\nportability={str(portability).lower()}\n"
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
            stream.write(output)
        print(output, end="")
    elif len(args) == 2 and args[0] == "gate" and args[1] in JOBS:
        check_gate(args[1], json.loads(os.environ["CI_NEEDS"]))
        print(f"{args[1]} checks satisfied")
    else:
        raise ValueError("Usage: ci_policy.py scope | gate assurance|codeql")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
