"""CI routing and required gates must not hide code changes or failed jobs."""

import copy
import json
import re
import subprocess
from pathlib import Path

import pytest

from scripts.ci_policy import JOBS, check_gate, documentation_only, main, revision, scope


def test_audit_exceptions_are_limited_to_reviewed_advisories():
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/assurance.yml").read_text(
        encoding="utf-8"
    )
    assert set(re.findall(r"--ignore-vuln\s+(\S+)", workflow)) == {
        "PYSEC-2026-311",
        "PYSEC-2026-3813",
        "PYSEC-2026-3814",
        "PYSEC-2026-3815",
        "PYSEC-2026-4403",
        "PYSEC-2026-4404",
        "PYSEC-2026-4405",
        "PYSEC-2026-4406",
    }


@pytest.mark.parametrize(
    "paths,expected",
    [
        (["README.md", "AGENTS.md", "docs/manual.md"], True),
        (["docs/nested/notes.md"], True),
        ([], False),
        (["README.md", "src/semclore/engine.py"], False),
        (["docs/example.py"], False),
        ([".github/workflows/assurance.yml"], False),
        (["examples/semclore.toml"], False),
        (["pyproject.toml"], False),
        (["requirements-tested.txt"], False),
        (["scripts/ci_policy.py"], False),
        (["tests/README.md"], False),
        (["MANIFEST.in"], False),
    ],
)
def test_only_prose_is_lightweight(paths, expected):
    assert documentation_only(paths) is expected


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


@pytest.fixture
def history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git("init", "-q")
    git("config", "user.name", "CI fixture")
    git("config", "user.email", "ci@example.invalid")
    (tmp_path / "README.md").write_text("Initial\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "Initial")
    return tmp_path, git("rev-parse", "HEAD")


def commit():
    git("add", "-A")
    git("commit", "-qm", "Fixture change")
    return git("rev-parse", "HEAD")


def test_push_and_pr_scope_include_complete_changes_and_renames(history):
    root, base = history
    (root / "README.md").write_text("Documentation\n", encoding="utf-8")
    docs = commit()
    assert scope("push", {"before": base, "after": docs}) == (False, False)
    (root / "code.py").write_text("value = 1\n", encoding="utf-8")
    code = commit()
    (root / "README.md").write_text("More documentation\n", encoding="utf-8")
    head = commit()
    assert scope("push", {"before": code, "after": head}) == (False, False)
    event = {"pull_request": {"base": {"sha": base}, "head": {"sha": head}}}
    assert scope("pull_request", event) == (True, False)
    # Even an exact rename into a prose location must retain the source-side deletion.
    (root / "docs").mkdir()
    git("mv", "code.py", "docs/renamed.md")
    renamed = commit()
    assert scope("push", {"before": head, "after": renamed}) == (True, False)
    assert scope("push", {"before": renamed, "after": renamed}) == (True, False)


def test_whitespace_errors_and_missing_history_fail(history):
    root, base = history
    (root / "README.md").write_text("Trailing spaces  \n", encoding="utf-8")
    head = commit()
    with pytest.raises(subprocess.CalledProcessError):
        scope("push", {"before": base, "after": head})
    with pytest.raises(subprocess.CalledProcessError):
        scope("push", {"before": "1" * 40, "after": head})


@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch"])
def test_scheduled_and_manual_runs_include_portability(event):
    assert scope(event, {}) == (True, True)


def test_new_branch_unknown_event_and_invalid_revision():
    assert scope("push", {"before": "0" * 40, "after": "a" * 40}) == (True, False)
    with pytest.raises(ValueError, match="Unsupported"):
        scope("unknown", {})
    for sha in ("--help", "HEAD", "a" * 39, "a" * 40 + "\n"):
        with pytest.raises(ValueError, match="commit SHA"):
            revision(sha)


def dependencies(workflow, full, portability):
    return {
        "changes": {
            "result": "success",
            "outputs": {"full": str(full).lower(), "portability": str(portability).lower()},
        },
        **{
            job: {
                "result": "success"
                if (portability if job == "portability" else full)
                else "skipped"
            }
            for job in JOBS[workflow]
        },
    }


@pytest.mark.parametrize("workflow", ["assurance", "codeql"])
@pytest.mark.parametrize("full,portability", [(False, False), (True, False), (True, True)])
def test_gate_accepts_only_expected_results(workflow, full, portability):
    needs = dependencies(workflow, full, portability)
    check_gate(workflow, needs)
    for job in needs:
        for result in ("failure", "cancelled", "skipped", "success"):
            if result == needs[job]["result"]:
                continue
            changed = copy.deepcopy(needs)
            changed[job]["result"] = result
            with pytest.raises(ValueError):
                check_gate(workflow, changed)
    for job in needs:
        changed = copy.deepcopy(needs)
        del changed[job]
        with pytest.raises(ValueError, match="dependencies"):
            check_gate(workflow, changed)


@pytest.mark.parametrize(
    "outputs", [{}, {"full": "", "portability": "false"}, {"full": "false", "portability": "true"}]
)
def test_gate_rejects_missing_or_inconsistent_policy(outputs):
    needs = dependencies("assurance", False, False)
    needs["changes"]["outputs"] = outputs
    with pytest.raises(ValueError):
        check_gate("assurance", needs)


def test_scope_and_gate_commands(tmp_path, monkeypatch, capsys):
    event = tmp_path / "event.json"
    event.write_text("{}", encoding="utf-8")
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    assert main(["scope"]) == 0
    assert output.read_text() == "full=true\nportability=true\n"
    monkeypatch.setenv("CI_NEEDS", json.dumps(dependencies("assurance", True, True)))
    assert main(["gate", "assurance"]) == 0
    assert "assurance checks satisfied" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Usage"):
        main([])
