"""Gate CodeQL SARIF locally, without GitHub code-scanning uploads.

Fail on high/critical security findings (score >= 7) and non-security errors.
Missing, invalid or unsuccessful analysis is an error, never a clean result.
All findings remain available in the workflow's SARIF artifacts.
"""

import json
import math
import sys
from pathlib import Path


def blocking_findings(document: dict) -> list[str]:
    """Read CodeQL's driver rules and results using SARIF 2.1.0 semantics."""
    if (
        document.get("version") != "2.1.0"
        or not isinstance(document.get("runs"), list)
        or not document["runs"]
    ):
        raise ValueError("Expected SARIF 2.1.0 with at least one analysis run")
    findings = []
    for run in document["runs"]:
        for invocation in run.get("invocations", []):
            if invocation.get("executionSuccessful") is False:
                raise ValueError("Analysis did not complete successfully")
        tool = run["tool"]
        driver = tool["driver"]
        extensions = tool.get("extensions", [])
        if not isinstance(extensions, list) or not isinstance(run.get("results"), list):
            raise ValueError("Expected arrays of rules and results")
        driver_rules = driver.get("rules", [])
        if not isinstance(driver_rules, list):
            raise ValueError("Expected arrays of rules and results")
        for result in run["results"]:
            reference = result.get("rule", {})
            component_reference = reference.get("toolComponent")
            rules = driver_rules
            if component_reference is not None:
                if not isinstance(component_reference, dict):
                    raise ValueError("Invalid SARIF tool component reference")
                component_name = component_reference.get("name")
                component_index = component_reference.get("index")
                if component_index is not None:
                    if (
                        type(component_index) is not int
                        or not 0 <= component_index < len(extensions)
                        or extensions[component_index].get("name") != component_name
                    ):
                        raise ValueError("Invalid SARIF tool component index")
                    component = extensions[component_index]
                elif component_name == driver.get("name"):
                    component = driver
                else:
                    matches = [
                        extension
                        for extension in extensions
                        if extension.get("name") == component_name
                    ]
                    if len(matches) != 1:
                        raise ValueError("Finding has no matching tool component")
                    component = matches[0]
                rules = component.get("rules", [])
                if not isinstance(rules, list):
                    raise ValueError("Expected arrays of rules and results")
            by_id = {rule["id"]: rule for rule in rules}
            rule = by_id.get(result.get("ruleId", reference.get("id")))
            index = result.get("ruleIndex", reference.get("index"))
            if rule is None and index is not None:
                if type(index) is not int or not 0 <= index < len(rules):
                    raise ValueError("Invalid SARIF rule index")
                rule = rules[index]
            if rule is None:
                raise ValueError("Finding has no matching rule metadata")
            severity = rule.get("properties", {}).get("security-severity")
            if severity is not None:
                if isinstance(severity, bool):
                    raise ValueError("Invalid security severity")
                score = float(severity)
                if not math.isfinite(score) or not 0 <= score <= 10:
                    raise ValueError("Invalid security severity")
                blocking = score >= 7
            else:
                level = result.get(
                    "level", rule.get("defaultConfiguration", {}).get("level", "warning")
                )
                if level not in ("none", "note", "warning", "error"):
                    raise ValueError("Invalid result level")
                blocking = level == "error"
            if blocking:
                findings.append(rule["id"])
    return findings


def main(arguments: list[str] | None = None) -> int:
    """Return 0 for a clean gate, 1 for findings, and 2 for invalid/missing input."""
    arguments = sys.argv[1:] if arguments is None else arguments
    if len(arguments) != 1:
        print("Usage: check_sarif.py DIRECTORY", file=sys.stderr)
        return 2
    try:
        paths = sorted(Path(arguments[0]).glob("*.sarif"))
        if not paths:
            raise ValueError("No SARIF files found")
        findings = []
        for path in paths:
            findings.extend(blocking_findings(json.loads(path.read_text(encoding="utf-8"))))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"Cannot check SARIF: {error}", file=sys.stderr)
        return 2
    for finding in findings:
        print(f"Blocking finding: {finding}")
    print(f"Checked {len(paths)} SARIF file(s): {len(findings)} blocking finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
