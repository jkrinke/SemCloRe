"""Exercise security gates with synthetic SARIF, without network or CodeQL."""

import json

import pytest

from scripts.check_sarif import blocking_findings, main


def sarif(severity=None, level="warning"):
    rule = {"id": "test/rule", "defaultConfiguration": {"level": level}}
    if severity is not None:
        rule["properties"] = {"security-severity": severity}
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"rules": [rule]}}, "results": [{"ruleId": "test/rule"}]}],
    }


def grouped_sarif(severity):
    rule = {"id": "test/grouped", "properties": {"security-severity": severity}}
    return {
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {"name": "CodeQL", "rules": []},
                    "extensions": [{"name": "test-pack", "rules": [rule]}],
                },
                "results": [
                    {
                        "ruleId": "test/grouped",
                        "rule": {
                            "id": "test/grouped",
                            "index": 0,
                            "toolComponent": {"name": "test-pack", "index": 0},
                        },
                    }
                ],
            }
        ],
    }


@pytest.mark.parametrize(
    "severity,expected", [("9.8", True), ("7.0", True), ("6.9", False), ("0", False)]
)
def test_security_gate_uses_score_not_warning_level(severity, expected):
    assert bool(blocking_findings(sarif(severity))) is expected


def test_nonsecurity_levels_and_rule_index():
    assert blocking_findings(sarif()) == []
    document = sarif(level="error")
    document["runs"][0]["results"] = [{"ruleIndex": 0}]
    assert blocking_findings(document) == ["test/rule"]
    document["runs"][0]["results"][0]["level"] = "note"
    assert blocking_findings(document) == []


def test_grouped_output_resolves_extension_rules(tmp_path):
    path = tmp_path / "grouped.sarif"
    path.write_text(json.dumps(grouped_sarif("6.9")), encoding="utf-8")
    assert main([str(tmp_path)]) == 0

    path.write_text(json.dumps(grouped_sarif("7.0")), encoding="utf-8")
    assert main([str(tmp_path)]) == 1


@pytest.mark.parametrize("severity", ["nan", "inf", "-1", "11", "high", True])
def test_invalid_severity_fails_closed(severity):
    with pytest.raises(ValueError):
        blocking_findings(sarif(severity))


def test_cli_missing_invalid_failed_and_clean_analysis(tmp_path):
    assert main([]) == 2
    assert main([str(tmp_path)]) == 2

    path = tmp_path / "python.sarif"
    path.write_text("invalid", encoding="utf-8")
    assert main([str(tmp_path)]) == 2
    document = sarif("8")
    path.write_text(json.dumps(document), encoding="utf-8")
    assert main([str(tmp_path)]) == 1
    document["runs"][0]["results"] = []
    path.write_text(json.dumps(document), encoding="utf-8")
    assert main([str(tmp_path)]) == 0
    document["runs"][0]["invocations"] = [{"executionSuccessful": False}]
    path.write_text(json.dumps(document), encoding="utf-8")
    assert main([str(tmp_path)]) == 2


@pytest.mark.parametrize("results", [{}, None, [{"ruleId": "missing"}], [{"ruleIndex": -1}]])
def test_missing_or_unresolvable_results_fail_closed(tmp_path, results):
    document = sarif()
    document["runs"][0]["results"] = results
    (tmp_path / "python.sarif").write_text(json.dumps(document), encoding="utf-8")
    assert main([str(tmp_path)]) == 2
