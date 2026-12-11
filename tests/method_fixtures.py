"""Hand-authored language fixtures for product extraction regressions.

Expected byte spans are derived from unique fixture slices, not another parser.
"""

import json
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures" / "methods.json"


def load_fixtures(path: Path = FIXTURES) -> list[dict]:
    """Load authored cases and reject ambiguous slices or missing lexical sentinels."""
    fixtures = json.loads(path.read_text(encoding="utf-8"))
    ids = set()
    for fixture in fixtures:
        if fixture["id"] in ids:
            raise ValueError(f"Duplicate fixture: {fixture['id']}")
        ids.add(fixture["id"])
        source = fixture["source"]
        for method in fixture["methods"]:
            if source.count(method["method"]) != 1:
                raise ValueError(f"Ambiguous method oracle: {fixture['id']}")
            if method["method"].count(method["body"]) != 1:
                raise ValueError(f"Ambiguous body oracle: {fixture['id']}")
        for examples in fixture["lexical"].values():
            if any(example not in source for example in examples):
                raise ValueError(f"Invalid lexical sentinel: {fixture['id']}")
    return fixtures


def expected_methods(fixture: dict) -> list[dict]:
    """Resolve unique, hand-written snippets to UTF-8 spans without a parser."""
    source = fixture["source"].encode("utf-8")
    records = []
    for item in fixture["methods"]:
        method = item["method"].encode("utf-8")
        body = item["body"].encode("utf-8")
        start = source.index(method)
        body_start = start + method.index(body)
        records.append(
            {
                "name": item["name"],
                "start": start,
                "end": start + len(method),
                "body_start": body_start,
                "body_end": body_start + len(body),
            }
        )
    return sorted(records, key=lambda record: (record["start"], record["end"]))
