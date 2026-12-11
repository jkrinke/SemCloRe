"""Resolve packaged similarity defaults only for exactly supported settings.

The catalog is runtime data, not a rule that all representations share one cutoff.
Effective normalization and model identity must match an entry. Unsupported or
custom settings require an explicit threshold; the caller bypasses catalog lookup
when one is supplied. Defaults describe structural/functional similarity and do
not establish behavioral equivalence or universal accuracy on a new codebase.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from semclore.models import ConfigError, RunError
from semclore.normalization import PROFILES, Normalization

CATALOG = Path(__file__).with_name("calibrated_thresholds.json")


def calibrated_default(
    target: str, primary: str, normalization: Normalization, scope: str, options: dict
) -> tuple[float, dict]:
    """Find a packaged cutoff for an exact effective representation/model.

    Normalize no-op call policies and omitted :latest tags before matching. Body scope,
    custom transforms/options and unknown models require an explicit cutoff instead
    of a nearby heuristic. Return the numeric threshold and public provenance; pin
    embedding model identity separately during preparation. Catalog integrity errors
    are configuration errors and never cause an arbitrary fallback threshold.
    """
    if normalization.java_underscore_identifiers:
        raise ConfigError("Java underscore compatibility requires an explicit --threshold")
    if normalization.rust_try_macro:
        raise ConfigError("Rust try!-macro compatibility requires an explicit --threshold")
    if normalization.python_whitespace == "canonical":
        raise ConfigError("Canonical Python whitespace requires an explicit --threshold")
    if normalization.preserves_layout_literals:
        raise ConfigError("Literal-preserving layout requires an explicit --threshold")
    if normalization.python_dialect is not None:
        raise ConfigError("Explicit Python dialects require an explicit --threshold")
    if normalization.python_soft_keywords == "syntax" and normalization.identifiers != "none":
        raise ConfigError("Syntax-aware Python identifiers require an explicit --threshold")
    if scope != "full":
        raise ConfigError(
            "Calibrated defaults cover full snippets; specify --threshold for body scope"
        )
    # Match effective flags, not just the requested preset: explicit overrides
    # can make a named profile equivalent to another supported configuration.
    matched = []
    for profile in ("raw", "comments", "blind", "consistent"):
        preset = PROFILES[profile]
        if (preset.layout, preset.strip_comments, preset.identifiers, preset.literals) == (
            normalization.layout,
            normalization.strip_comments,
            normalization.identifiers,
            normalization.literals,
        ):
            matched.append(profile)
    if not matched:
        raise ConfigError("No calibrated default for this normalization; specify --threshold")
    profile = matched[0]
    # Call preservation is a no-op when identifiers are not being renamed.
    policy = normalization.preserve_calls if normalization.identifiers != "none" else "none"
    model = options.get("model") if primary == "ollama-cosine" else None
    if primary == "ollama-cosine":
        if not isinstance(model, str) or not model:
            raise ConfigError("Select an installed --ollama-model or specify model in TOML")
        if ":" not in model.rsplit("/", 1)[-1]:
            model += ":latest"
        if options.get("dimensions") is not None or options.get("options", {"num_ctx": 16384}) != {
            "num_ctx": 16384
        }:
            raise ConfigError(
                "Embedding dimensions/context differ from calibration; specify --threshold"
            )
    elif set(options) - {"backend", "n"} or options.get("n", 3) != 3:
        raise ConfigError("Comparator settings differ from calibration; specify --threshold")
    try:
        raw = CATALOG.read_bytes()
        catalog = json.loads(raw)
        if (
            not isinstance(catalog, dict)
            or catalog.get("schema_version") != 1
            or catalog.get("status") != "complete"
            or not isinstance(catalog.get("entries"), list)
        ):
            raise ValueError("Catalog must be a complete supported release")
    except (OSError, ValueError) as error:
        raise ConfigError(
            "Calibrated threshold catalog is unavailable; specify --threshold"
        ) from error
    for entry in catalog["entries"]:
        if (
            entry["target"],
            entry["measure"],
            entry["profile"],
            entry["preserve_calls"],
            entry.get("model"),
        ) == (
            target,
            primary,
            profile,
            policy,
            model,
        ):
            if primary == "ollama-cosine" and options.get("expected_model_digest") not in (
                None,
                entry.get("model_digest"),
            ):
                raise ConfigError(
                    "Configured model pin differs from calibration; specify --threshold"
                )
            return float(entry["threshold"]), {
                "source": "calibrated",
                "study": catalog["study"],
                "catalog_sha256": hashlib.sha256(raw).hexdigest(),
                "plan_sha256": catalog["plan_sha256"],
                "target": target,
                "profile": profile,
                "preserve_calls": policy,
                "model_digest": entry.get("model_digest"),
                "held_out_macro_mcc": entry.get("held_out_macro_mcc"),
                "fold_threshold_range": entry.get("fold_threshold_range"),
                "interpretation": "benchmark-derived similarity cutoff, not equivalence validation",
            }
    raise ConfigError(
        f"No calibrated default for {target}/{primary}/{profile}/{policy}; specify --threshold"
    )


def validate_model_identity(provenance: dict, statistics: dict) -> None:
    """Do not apply a model-calibrated cutoff to a different model behind a reused tag."""
    expected = provenance.get("model_digest")
    if expected and statistics.get("ollama-cosine", {}).get("model_digest") != expected:
        raise RunError(
            "Embedding model digest differs from the calibrated default; "
            "specify an explicit --threshold or use the calibrated model"
        )
