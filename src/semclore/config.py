"""Resolve and validate configuration before source or provider access.

Precedence is explicit CLI value, explicit TOML table, then built-in default.
Argparse leaves optional overrides as None so omission differs from false. File
paths retain their origin: TOML paths use the config directory; CLI paths use the
working directory. Unknown keys and unsupported combinations fail early rather
than silently selecting a different detector configuration.
"""

from __future__ import annotations

import codecs
import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from semclore.calibration import calibrated_default
from semclore.extraction import METHOD_LANGUAGES
from semclore.models import ConfigError
from semclore.normalization import PROFILES, Normalization
from semclore.parallel import validate_workers
from semclore.parallel_extraction import validate_extraction_workers
from semclore.rendering import LANGUAGES as RENDER_LANGUAGES
from semclore.validation import VALIDATION_KEYS

EXTENSIONS = {
    ".py": "python",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".cs": "c_sharp",
    ".go": "go",
    ".rs": "rust",
}
LANGUAGES = frozenset(EXTENSIONS.values()) | {"text"}
# A closed schema catches misspellings instead of silently ignoring user intent.
SCHEMA = {
    "execution": {"offline", "workers", "extraction_workers"},
    "input": {
        "roots",
        "languages",
        "include",
        "exclude",
        "encoding",
        "max_file_bytes",
        "force_language",
    },
    "representation": {
        "profile",
        "layout",
        "layout_literals",
        "python_whitespace",
        "strip_comments",
        "identifiers",
        "literals",
        "scope",
        "preserve_calls",
        "python_soft_keywords",
        "python_dialect",
        "rust_try_macro",
        "java_underscore_identifiers",
        "cpp_local_for_macros",
        "cpp_stream_macros",
        "rendering",
        "brace_style",
        "line_filter",
    },
    "extraction": {
        "min_lines",
        "max_lines",
        "include_nested",
        "include_constructors",
        "parse_errors",
    },
    "comparison": {
        "unit",
        "mode",
        "primary",
        "measure",
        "secondary",
        "threshold",
        "cross_language",
        "include_overlapping",
        "classify_clones",
        "target",
    },
    "candidates": {"strategy", "options"},
    "validation": VALIDATION_KEYS,
    "report": {"directory", "include_source", "overwrite", "groups", "formats"},
}


@dataclass(frozen=True)
class DetectionConfig:
    """Validated run settings consumed by the execution engine.

    Roots/output/cache paths have already been resolved against their origin. A None
    output selects JSON stdout. normalization describes comparison text only; source
    selection and method size bounds are separate. threshold_provenance distinguishes
    an explicit cutoff from a packaged default so model pins remain enforceable.
    """

    roots: tuple[Path, ...]
    unit: str
    mode: str
    primary: str
    secondary: tuple[str, ...]
    threshold: float
    normalization: Normalization
    languages: tuple[str, ...]
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    encoding: str
    max_file_bytes: int
    cross_language: bool
    output: Path | None
    include_source: bool
    overwrite: bool
    groups: str
    measure_options: dict[str, dict]
    scope: str = "full"
    min_lines: int = 5
    max_lines: int = 500
    include_nested: bool = True
    include_constructors: bool = True
    include_overlapping: bool = False
    parse_errors: str = "skip-affected"
    formats: tuple[str, ...] = ("json", "html")
    config_directory: Path = Path(".")
    force_language: str | None = None
    target: str = "structural"
    threshold_provenance: dict | None = None
    rendering: str = "source"
    brace_style: str = "separate"
    line_filter: str = "none"
    pair_filter: str = "none"
    filter_options: dict = field(default_factory=dict)
    classify_clones: bool = False
    validation: dict = field(default_factory=dict)
    offline: bool = False
    extraction_workers: int = 1
    workers: int = 1


def string_list(value, name: str) -> tuple[str, ...]:
    """Validate array shape and element types without coercing configuration values."""
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
        raise ConfigError(f"{name} must be an array of strings")
    return tuple(value)


def load_config(args) -> DetectionConfig:
    """Read strict TOML and resolve explicit overrides to a DetectionConfig.

    args is produced by cli.parser, including its operation and unset-override None
    values. Validate schema, path cardinality, representation compatibility and
    selected measure options before returning. Threshold lookup occurs only when
    needed; extraction uses a placeholder without imposing detection calibration.
    Raises ConfigError for invalid settings, unsupported defaults or unusable roots.
    """
    data, base = _read_config(args)
    inputs, representation = data["input"], data["representation"]
    comparison, report = data["comparison"], data["report"]
    extraction = data["extraction"]

    def choose(cli, table, key, default):
        """Prefer an explicit CLI value, then the config table, then the default."""
        value = getattr(args, cli, None)
        return table.get(key, default) if value is None else value

    raw_roots = (
        tuple(Path(p) for p in args.roots)
        if args.roots
        else tuple(base / p for p in string_list(inputs.get("roots", []), "input.roots"))
    )
    if any(root.is_symlink() for root in raw_roots):
        raise ConfigError("Symlink roots are not followed")
    roots = tuple(root.resolve() for root in raw_roots)
    mode = choose("mode", comparison, "mode", "between" if len(roots) == 2 else "within")
    if (
        not isinstance(mode, str)
        or mode not in {"within", "between"}
        or len(roots) != (2 if mode == "between" else 1)
    ):
        raise ConfigError("within mode requires one root; between mode requires two roots")
    if any(not root.exists() or not (root.is_file() or root.is_dir()) for root in roots):
        raise ConfigError("All input roots must be existing files or directories")
    unit = choose("unit", comparison, "unit", "method")
    if not isinstance(unit, str) or unit not in {"file", "method"}:
        raise ConfigError("comparison.unit must be file or method")
    if "primary" in comparison and "measure" in comparison:
        raise ConfigError("Specify comparison.primary or its measure alias, not both")
    primary = choose("primary", comparison, "primary", comparison.get("measure", "line-lcs"))
    if not isinstance(primary, str):
        raise ConfigError("comparison.primary must be a comparator ID")
    secondary = string_list(
        choose("secondary", comparison, "secondary", []), "comparison.secondary"
    )
    if len(set(secondary)) != len(secondary) or primary in secondary:
        raise ConfigError("Secondary comparator IDs must be distinct and exclude the primary")
    threshold = choose(
        "threshold", comparison, "threshold", 0 if args.command == "extract" else None
    )
    target = choose("target", comparison, "target", "structural")
    if target not in ("structural", "functional"):
        raise ConfigError("comparison.target must be structural or functional")
    normalization, rendering, brace_style, line_filter = _resolve_representation(
        representation,
        choose,
        threshold,
    )
    source = _resolve_source(
        inputs,
        representation,
        extraction,
        choose,
        normalization,
        rendering,
        unit,
    )
    output, formats, overwrite, groups = _resolve_report(args, report, base, roots, choose)
    if "bundle" in formats and output is not None and output.exists():
        raise ConfigError("Bundle output requires a new directory")
    options = _resolve_measures(args, data, primary, secondary)
    pair_filter, filter_options = _resolve_candidates(args, data, base, choose)
    validation_report = dict(report)
    if "bundle" in formats:
        validation_report.setdefault("include_source", False)
    validation, include_source = _resolve_validation(args, data, validation_report, base, choose)
    offline = _boolean(choose("offline", data["execution"], "offline", False), "execution.offline")
    extraction_workers = choose("extraction_workers", data["execution"], "extraction_workers", 1)
    validate_extraction_workers(extraction_workers)
    workers = choose("workers", data["execution"], "workers", 1)
    validate_workers(workers, primary, extract_only=args.command == "extract")
    if offline:
        # Embedding cache hits need no provider credentials. Do not even require
        # them to be present in the environment for a cache-only run.
        options = {name: dict(value) for name, value in options.items()}
        for embedding_measure in ("ollama-cosine", "openrouter-cosine"):
            if embedding_measure in options:
                options[embedding_measure].pop("api_key", None)
                options[embedding_measure].pop("api_key_env", None)
        filter_options = dict(filter_options)
        if isinstance(filter_options.get("provider"), dict):
            filter_options["provider"] = dict(filter_options["provider"])
            filter_options["provider"].pop("api_key", None)
            filter_options["provider"].pop("api_key_env", None)
    if (
        offline
        and validation.get("enabled")
        and validation.get("provider", "ollama") == "openrouter"
    ):
        raise ConfigError("Offline mode does not allow hosted OpenRouter decision validation")
    threshold, provenance, options = _resolve_threshold(
        threshold,
        target,
        primary,
        normalization,
        source.scope,
        options,
    )
    return DetectionConfig(
        roots=roots,
        unit=unit,
        mode=mode,
        primary=primary,
        secondary=secondary,
        threshold=float(threshold),
        normalization=normalization,
        languages=source.languages,
        include=source.include,
        exclude=source.exclude,
        encoding=source.encoding,
        max_file_bytes=source.max_file_bytes,
        cross_language=_boolean(
            choose("cross_language", comparison, "cross_language", False), "cross_language"
        ),
        output=output,
        include_source=include_source,
        overwrite=overwrite,
        groups=groups,
        measure_options=options,
        scope=source.scope,
        min_lines=source.min_lines,
        max_lines=source.max_lines,
        include_nested=_boolean(
            choose("include_nested", extraction, "include_nested", True), "include_nested"
        ),
        include_constructors=_boolean(
            choose("include_constructors", extraction, "include_constructors", True),
            "include_constructors",
        ),
        include_overlapping=_boolean(
            choose("include_overlapping", comparison, "include_overlapping", False),
            "include_overlapping",
        ),
        parse_errors=source.parse_errors,
        formats=formats,
        config_directory=base,
        force_language=source.force_language,
        target=target,
        threshold_provenance=provenance,
        rendering=rendering,
        brace_style=brace_style,
        line_filter=line_filter,
        pair_filter=pair_filter,
        filter_options=filter_options,
        classify_clones=_boolean(
            choose("classify_clones", comparison, "classify_clones", False), "classify_clones"
        ),
        validation=validation,
        offline=offline,
        extraction_workers=extraction_workers,
        workers=workers,
    )


@dataclass(frozen=True)
class _SourceOptions:
    """Validated source selection, decoding and method-extraction settings."""

    languages: tuple[str, ...]
    force_language: str | None
    scope: str
    min_lines: int
    max_lines: int
    parse_errors: str
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    encoding: str
    max_file_bytes: int


def _boolean(value, name):
    """Accept only true booleans rather than truthy strings or numeric values."""
    if type(value) is not bool:
        raise ConfigError(f"{name} must be boolean")
    return value


def _read_config(args):
    """Load the explicit TOML file and reject unknown sections before resolving values."""
    data = {}
    base = Path.cwd()
    if args.config:
        path = Path(args.config).resolve()
        base = path.parent
        try:
            with path.open("rb") as stream:
                data = tomllib.load(stream)
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise ConfigError(f"Cannot load configuration: {error}") from error
    unknown = set(data) - {*SCHEMA, "schema_version", "measures"}
    if unknown:
        raise ConfigError(f"Unknown configuration keys: {sorted(unknown)}")
    if type(data.get("schema_version", 1)) is not int or data.get("schema_version", 1) != 1:
        raise ConfigError("schema_version must be 1")
    for section, keys in SCHEMA.items():
        table = data.setdefault(section, {})
        if not isinstance(table, dict) or set(table) - keys:
            raise ConfigError(f"Invalid or unsupported keys in [{section}]")
    return data, base


def _resolve_representation(representation, choose, threshold):
    """Resolve independent transforms and rendering, before calibrated lookup."""
    profile = choose("profile", representation, "profile", "raw")
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ConfigError(f"Unknown normalization profile: {profile}")
    preset = PROFILES[profile]
    identifiers = choose("identifiers", representation, "identifiers", preset.identifiers)
    if identifiers not in ("none", "blind", "consistent"):
        raise ConfigError("Identifier normalization must be none, blind, or consistent")
    preserve_calls = choose("preserve_calls", representation, "preserve_calls", "none")
    if preserve_calls not in ("none", "capitalized", "all"):
        raise ConfigError("Call preservation must be none, capitalized, or all")
    # Resolve the effective transform before catalog lookup; profile names alone are
    # insufficient once the user supplies individual representation overrides.
    normalization = Normalization(
        layout=_boolean(choose("layout", representation, "layout", preset.layout), "layout"),
        layout_literals=choose("layout_literals", representation, "layout_literals", "preserve"),
        python_whitespace=choose(
            "python_whitespace", representation, "python_whitespace", "source"
        ),
        strip_comments=_boolean(
            choose("strip_comments", representation, "strip_comments", preset.strip_comments),
            "strip_comments",
        ),
        identifiers=identifiers,
        preserve_calls=preserve_calls,
        python_dialect=choose("python_dialect", representation, "python_dialect", None),
        java_underscore_identifiers=_boolean(
            choose(
                "java_underscore_identifiers", representation, "java_underscore_identifiers", False
            ),
            "java_underscore_identifiers",
        ),
        cpp_local_for_macros=_boolean(
            choose("cpp_local_for_macros", representation, "cpp_local_for_macros", False),
            "cpp_local_for_macros",
        ),
        cpp_stream_macros=_boolean(
            choose("cpp_stream_macros", representation, "cpp_stream_macros", False),
            "cpp_stream_macros",
        ),
        rust_try_macro=_boolean(
            choose("rust_try_macro", representation, "rust_try_macro", False), "rust_try_macro"
        ),
        python_soft_keywords=choose(
            "python_soft_keywords", representation, "python_soft_keywords", "legacy"
        ),
        literals=_boolean(
            choose("literals", representation, "literals", preset.literals), "literals"
        ),
    )
    normalization.validate_language(
        "java"
        if normalization.java_underscore_identifiers
        else "rust"
        if normalization.rust_try_macro
        else "cpp"
        if normalization.cpp_macro_recovery
        else "python"
    )
    if normalization.python_soft_keywords not in ("legacy", "syntax"):
        raise ConfigError("Python soft keywords must be legacy or syntax")
    # Syntax text has different score distributions from source lines. Never silently
    # transfer a source-mode default to this opt-in representation.
    rendering = choose("rendering", representation, "rendering", "source")
    brace_style = choose("brace_style", representation, "brace_style", "separate")
    line_filter = choose("line_filter", representation, "line_filter", "none")
    if rendering not in ("source", "syntax"):
        raise ConfigError("Rendering must be source or syntax")
    if rendering != "source" and normalization.rust_try_macro:
        raise ConfigError("Rust try!-macro compatibility requires source rendering")
    if rendering != "source" and normalization.python_dialect == "python3-then-python2":
        raise ConfigError("Python fallback requires source rendering")
    if rendering == "syntax" and normalization.python_whitespace == "canonical":
        raise ConfigError("Canonical Python whitespace requires source rendering")
    if rendering == "syntax" and normalization.preserves_layout_literals:
        raise ConfigError("Literal-preserving layout requires source rendering")
    if brace_style not in ("separate", "attached-control"):
        raise ConfigError("Brace style must be separate or attached-control")
    if line_filter not in ("none", "closing-braces"):
        raise ConfigError("Line filter must be none or closing-braces")
    if rendering == "source" and (brace_style != "separate" or line_filter != "none"):
        raise ConfigError("Brace layout and line filtering require --render syntax")
    if rendering == "syntax" and threshold is None:
        raise ConfigError("Experimental syntax rendering requires an explicit --threshold")
    return normalization, rendering, brace_style, line_filter


def _resolve_source(inputs, representation, extraction, choose, normalization, rendering, unit):
    """Validate language support, method bounds and decoding without reading source."""
    languages = string_list(choose("languages", inputs, "languages", []), "input.languages")
    if set(languages) - LANGUAGES:
        raise ConfigError(f"Unknown languages: {sorted(set(languages) - LANGUAGES)}")
    for language in languages:
        normalization.validate_language(language)
    if rendering == "syntax" and set(languages) - RENDER_LANGUAGES:
        raise ConfigError("Syntax rendering supports only C, C++ and Java")
    forced = choose("force_language", inputs, "force_language", None)
    if forced is not None:
        if not isinstance(forced, str) or forced not in LANGUAGES:
            raise ConfigError("Unknown forced language")
        normalization.validate_language(forced)
        if rendering == "syntax" and forced not in RENDER_LANGUAGES:
            raise ConfigError("Syntax rendering supports only C, C++ and Java")
        if unit == "method" and forced not in METHOD_LANGUAGES:
            raise ConfigError(f"No method adapter for {forced}")
    if unit == "method" and set(languages) - METHOD_LANGUAGES:
        raise ConfigError(f"No method adapter for {sorted(set(languages) - METHOD_LANGUAGES)}")
    scope = choose("scope", representation, "scope", "full")
    if scope not in ("full", "body") or (unit == "file" and scope != "full"):
        raise ConfigError("Scope must be full or body; file mode requires full")
    if rendering == "syntax" and scope != "full":
        raise ConfigError("Syntax rendering currently requires full scope")
    min_lines = choose("min_lines", extraction, "min_lines", 5)
    max_lines = choose("max_lines", extraction, "max_lines", 500)
    if type(min_lines) is not int or type(max_lines) is not int or not 1 <= min_lines <= max_lines:
        raise ConfigError("Method line bounds must satisfy 1 <= min_lines <= max_lines")
    parse_errors = choose("parse_errors", extraction, "parse_errors", "skip-affected")
    if parse_errors not in ("skip-affected", "strict"):
        raise ConfigError("parse_errors must be skip-affected or strict")
    include = string_list(choose("include", inputs, "include", []), "input.include")
    exclude = string_list(choose("exclude", inputs, "exclude", []), "input.exclude")
    encoding = choose("encoding", inputs, "encoding", "utf-8")
    try:
        codecs.lookup(encoding)
        # Empty bytes bypass codec lookup in CPython. A nonempty probe verifies
        # the text-decoding contract; probe strictly and tolerate invalid probe bytes.
        b"\x00".decode(encoding)
    except (LookupError, TypeError) as error:
        raise ConfigError("Unknown or non-text source encoding") from error
    except UnicodeError:
        pass
    max_bytes = choose("max_file_bytes", inputs, "max_file_bytes", 2_000_000)
    if type(max_bytes) is not int or max_bytes < 1:
        raise ConfigError("max_file_bytes must be a positive integer")
    return _SourceOptions(
        languages=languages,
        force_language=forced,
        scope=scope,
        min_lines=min_lines,
        max_lines=max_lines,
        parse_errors=parse_errors,
        include=include,
        exclude=exclude,
        encoding=encoding,
        max_file_bytes=max_bytes,
    )


def _resolve_report(args, report, base, roots, choose):
    """Resolve report paths and formats with the original CLI/TOML path origins."""
    output_value = choose("output", report, "directory", "semclore-results")
    if not isinstance(output_value, str):
        raise ConfigError("report.directory must be a path or '-' for stdout")
    output = (
        None
        if output_value == "-"
        else ((Path.cwd() if args.output is not None else base) / output_value).resolve()
    )
    default_formats = ["json"] if output is None else ["json", "html"]
    formats = string_list(choose("formats", report, "formats", default_formats), "report.formats")
    if (
        not formats
        or set(formats) - {"json", "html", "bundle"}
        or ("bundle" in formats and formats != ("bundle",))
        or len(set(formats)) != len(formats)
        or (output is None and formats != ("json",))
    ):
        raise ConfigError(
            "Formats must be distinct json/html or bundle alone; stdout supports only json"
        )
    overwrite = _boolean(choose("overwrite", report, "overwrite", False), "overwrite")
    if output is not None:
        if output in roots or (output.exists() and (not output.is_dir() or not overwrite)):
            raise ConfigError("Output must be separate; use --overwrite for an existing report")
    groups = choose(
        "groups", report, "groups", "none" if "bundle" in formats else "connected-components"
    )
    if not isinstance(groups, str) or groups not in {"none", "connected-components"}:
        raise ConfigError("groups must be none or connected-components")
    return output, formats, overwrite, groups


def _resolve_measures(args, data, primary, secondary):
    """Validate selected comparator options and apply explicit embedding overrides."""
    options = data.get("measures", {})
    if not isinstance(options, dict) or any(
        not isinstance(value, dict) for value in options.values()
    ):
        raise ConfigError("[measures] entries must be option tables")
    try:
        json.dumps(options, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ConfigError("Measure options must contain finite JSON-compatible values") from error
    if set(options) - {primary, *secondary}:
        raise ConfigError("Measure options may only name selected comparators")
    provider_overrides = {
        key: getattr(args, argument, None)
        for key, argument in (
            ("base_url", "ollama_url"),
            ("model", "ollama_model"),
            ("cache_directory", "embedding_cache"),
            ("expected_model_digest", "embedding_model_digest"),
            ("cache_identity", "embedding_cache_identity"),
        )
    }
    provider_overrides = {
        key: value for key, value in provider_overrides.items() if value is not None
    }
    if provider_overrides:
        if "ollama-cosine" not in {primary, *secondary}:
            raise ConfigError("Ollama options require selecting ollama-cosine")
        if "cache_directory" in provider_overrides:
            provider_overrides["cache_directory"] = str(
                (Path.cwd() / str(provider_overrides["cache_directory"])).resolve()
            )
        options = {
            **options,
            "ollama-cosine": {**options.get("ollama-cosine", {}), **provider_overrides},
        }
    if "ollama-cosine" in {primary, *secondary}:
        provider_options = dict(options.get("ollama-cosine", {}))
        provider_options.setdefault("base_url", "http://localhost:11434")
        provider_options.setdefault("options", {"num_ctx": 16384})
        provider_options.setdefault("timeout_seconds", 600)
        options = {**options, "ollama-cosine": provider_options}
    if "openrouter-cosine" in {primary, *secondary}:
        provider_options = dict(options.get("openrouter-cosine", {}))
        provider_options.setdefault("base_url", "https://openrouter.ai/api/v1")
        provider_options.setdefault("timeout_seconds", 600)
        options = {**options, "openrouter-cosine": provider_options}
    return options


def _resolve_candidates(args, data, base, choose):
    """Keep candidate provider options independent of comparator provider settings."""
    candidate_table = data["candidates"]
    pair_filter = choose("pair_filter", candidate_table, "strategy", "none")
    filter_options = candidate_table.get("options", {})
    if not isinstance(pair_filter, str) or not isinstance(filter_options, dict):
        raise ConfigError("Candidate strategy must be an ID and options must be a table")
    filter_options = dict(filter_options)
    for name in (
        "size_unit",
        "size_factor",
        "embedding_backend",
        "embedding_distance",
        "neighbors",
        "search_ef",
        "block_size",
        "expected_model_digest",
        "cache_identity",
    ):
        value = getattr(args, "filter_" + name, None)
        if value is not None:
            filter_options[name] = value
    # Filter provider settings are separate from selected comparator settings.
    # CLI provider paths use cwd; TOML paths use the configuration directory.
    if "provider" in filter_options:
        if not isinstance(filter_options["provider"], dict):
            raise ConfigError("Candidate provider must be an option table")
        filter_options["provider"] = dict(filter_options["provider"])
    if getattr(args, "filter_model", None) is not None:
        filter_options.setdefault("provider", {})["model"] = args.filter_model
    if getattr(args, "filter_model_digest", None) is not None:
        filter_options.setdefault("provider", {})["expected_model_digest"] = (
            args.filter_model_digest
        )
    if getattr(args, "filter_cache_identity", None) is not None:
        filter_options.setdefault("provider", {})["cache_identity"] = args.filter_cache_identity
    if getattr(args, "filter_ollama_url", None) is not None:
        filter_options.setdefault("provider", {})["base_url"] = args.filter_ollama_url
    if getattr(args, "filter_embedding_cache", None) is not None:
        directory = args.filter_embedding_cache
        filter_options.setdefault("provider", {})["cache_directory"] = (
            str((Path.cwd() / directory).resolve()) if directory else ""
        )
    if "provider" in filter_options and filter_options["provider"].get("cache_directory"):
        cache_value = filter_options["provider"]["cache_directory"]
        if not isinstance(cache_value, str):
            raise ConfigError("Candidate cache_directory must be a path")
        cache = Path(cache_value)
        filter_options["provider"]["cache_directory"] = str((base / cache).resolve())
    if "index_directory" in filter_options:
        directory = filter_options["index_directory"]
        if not isinstance(directory, str):
            raise ConfigError("Candidate index_directory must be a path")
        filter_options["index_directory"] = str((base / directory).resolve())
    try:
        json.dumps(filter_options, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ConfigError("Candidate options must contain finite JSON-compatible values") from error
    return pair_filter, filter_options


def _resolve_validation(args, data, report, base, choose):
    """Resolve native review settings and reject source-bearing request conflicts."""
    validation = dict(data["validation"])
    for cli_name, key in (
        ("validate_pairs", "enabled"),
        ("decision_models", "models"),
        ("validation_provider", "provider"),
        ("validation_api_key_env", "api_key_env"),
        ("validation_ollama_url", "base_url"),
        ("validation_source", "source"),
        ("validation_timeout", "timeout_seconds"),
        ("validation_min_probability", "min_probability"),
        ("validation_concurrency", "concurrency"),
        ("validation_max_pairs", "max_pairs"),
        ("validation_question_type", "question_type"),
        ("validation_positive_threshold", "positive_threshold"),
        ("validation_negative_threshold", "negative_threshold"),
        ("validation_context", "expected_context_tokens"),
        ("validation_review_band", "review_band"),
        ("validation_record_requests", "record_requests"),
    ):
        value = getattr(args, cli_name, None)
        if value is not None:
            validation[key] = value
    validation["enabled"] = _boolean(validation.get("enabled", False), "validation.enabled")
    include_source = _boolean(
        choose("include_source", report, "include_source", True), "include_source"
    )
    if not include_source and validation.get("record_requests"):
        raise ConfigError("Request recording requires include_source; requests contain source text")
    prompt_file = getattr(args, "validation_prompt", None)
    if prompt_file is not None:
        validation.pop("prompt", None)
        validation["prompt_file"] = str((Path.cwd() / prompt_file).resolve())
    elif "prompt_file" in validation:
        if not isinstance(validation["prompt_file"], str):
            raise ConfigError("Validation prompt_file must be a path")
        validation["prompt_file"] = str((base / validation["prompt_file"]).resolve())
    return validation, include_source


def _resolve_threshold(threshold, target, primary, normalization, scope, options):
    """Choose only exactly supported calibrated defaults, retaining model pins."""
    provenance = {"source": "explicit", "target": target}
    if threshold is None:
        threshold, provenance = calibrated_default(
            target, primary, normalization, scope, options.get(primary, {})
        )
        if primary == "ollama-cosine":
            selected_options = dict(options.get(primary, {}))
            selected_options["expected_model_digest"] = provenance["model_digest"]
            selected_options.setdefault("base_url", "http://localhost:11434")
            selected_options.setdefault("options", {"num_ctx": 16384})
            selected_options.setdefault("timeout_seconds", 600)
            options = {**options, primary: selected_options}
    if isinstance(threshold, bool) or not isinstance(threshold, (float, int)):
        raise ConfigError("A finite primary --threshold is required")
    try:
        threshold = float(threshold)
    except OverflowError as error:
        raise ConfigError("Primary threshold is outside the finite numeric range") from error
    if not math.isfinite(threshold):
        raise ConfigError("A finite primary --threshold is required")
    return threshold, provenance, options
