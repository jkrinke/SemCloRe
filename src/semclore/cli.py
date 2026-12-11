"""Command-line boundary for configuration, execution and report delivery.

This module owns argument parsing, stdout/stderr routing and process exit status.
It delegates validation to config and detection to engine; comparator plugins do
not see argparse objects. Discovery commands avoid preparing source or models.
JSON stdout remains machine-readable: progress and summaries go to stderr.
"""

from __future__ import annotations

import argparse
import json
import sys

from semclore import __version__
from semclore.cache import manage_cache
from semclore.config import LANGUAGES, load_config
from semclore.engine import detect, write_report
from semclore.extraction import METHOD_LANGUAGES
from semclore.measures import available
from semclore.models import ConfigError, RunError
from semclore.normalization import PROFILES


def parser() -> argparse.ArgumentParser:
    """Build the command tree without reading files or initializing providers.

    The detect/extract parent shares flag definitions, but extract bypasses comparator
    loading in the execution layer. BooleanOptionalAction preserves explicit false
    values; other overrides default to None so TOML precedence can be resolved later.
    Returns an ArgumentParser; parsing and execution remain separate for embedding.
    """
    result = argparse.ArgumentParser(
        prog="semclore", description="Extensible source clone detection"
    )
    result.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = result.add_subparsers(dest="command")
    commands.add_parser("measures", aliases=["comparators"], help="list installed comparator IDs")
    commands.add_parser("languages", help="list file languages and normalization capabilities")
    cache = commands.add_parser("cache", help="inspect or clear cached embedding vectors")
    cache.add_argument("action", choices=["inspect", "clear"])
    cache.add_argument("--directory", default=".semclore-cache")
    models = commands.add_parser("models", help="list installed Ollama model names and digests")
    models.add_argument("--ollama-url", default="http://localhost:11434")
    models.add_argument("--timeout", type=float, default=10)
    detection = argparse.ArgumentParser(add_help=False)
    detection.add_argument("roots", nargs="*", help="one source root, or two for between mode")
    detection.add_argument("--config", help="explicit TOML configuration")
    detection.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="use cached embeddings only and require any decision provider to be local",
    )
    detection.add_argument(
        "--extraction-workers",
        type=int,
        help="source extraction/normalisation processes (default: 1; independent of --workers)",
    )
    detection.add_argument(
        "--workers", type=int, help="CPU processes for built-in primary scoring (default: 1)"
    )
    units = detection.add_mutually_exclusive_group()
    units.add_argument(
        "--file", dest="unit", action="store_const", const="file", help="compare entire files"
    )
    units.add_argument(
        "--method",
        dest="unit",
        action="store_const",
        const="method",
        help="compare methods/functions (default)",
    )
    detection.add_argument(
        "--scope",
        choices=["full", "body"],
        help="method comparison text: signature/body or body only",
    )
    detection.add_argument(
        "--python-soft-keywords",
        choices=["legacy", "syntax"],
        help="Python identifier roles: legacy compatibility or syntax-aware (explicit threshold)",
    )
    detection.add_argument("--min-lines", type=int, help="minimum nonblank method lines (5)")
    detection.add_argument("--max-lines", type=int, help="maximum nonblank method lines (500)")
    detection.add_argument("--include-nested", action=argparse.BooleanOptionalAction, default=None)
    detection.add_argument(
        "--include-constructors", action=argparse.BooleanOptionalAction, default=None
    )
    detection.add_argument(
        "--include-overlapping", action=argparse.BooleanOptionalAction, default=None
    )
    detection.add_argument("--parse-errors", choices=["skip-affected", "strict"])
    detection.add_argument("--mode", choices=["within", "between"])
    detection.add_argument(
        "--primary",
        "--primary-comparator",
        "--measure",
        dest="primary",
        help="decision comparator (default: line-lcs)",
    )
    detection.add_argument(
        "--secondary",
        "--secondary-comparator",
        dest="secondary",
        action="append",
        help="score accepted pairs; repeat for multiple IDs",
    )
    detection.add_argument(
        "--validate-pairs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="annotate accepted pairs with native decision-model validation",
    )
    detection.add_argument(
        "--decision-model",
        dest="decision_models",
        action="append",
        help="native decision model; repeat for consensus within the selected provider",
    )
    detection.add_argument(
        "--validation-url",
        "--validation-ollama-url",
        dest="validation_ollama_url",
        help="decision provider origin (default depends on --validation-provider)",
    )
    detection.add_argument("--validation-provider", choices=["ollama", "openrouter"])
    detection.add_argument(
        "--validation-api-key-env", help="environment variable holding provider key"
    )
    detection.add_argument("--validation-prompt", help="UTF-8 file of review instructions")
    detection.add_argument("--validation-source", choices=["original", "comparison"])
    detection.add_argument("--validation-timeout", type=float)
    detection.add_argument("--validation-min-probability", type=float)
    detection.add_argument("--validation-concurrency", type=int)
    detection.add_argument("--validation-max-pairs", type=int)
    detection.add_argument("--validation-question-type", choices=["choice", "noul", "score"])
    detection.add_argument("--validation-positive-threshold", type=float)
    detection.add_argument("--validation-negative-threshold", type=float)
    detection.add_argument(
        "--validation-context", type=int, help="require saved and loaded token context"
    )
    detection.add_argument(
        "--validation-review-band", type=float, help="review accepted headroom fraction [0,1]"
    )
    detection.add_argument(
        "--validation-record-requests", action=argparse.BooleanOptionalAction, default=None
    )
    detection.add_argument(
        "--classify-clones",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="annotate accepted pairs as T1, T2, T3S, T3M or T3W",
    )
    detection.add_argument(
        "--pair-filter",
        help="candidate strategy: none, size, bounds, identity, embedding, or plugin ID",
    )
    detection.add_argument("--filter-size-unit", choices=["characters", "tokens", "lines"])
    detection.add_argument("--filter-size-factor", type=float)
    detection.add_argument("--filter-embedding-backend", choices=["exact", "chroma"])
    detection.add_argument("--filter-embedding-distance", type=float)
    detection.add_argument(
        "--filter-model",
        help="installed candidate embedding model; defaults to selected Ollama settings",
    )
    detection.add_argument("--filter-ollama-url", help="candidate embedding provider endpoint")
    detection.add_argument("--filter-embedding-cache", help="candidate vector cache directory")
    detection.add_argument("--filter-model-digest")
    detection.add_argument("--filter-cache-identity")
    detection.add_argument("--filter-neighbors", type=int)
    detection.add_argument("--filter-search-ef", type=int)
    detection.add_argument("--filter-block-size", type=int)
    detection.add_argument(
        "--threshold", type=float, help="inclusive primary threshold; overrides calibrated default"
    )
    detection.add_argument(
        "--target",
        choices=["structural", "functional"],
        help="calibration target (default: structural); functional includes shared functionality",
    )
    detection.add_argument("--ollama-url", help="explicit Ollama endpoint base URL")
    detection.add_argument("--ollama-model", help="explicit, already installed embedding model")
    detection.add_argument("--embedding-cache", help="local embedding cache directory")
    detection.add_argument("--ollama-model-digest", dest="embedding_model_digest")
    detection.add_argument("--ollama-cache-identity", dest="embedding_cache_identity")
    detection.add_argument("--profile", choices=sorted(PROFILES))
    detection.add_argument(
        "--render",
        dest="rendering",
        choices=["source", "syntax"],
        help="comparison rendering (default: source); syntax requires an explicit threshold",
    )
    detection.add_argument(
        "--brace-style",
        choices=["separate", "attached-control"],
        help="syntax rendering opening-brace layout (default: separate)",
    )
    detection.add_argument(
        "--line-filter",
        choices=["none", "closing-braces"],
        help="syntax comparison-line filtering (default: none)",
    )
    detection.add_argument(
        "--layout",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="normalize line endings, trailing spaces, blank lines and indent",
    )
    detection.add_argument("--strip-comments", action=argparse.BooleanOptionalAction, default=None)
    detection.add_argument(
        "--python-whitespace",
        choices=["source", "canonical"],
        help="Python token spacing: source (default) or canonical (layout and explicit threshold)",
    )
    detection.add_argument(
        "--layout-literals",
        choices=["preserve", "normalize"],
        help=(
            "literal handling during Python source layout "
            "(default: preserve; retained literals with layout require an explicit threshold)"
        ),
    )
    detection.add_argument(
        "--normalize-identifiers", dest="identifiers", choices=["none", "blind", "consistent"]
    )
    detection.add_argument(
        "--normalize-literals", dest="literals", action=argparse.BooleanOptionalAction, default=None
    )
    detection.add_argument(
        "--preserve-calls",
        choices=["none", "capitalized", "all"],
        help="keep selected call-site names when renaming identifiers (default: none)",
    )
    detection.add_argument(
        "--language", dest="languages", choices=sorted(LANGUAGES), action="append"
    )
    detection.add_argument(
        "--include", action="append", help="relative include pattern; repeatable"
    )
    detection.add_argument(
        "--exclude", action="append", help="relative exclude pattern; repeatable"
    )
    detection.add_argument(
        "--force-language",
        choices=sorted(LANGUAGES),
        help="parse selected files as this language, e.g. C++ .h headers",
    )
    detection.add_argument("--encoding")
    detection.add_argument("--max-file-bytes", type=int)
    detection.add_argument("--cross-language", action=argparse.BooleanOptionalAction, default=None)
    detection.add_argument("--output", help="report directory, or '-' for JSON stdout")
    detection.add_argument(
        "--format", dest="formats", choices=["json", "html", "bundle"], action="append"
    )
    detection.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=None)
    detection.add_argument("--include-source", action=argparse.BooleanOptionalAction, default=None)
    detection.add_argument(
        "--python-dialect",
        choices=["python2", "python3", "python3-then-python2"],
        help=(
            "source dialect; fallback tries Python 2 only after "
            "whole-source Python 3 syntax rejection"
        ),
    )
    detection.add_argument(
        "--rust-try-macro",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="opt in to try! macro syntax compatibility without inferring a Rust edition",
    )
    detection.add_argument(
        "--java-underscore-identifiers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="opt in to underscore identifiers without inferring a Java source version",
    )
    detection.add_argument(
        "--cpp-local-for-macros",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="recover diagnosed local C++ loops, with consistent renaming for direct calls",
    )
    detection.add_argument(
        "--cpp-stream-macros",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="recover a diagnosed bare local C++ stream-setup macro",
    )
    detection.add_argument("--groups", choices=["none", "connected-components"])
    detection.add_argument("--fail-on-clones", action="store_true")
    commands.add_parser("detect", parents=[detection], help="compare units and write JSON/HTML")
    commands.add_parser(
        "extract", parents=[detection], help="extract units without scoring or provider access"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return the status for completed or failed execution.

    argv=None consumes sys.argv; a supplied list supports programmatic invocation.
    Argument help and usage/configuration errors may raise argparse SystemExit.
    Successful reports go to JSON stdout or a selected directory. Config errors use
    argparse's status 2; execution errors return 1, partial scans 3, clone-gate matches
    4, and interruption 130. Partial status takes precedence over the clone gate.
    """
    arguments = parser()
    args = arguments.parse_args(argv)
    if args.command in {"measures", "comparators"}:
        print("\n".join(available()))
        return 0
    if args.command == "languages":
        for language in sorted(LANGUAGES):
            lexical = "yes" if language in METHOD_LANGUAGES else "no"
            methods = "yes (requires parsing extra)" if language in METHOD_LANGUAGES else "no"
            print(f"{language}: raw/layout; lexical={lexical}; method={methods}")
        return 0
    if args.command is None:
        arguments.print_help()
        return 0
    try:
        if args.command == "models":
            from semclore.ollama import list_models

            print(json.dumps(list_models(args.ollama_url, args.timeout), indent=2))
            return 0
        if args.command == "cache":
            from pathlib import Path

            print(json.dumps(manage_cache(Path(args.directory), clear=args.action == "clear")))
            return 0
        config = load_config(args)
        report = detect(config, extract_only=args.command == "extract")
        if "bundle" in config.formats:
            if config.output is None:
                raise ConfigError("Bundle output requires a directory")
            print(f"Report: {config.output / 'manifest.json'}", file=sys.stderr)
        elif config.output is None:
            json.dump(report, sys.stdout, indent=2, allow_nan=False)
            sys.stdout.write("\n")
        else:
            destination = write_report(
                report, config.output, overwrite=config.overwrite, formats=config.formats
            )
            print(f"Report: {destination}", file=sys.stderr)
        if (
            config.threshold_provenance
            and config.threshold_provenance.get("source") == "calibrated"
        ):
            print(
                f"Calibrated {config.target} threshold for {config.primary}: "
                f"{config.threshold:.10g}",
                file=sys.stderr,
            )
        counts = report["statistics"]
        print(
            f"{counts['units']} units; {counts['primary_comparisons']} primary comparisons; "
            f"{counts['accepted_pairs']} accepted pairs; {report['run']['status']}",
            file=sys.stderr,
        )
        if report["run"]["status"] == "partial":
            return 3
        return 4 if args.fail_on_clones and report["statistics"]["accepted_pairs"] else 0
    except ConfigError as error:
        arguments.error(str(error))
    except (RunError, OSError) as error:
        print(f"semclore: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 2
