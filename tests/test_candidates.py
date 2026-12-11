"""Independent candidate oracles, index/query lifetimes and scalability clocks."""

import itertools
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from semclore.candidates import CandidateContext, PairPolicy, load_candidates
from semclore.cli import parser
from semclore.config import load_config
from semclore.embeddings import EmbeddingSession
from semclore.engine import detect
from semclore.indexing import build_index
from semclore.measures import load_measure
from semclore.models import ConfigError, MeasureMetadata, RunContext, RunError, Snippet, SourceUnit
from semclore.timing import PhaseTimer


def unit(key, text, *, root="root0", language="python", physical=None, start=0, end=None):
    """Construct independent occurrences; physical ranges remain in original coordinates."""
    return SourceUnit(
        str(key),
        root,
        str(key) + ".py",
        language,
        text,
        text,
        "source",
        "original",
        (1, int(key) if physical is None else physical),
        start_byte=start,
        end_byte=start + max(1, len(text)) if end is None else end,
    )


def policy(mode="within", overlap=False, cross=False, kind="method"):
    """Express hard rules independently of the real CLI/config loader."""
    return PairPolicy(
        SimpleNamespace(mode=mode, include_overlapping=overlap, cross_language=cross, unit=kind)
    )


def context(rules=None, primary="nicad-lcs", threshold=0.3):
    """Own offline services; model calls are patched explicitly by tests that need them."""
    timer = PhaseTimer()
    return CandidateContext(
        RunContext({"representation": {"scope": "full", "test": "v1"}}),
        rules or policy(),
        timer,
        EmbeddingSession(timer),
        MeasureMetadata(
            primary, "distance" if primary in {"nicad-lcs", "edit-distance"} else "similarity", 0, 1
        ),
        threshold,
        dict(model="demo", cache_directory="", cosine_backend="numpy"),
    )


def edges(strategy, options, units, ctx, queries=None):
    """Exercise the real two-phase API, closing owned index and provider resources."""
    selected = load_candidates(strategy, options, ctx.primary, ctx.threshold)
    try:
        with build_index(units, selected, ctx) as index:
            return {
                (a.id, b.id)
                for a, b in index.query(queries, representation=ctx.run.config["representation"])
            }
    finally:
        ctx.embeddings.close()


def naive(units, rules, queries=None):
    """Enumerate a deliberately simple hard-rule oracle, independent of indexes."""
    result = []
    pairs = (
        itertools.combinations(units, 2) if queries is None else itertools.product(queries, units)
    )
    for a, b in pairs:
        if a.id == b.id or (rules.mode == "between" and a.root == b.root):
            continue
        if a.physical_identity == b.physical_identity:
            if rules.unit == "file" or (a.start_byte, a.end_byte) == (b.start_byte, b.end_byte):
                continue
            if not rules.overlapping and a.start_byte < b.end_byte and b.start_byte < a.end_byte:
                continue
        if not rules.cross_language and a.language != b.language:
            continue
        result.append(tuple(sorted([a.id, b.id])))
    return set(result)


@given(
    st.lists(
        st.tuples(
            st.integers(0, 3), st.integers(0, 10), st.integers(1, 8), st.booleans(), st.booleans()
        ),
        max_size=20,
    ),
    st.booleans(),
    st.booleans(),
    st.booleans(),
    st.booleans(),
)
@settings(max_examples=120, deadline=None)
def test_analytic_eligibility_matches_naive(data, between, overlap, cross, files):
    """Alias/interval/language counts must remain exact without an all-pairs pass."""
    units = [
        unit(
            i,
            "x",
            physical=phys,
            start=start,
            end=start + length,
            root="root1" if root else "root0",
            language="java" if lang else "python",
        )
        for i, (phys, start, length, root, lang) in enumerate(data)
    ]
    rules = policy(
        "between" if between else "within", overlap, cross, "file" if files else "method"
    )
    if between:
        wanted = naive(
            [u for u in units if u.root == "root1"], rules, [u for u in units if u.root == "root0"]
        )
    else:
        wanted = naive(units, rules)
    counts = rules.counts(units)
    assert counts["eligible_pairs"] == len(wanted)
    assert counts["possible_pairs"] == sum(
        counts[k]
        for k in [
            "eligible_pairs",
            "physical_self_exclusions",
            "overlap_exclusions",
            "language_exclusions",
        ]
    )


@given(
    st.lists(st.integers(0, 60), max_size=25),
    st.sampled_from([0.0, 0.1, 0.3, 0.7, 1.0]),
    st.booleans(),
)
@settings(max_examples=90, deadline=None)
def test_sorted_size_windows_equal_direct_symmetric_rule(sizes, factor, between):
    """Include exact fractional boundaries and empty sizes without integer rounding."""
    units = [
        unit(i, "x" * size, root="root1" if between and i % 2 else "root0")
        for i, size in enumerate(sizes)
    ]
    target = [u for u in units if u.root == "root1"] if between else units
    query = [u for u in units if u.root == "root0"] if between else None
    ctx = context(policy("between" if between else "within"))
    expected = {
        edge
        for edge in naive(target, ctx.policy, query)
        if (lambda a, b: not max(a, b) or abs(a - b) / max(a, b) <= factor)(
            sizes[int(edge[0])], sizes[int(edge[1])]
        )
    }
    assert (
        edges("size", dict(size_factor=factor, size_unit="characters"), target, ctx, query)
        == expected
    )


@pytest.mark.parametrize(
    "measure,threshold",
    [
        ("nicad-lcs", 0.3),
        ("nicad-lcs", 0.7),
        ("line-lcs", 0.8),
        ("levenshtein", 0.8),
        ("edit-distance", 2),
        ("exact", 1),
        ("exact", 0),
    ],
)
def test_proven_bounds_retain_every_primary_match(measure, threshold):
    """Use actual numeric kernels as the acceptance oracle, not the bound formula."""
    texts = ["", "a", "b", "a\nb", "a\nb\nc", "x\nx\nx", "abc", "abcdef", "a\n\nb"]
    units = [unit(i, text) for i, text in enumerate(texts)]
    ctx = context(primary=measure, threshold=threshold)
    candidate = edges("bounds", {}, units, ctx)
    kernel = load_measure(
        measure,
        {"backend": "python"} if measure in {"nicad-lcs", "levenshtein", "edit-distance"} else {},
    )
    kernel.prepare([Snippet(u.id, u.language, u.text) for u in units], RunContext({}))
    try:
        for a, b in itertools.combinations(units, 2):
            value = kernel.score(a.text, b.text)
            accepted = (
                value <= threshold
                if measure in {"nicad-lcs", "edit-distance"}
                else value >= threshold
            )
            if accepted:
                assert tuple(sorted([a.id, b.id])) in candidate
    finally:
        kernel.close()


@pytest.mark.parametrize(
    "size_unit,texts",
    [("tokens", ["a b", "a+b", "x y z z z"]), ("lines", ["a\nb", "x\ny", "a\nb\nc"])],
)
def test_size_units_have_explicit_comparison_semantics(size_unit, texts):
    units = [unit(i, text) for i, text in enumerate(texts)]
    result = edges("size", dict(size_factor=0, size_unit=size_unit), units, context())
    assert ("0", "1") in result if size_unit == "lines" else ("0", "1") not in result
    assert ("0", "2") not in result


class Provider:
    """Return explicit deterministic geometry; log every provider text submission."""

    def __init__(self):
        self.calls = []
        self.digest = "digest"
        self.dimension = 3

    def request(self, path, body=None):
        self.calls.append((path, body))
        if path == "/api/tags":
            return {"models": [{"name": "demo:latest", "digest": self.digest}]}
        vectors = []
        for text in body["input"]:
            values = [1.0, float(len(text) % 5 + 1), float(text.count("a") + 1)]
            vectors.append(values[: self.dimension])
        return {"model": "demo:latest", "embeddings": vectors}


@pytest.mark.parametrize("backend", ["exact", "chroma"])
@pytest.mark.parametrize("between", [False, True])
@pytest.mark.parametrize("cross", [False, True])
def test_embedding_retrieval_matches_scalar_radius_when_neighbors_exhaustive(
    backend, between, cross
):
    """Exercise real Chroma with explicit vectors; no implicit model or downloads."""
    if backend == "chroma":
        pytest.importorskip("chromadb")
    units = [
        unit(
            i,
            "a" * (i + 1),
            root="root1" if between and i % 2 else "root0",
            language="java" if i % 3 else "python",
        )
        for i in range(8)
    ]
    target = [u for u in units if u.root == "root1"] if between else units
    query = [u for u in units if u.root == "root0"] if between else None
    ctx = context(policy("between" if between else "within", cross=cross))
    provider = Provider()
    with patch("semclore.ollama.HTTPClient.request", provider.request):
        selected = load_candidates(
            "embedding",
            dict(
                embedding_backend=backend,
                embedding_distance=0.04,
                **({"neighbors": 20} if backend == "chroma" else {"block_size": 2}),
            ),
            ctx.primary,
            ctx.threshold,
        )
        try:
            with build_index(target, selected, ctx) as index:
                actual = {
                    (a.id, b.id)
                    for a, b in index.query(query, representation=ctx.run.config["representation"])
                }
                space = selected.space
                wanted = {
                    edge
                    for edge in naive(target, ctx.policy, query)
                    if 1 - space.score(units[int(edge[0])].text, units[int(edge[1])].text) <= 0.04
                }
                assert actual == wanted
                assert index.statistics["approximate"] == (backend == "chroma")
        finally:
            ctx.embeddings.close()
    sent = [text for path, body in provider.calls if path == "/api/embed" for text in body["input"]]
    assert len(sent) == len(set(sent)) == len(units)
    assert ctx.timer.phases["candidate_query"]["calls"] > 0


def test_target_index_reused_for_two_independent_queries():
    """New query snippets do not rebuild/re-embed targets or inherit prior query edges."""
    ctx = context(policy("between"))
    provider = Provider()
    target = [unit(0, "aaa", root="root1")]
    selected = load_candidates("embedding", {"embedding_distance": 2}, ctx.primary, ctx.threshold)
    with patch("semclore.ollama.HTTPClient.request", provider.request):
        with build_index(target, selected, ctx) as index:
            first = list(
                index.query([unit(1, "bb")], representation=ctx.run.config["representation"])
            )
            second = list(
                index.query([unit(2, "cccc")], representation=ctx.run.config["representation"])
            )
            assert {a.id for edge in first for a in edge} == {"0", "1"}
            assert {a.id for edge in second for a in edge} == {"0", "2"}
            assert index.manifest["target_units"] == 1
            with pytest.raises(ConfigError, match="representation"):
                index.query([unit(3, "x")], representation={})
        with pytest.raises(RunError, match="closed"):
            index.query()
    ctx.embeddings.close()
    assert [
        text for path, body in provider.calls if path == "/api/embed" for text in body["input"]
    ] == ["aaa", "bb", "cccc"]
    assert ctx.timer.phases["candidate_index_build"]["calls"] == 1


def config(tmp_path, *flags, command="detect"):
    """Use real CLI parsing and explicit cutoffs to isolate candidate behavior."""
    return load_config(
        parser().parse_args(
            [
                command,
                str(tmp_path),
                "--min-lines",
                "1",
                "--primary",
                "levenshtein",
                "--threshold",
                ".8",
                "--output",
                "-",
                *flags,
            ]
        )
    )


def test_engine_gates_secondary_and_reports_explicit_clocks(tmp_path):
    for name, text in [
        ("a", "def f(x):\n return x\n"),
        ("b", "def f(x):\n return x\n"),
        ("c", "def longer(x):\n return x+x+x+x+x+x+x+x\n"),
    ]:
        (tmp_path / (name + ".py")).write_text(text)
    baseline = detect(config(tmp_path))
    selected = detect(config(tmp_path, "--pair-filter", "bounds", "--secondary", "tfidf-cosine"))
    assert [(p["left"], p["right"]) for p in baseline["pairs"]] == [
        (p["left"], p["right"]) for p in selected["pairs"]
    ]
    assert (
        selected["statistics"]["primary_comparisons"]
        < baseline["statistics"]["primary_comparisons"]
    )
    assert selected["statistics"]["secondary_preparation_units"]["tfidf-cosine"] == 3
    times = selected["statistics"]["timings"]
    assert all(v["wall_seconds"] >= 0 and v["cpu_seconds"] >= 0 for v in times.values())
    assert times["total"]["wall_seconds"] >= times["primary_scoring"]["wall_seconds"]
    assert times["embedding_preparation"]["calls"] == 0
    assert selected["statistics"]["candidates"]["pruned_pairs"] > 0


def test_filter_primary_secondary_share_single_provider_preparation(tmp_path):
    (tmp_path / "a.py").write_text("def first(x):\n return x+1\n")
    (tmp_path / "b.py").write_text("def other(x):\n return x+1\n")
    cfg = config(
        tmp_path,
        "--primary",
        "ollama-cosine",
        "--threshold",
        "-1",
        "--ollama-model",
        "demo",
        "--embedding-cache",
        str(tmp_path / "cache"),
        "--pair-filter",
        "embedding",
        "--filter-embedding-distance",
        "2",
        "--secondary",
        "exact",
    )
    provider = Provider()
    with patch("semclore.ollama.HTTPClient.request", provider.request):
        result = detect(cfg)
    assert len(result["pairs"]) == 1
    assert result["statistics"]["timings"]["embedding_preparation"]["calls"] == 1
    assert len([1 for path, _ in provider.calls if path == "/api/embed"]) == 1
    assert result["statistics"]["comparator_activity"]["ollama-cosine"]["shared_preparation"]


def test_two_root_engine_indexes_second_folder_only(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for folder in [a, b]:
        (folder / "x.py").write_text("def f(x):\n return x\n")
    cfg = load_config(
        parser().parse_args(
            [
                "detect",
                str(a),
                str(b),
                "--min-lines",
                "1",
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--pair-filter",
                "size",
                "--filter-size-factor",
                "0",
                "--output",
                "-",
            ]
        )
    )
    result = detect(cfg)
    assert len(result["pairs"]) == 1
    assert result["statistics"]["candidates"]["index"]["target_units"] == 1
    assert result["statistics"]["candidates"]["query_direction"] == "root0-to-root1"
    assert result["statistics"]["eligible_pairs"] == 1


@pytest.mark.parametrize(
    "name,options",
    [
        ("none", {"size_factor": 0.2}),
        ("size", {}),
        ("size", {"size_factor": True}),
        ("size", {"size_factor": -1}),
        ("size", {"size_factor": float("nan")}),
        ("size", {"size_factor": 0.2, "size_unit": "bogus"}),
        ("bounds", {"size_factor": 0.2}),
        ("missing", {}),
        ("embedding", {}),
        ("embedding", {"embedding_distance": True}),
        ("embedding", {"embedding_distance": 3}),
        ("embedding", {"embedding_distance": 0.2, "embedding_backend": "bad"}),
        ("embedding", {"embedding_distance": 0.2, "neighbors": 0}),
        ("embedding", {"embedding_distance": 0.2, "block_size": False}),
        ("embedding", {"embedding_distance": 0.2, "neighbors": 2}),
        ("embedding", {"embedding_distance": 0.2, "unknown": True}),
        ("embedding", {"embedding_distance": 0.2, "index_directory": 3}),
    ],
)
def test_invalid_options_fail_before_source_or_provider(name, options):
    with pytest.raises(ConfigError):
        load_candidates(name, options, MeasureMetadata("nicad-lcs", "distance", 0, 1), 0.3)


def test_unsupported_primary_bound_rejected():
    with pytest.raises(ConfigError, match="proven"):
        load_candidates("bounds", {}, MeasureMetadata("tfidf-cosine", "similarity", 0, 1), 0.8)


def test_extract_does_not_build_index_or_contact_provider(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n return 1\n")
    cfg = config(
        tmp_path,
        "--pair-filter",
        "embedding",
        "--filter-model",
        "demo",
        "--filter-embedding-distance",
        ".2",
        command="extract",
    )
    with patch("semclore.ollama.HTTPClient", side_effect=AssertionError("provider")):
        result = detect(cfg, extract_only=True)
    assert result["statistics"]["timings"]["index_preparation"]["calls"] == 0
    assert not result["statistics"]["candidates"]["active"]


def test_toml_filter_options_and_cli_override(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        '[input]\nroots=["."]\n[comparison]\nthreshold=0.8\n[candidates]\nstrategy="size"\n[candidates.options]\nsize_factor=0.5\nsize_unit="lines"\n'
    )
    args = ["detect", "--config", str(path), "--output", "-", "--filter-size-factor", ".2"]
    cfg = load_config(parser().parse_args(args))
    assert cfg.filter_options == dict(size_factor=0.2, size_unit="lines")


def test_embedding_failure_closes_partial_index(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n return 1\n")
    cfg = config(
        tmp_path,
        "--pair-filter",
        "embedding",
        "--filter-model",
        "demo",
        "--filter-embedding-distance",
        ".2",
    )
    with patch("semclore.ollama.HTTPClient.request", side_effect=RunError("unavailable")):
        with pytest.raises(RunError):
            detect(cfg)


def test_incremental_embedding_model_or_dimension_change_rejected():
    provider = Provider()
    ctx = context()
    with patch("semclore.ollama.HTTPClient.request", provider.request):
        ctx.embeddings.acquire(ctx.provider_options, [Snippet("a", "python", "aaa")], ctx.run)
        provider.digest = "changed"
        with pytest.raises(RunError, match="model changed"):
            ctx.embeddings.acquire(ctx.provider_options, [Snippet("b", "python", "bbbb")], ctx.run)
        provider.digest = "digest"
        provider.dimension = 2
        with pytest.raises(RunError, match="dimensions changed"):
            ctx.embeddings.acquire(ctx.provider_options, [Snippet("c", "python", "ccccc")], ctx.run)
    ctx.embeddings.close()


def test_empty_target_and_empty_query_have_no_pairs():
    ctx = context()
    selected = load_candidates("size", {"size_factor": 0.2}, ctx.primary, ctx.threshold)
    with build_index([], selected, ctx) as index:
        assert list(index.query()) == []
    ctx.embeddings.close()


def test_levenshtein_bound_preserves_float_boundary():
    """1-distance/max and min/max are not interchangeable at an inclusive float tie."""
    threshold = 1 - 7 / 10
    ctx = context(primary="levenshtein", threshold=threshold)
    assert edges("bounds", {}, [unit(0, "abc"), unit(1, "abcXXXXXXX")], ctx) == {("0", "1")}


def test_query_index_timing_is_not_repeated_and_scope_is_guarded():
    ctx = context(policy("between"))
    selected = load_candidates("size", dict(size_factor=0.3), ctx.primary, ctx.threshold)
    with build_index([unit(0, "abc", root="root1")], selected, ctx) as index:
        for i in [1, 2]:
            assert list(
                index.query([unit(i, "abc")], representation=ctx.run.config["representation"])
            )
        assert index.statistics["index_reused"]
        assert ctx.timer.phases["index_preparation"]["calls"] == 1
        assert ctx.timer.phases["query_preparation"]["calls"] == 2
    assert not selected.sorted_targets and not selected.targets
    ctx.embeddings.close()


def test_embedding_model_pin_enforced_on_shared_preparation():
    provider = Provider()
    ctx = context()
    with patch("semclore.ollama.HTTPClient.request", provider.request):
        ctx.embeddings.acquire(ctx.provider_options, [Snippet("a", "python", "aaa")], ctx.run)
        with pytest.raises(RunError, match="pin"):
            ctx.embeddings.acquire(
                {**ctx.provider_options, "expected_model_digest": "wrong"},
                [Snippet("a", "python", "aaa")],
                ctx.run,
            )
    ctx.embeddings.close()


def test_missing_optional_dependency_is_a_configuration_error(monkeypatch):
    import builtins

    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "numpy":
            raise ImportError("not installed")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    with pytest.raises(ConfigError, match="performance"):
        load_candidates(
            "embedding", {"embedding_distance": 0.2}, MeasureMetadata("x", "similarity", 0, 1), 0.8
        )


@pytest.mark.parametrize(
    "text",
    [
        "[candidates]\nstrategy=3",
        '[candidates]\nstrategy="size"\noptions=3',
        '[candidates]\nstrategy="embedding"\n[candidates.options]\nprovider=3',
        '[candidates]\nstrategy="embedding"\n[candidates.options]\nindex_directory=3',
        '[candidates]\nstrategy="embedding"\n[candidates.options.provider]\ncache_directory=3',
        '[candidates]\nstrategy="size"\n[candidates.options]\nsize_factor=nan',
    ],
)
def test_invalid_candidate_toml_reports_config_error(tmp_path, text):
    path = tmp_path / "run.toml"
    path.write_text('[input]\nroots=["."]\n[comparison]\nthreshold=0.8\n' + text)
    with pytest.raises(ConfigError):
        load_config(parser().parse_args(["detect", "--config", str(path), "--output", "-"]))


def test_provider_paths_and_cli_server_override(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(
        '[input]\nroots=["."]\n[comparison]\nthreshold=0.8\n[candidates]\nstrategy="embedding"\n[candidates.options]\nindex_directory="scratch"\n[candidates.options.provider]\ncache_directory="vectors"\nmodel="demo"'
    )
    cfg = load_config(
        parser().parse_args(
            [
                "detect",
                "--config",
                str(path),
                "--output",
                "-",
                "--filter-ollama-url",
                "http://localhost:7777",
                "--filter-embedding-cache",
                "",
            ]
        )
    )
    assert cfg.filter_options["index_directory"] == str(tmp_path / "scratch")
    assert cfg.filter_options["provider"]["cache_directory"] == ""
    assert cfg.filter_options["provider"]["base_url"] == "http://localhost:7777"


def test_empty_embedding_index_avoids_provider_requests():
    ctx = context()
    selected = load_candidates("embedding", {"embedding_distance": 0.2}, ctx.primary, ctx.threshold)
    with patch("semclore.ollama.HTTPClient.request", side_effect=AssertionError("network")):
        with build_index([], selected, ctx) as index:
            assert list(index.query()) == []
    ctx.embeddings.close()


def test_chroma_overfetch_ignores_aliases_and_scratch_has_no_stale_collection(tmp_path):
    pytest.importorskip("chromadb")
    ctx = context()
    provider = Provider()
    units = [
        unit(0, "aaa", physical=1),
        unit(1, "aaa", physical=1),
        unit(2, "aaa", physical=1),
        unit(3, "aaab"),
    ]
    options = dict(
        embedding_backend="chroma",
        embedding_distance=2,
        neighbors=1,
        index_directory=str(tmp_path / "chroma"),
    )
    with patch("semclore.ollama.HTTPClient.request", provider.request):
        selected = load_candidates("embedding", options, ctx.primary, ctx.threshold)
        with build_index(units, selected, ctx) as index:
            actual = {(a.id, b.id) for a, b in index.query()}
            assert actual == {("0", "3"), ("1", "3"), ("2", "3")}
            assert index.statistics["query_calls"] > len(units)
            client = selected.client
        assert client.list_collections() == []
    ctx.embeddings.close()


@pytest.mark.parametrize(
    "failure",
    [
        "duplicate",
        "unknown",
        "ineligible",
        "exception",
        "metadata",
        "factory",
        "conflict",
        "duplicate-id",
    ],
)
def test_candidate_plugin_loading_and_contracts(tmp_path, monkeypatch, failure):
    """Real plugin dispatch must reject malformed edges instead of publishing bad reports."""
    from semclore.candidates import CandidateMetadata, ExhaustiveCandidates

    (tmp_path / "a.py").write_text("def f():\n return 1\n")
    (tmp_path / "b.py").write_text("def f():\n return 1\n")
    name = "size" if failure == "conflict" else "custom"

    class Plugin(ExhaustiveCandidates):
        metadata = CandidateMetadata(name, api_version=2 if failure == "metadata" else 1)

        def query(self, queries=None):
            if failure == "exception":
                raise ValueError("broken index")
            data = list(super().query(queries))
            a, b = data[0]
            if failure == "unknown":
                yield replace(a, id="foreign"), b
            elif failure == "ineligible":
                yield a, a
            else:
                yield a, b
                yield a, b

    class Entry:
        def __init__(self):
            self.name = name

        def load(self):
            if failure == "factory":
                raise ValueError("factory failed")
            return Plugin

    from importlib import metadata as package_metadata

    original = package_metadata.entry_points
    monkeypatch.setattr(
        "semclore.candidates.metadata.entry_points",
        lambda *, group: (
            ([Entry(), Entry()] if failure == "duplicate-id" else [Entry()])
            if group == "semclore.candidates"
            else original(group=group)
        ),
    )
    cfg = config(tmp_path, "--pair-filter", name)
    with pytest.raises(
        ConfigError if failure in {"metadata", "factory", "conflict", "duplicate-id"} else RunError
    ):
        detect(cfg)


@given(st.lists(st.text(alphabet="ab\n\r", max_size=20), max_size=20))
def test_identity_candidates_match_metric_oracle(texts):
    """Exact index equals exhaustive zero-distance primary, including line endings."""
    units = [unit(i + 1, text) for i, text in enumerate(texts)]
    ctx = context(threshold=0)
    measure = load_measure("nicad-lcs", {})
    snippets = [Snippet(u.id, u.language, u.text) for u in units]
    measure.prepare(snippets, ctx.run)
    expected = {
        tuple(sorted((a.id, b.id)))
        for a, b in itertools.combinations(units, 2)
        if measure.score(a.text, b.text) == 0
    }
    assert edges("identity", {}, units, ctx) == expected


@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_identity_query_and_hard_rules(cross, overlap):
    """Repeated target queries retain language, root and physical-overlap rules."""
    units = [
        unit(1, "a\nb", physical=9),
        unit(2, "a\nb", root="other"),
        unit(3, "a\nb", language="java"),
        unit(4, "different"),
    ]
    queries = [unit(5, "a\nb", physical=9), unit(6, "a\nb", root="other")]
    rules = policy(mode="between", cross=cross, overlap=overlap)
    expected = naive(units, rules, queries)
    expected = {edge for edge in expected if "4" not in edge}
    assert edges("identity", {}, units, context(rules, threshold=0), queries) == expected


@pytest.mark.parametrize(
    "primary,threshold,options",
    [("nicad-lcs", 0.1, {}), ("exact", 0, {}), ("nicad-lcs", 0, {"x": 1})],
)
def test_identity_rejects_incompatible_configuration(primary, threshold, options):
    """Never silently discard matches for a different metric or threshold."""
    with pytest.raises(ConfigError):
        load_candidates("identity", options, context(primary=primary).primary, threshold)
