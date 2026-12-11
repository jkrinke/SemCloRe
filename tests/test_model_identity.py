"""Declared cloud routing and digest-based loaded aliases retain strict identities."""

import copy

import pytest

from semclore.models import RunError
from tests.test_typed_validation import Typed
from tests.test_validation import Decisions, reviewer, source


class IdentityProvider:
    """Expose mutable catalogue identities independently of native answers."""

    def __init__(self, kind="noul"):
        self.native = Decisions() if kind == "choice" else Typed(kind)
        self.calls = self.native.calls
        self.catalogue = [{"name": "demo:latest", "digest": "digest-first"}]
        self.loaded = [{"name": "demo:latest", "digest": "digest-first", "context_length": 16384}]
        self.response_model = "demo"
        self.on_score = None

    def request(self, path, body=None):
        """Only metadata and native decisions are available; no fallback or pull."""
        if path in ("/api/tags", "/api/ps"):
            self.calls.append((path, body))
            return {"models": copy.deepcopy(self.catalogue if path == "/api/tags" else self.loaded)}
        response = self.native.request(path, body)
        if path == "/v1/systemone":
            response["model"] = self.response_model
            if self.on_score:
                self.on_score()
        return response


def validate(provider, kind="noul", **settings):
    """Exercise the public validation boundary and return preserved annotations."""
    selected = reviewer(provider, {"question_type": kind, **settings})
    pairs = [{"left": "0", "right": "1"}]
    stats = selected.validate(pairs, {"0": source(0), "1": source(1)})
    return stats, pairs[0]["validation"]["judgments"][0]


@pytest.mark.parametrize("kind", ["choice", "noul", "score"])
@pytest.mark.parametrize("response_model", ["demo", "demo:latest", "remote:27b"])
def test_declared_cloud_identity_preserves_requested_and_returned_names(kind, response_model):
    provider = IdentityProvider(kind)
    provider.catalogue[0].update(remote_host="https://ollama.com", remote_model="remote:27b")
    provider.response_model = response_model
    stats, judgment = validate(provider, kind, expected_model_digests={"demo": "digest-first"})
    assert judgment["model"] == "demo" and judgment["model_digest"] == "digest-first"
    assert judgment["response_model"] == response_model
    assert judgment["remote_host"] == "https://ollama.com"
    assert judgment["remote_model"] == "remote:27b"
    assert stats["models"][0]["remote_model"] == "remote:27b"
    assert not any(path == "/api/ps" for path, _ in provider.calls)


@pytest.mark.parametrize("response_model", ["unknown", "remote:27b", None, {}])
def test_undeclared_response_identity_fails(response_model):
    provider = IdentityProvider()
    provider.response_model = response_model
    with pytest.raises(RunError, match="invalid System One response"):
        validate(provider)


@pytest.mark.parametrize(
    "field,value", [("remote_model", "other:27b"), ("remote_host", "https://other")]
)
def test_cloud_routing_change_with_unchanged_digest_fails(field, value):
    provider = IdentityProvider()
    provider.catalogue[0].update(remote_host="https://ollama.com", remote_model="remote:27b")
    provider.on_score = lambda: provider.catalogue[0].update({field: value})
    with pytest.raises(RunError, match="changed during"):
        validate(provider)


@pytest.mark.parametrize(
    "routing",
    [
        {"remote_host": "https://ollama.com"},
        {"remote_model": "remote:27b"},
        {"remote_host": "", "remote_model": "remote:27b"},
        {"remote_host": "https://ollama.com", "remote_model": 1},
    ],
)
def test_incomplete_or_invalid_cloud_routing_fails_before_inference(routing):
    provider = IdentityProvider()
    provider.catalogue[0].update(routing)
    with pytest.raises(RunError, match="remote routing"):
        validate(provider)
    assert not any(path == "/v1/systemone" for path, _ in provider.calls)


def test_remote_context_requirement_cannot_be_satisfied_by_local_metadata():
    provider = IdentityProvider()
    provider.catalogue[0].update(remote_host="https://ollama.com", remote_model="remote:27b")
    with pytest.raises(RunError, match="required context for a remote"):
        validate(provider, expected_context_tokens=16384)
    assert not any(path == "/v1/systemone" for path, _ in provider.calls)


def test_loaded_alias_uses_digest_and_preserves_actual_name():
    provider = IdentityProvider()
    provider.loaded[0]["name"] = "existing-alias:16k"
    stats, judgment = validate(provider, expected_context_tokens=16384)
    assert stats["loaded_models"][0]["name"] == "existing-alias:16k"
    assert judgment["model"] == "demo" and judgment["response_model"] == "demo"


@pytest.mark.parametrize(
    "name,digest,context",
    [
        ("existing-alias:16k", "wrong", 16384),
        ("demo:latest", "wrong", 16384),
        ("demo:latest", None, 16384),
        ("existing-alias:16k", "digest-first", 4096),
        ("demo:latest", "digest-first", "16384"),
    ],
)
def test_loaded_identity_and_context_mismatches_fail(name, digest, context):
    provider = IdentityProvider()
    provider.loaded = [{"name": name, "digest": digest, "context_length": context}]
    with pytest.raises(RunError, match="identity|digest|context"):
        validate(provider, expected_context_tokens=16384)


def test_exact_loaded_name_with_wrong_digest_is_not_masked_by_another_alias():
    provider = IdentityProvider()
    provider.loaded.append({**provider.loaded[0], "name": "equivalent:latest"})
    provider.loaded[0]["digest"] = "wrong"
    with pytest.raises(RunError, match="digest"):
        validate(provider, expected_context_tokens=16384)


@pytest.mark.parametrize("catalogue", [True, False])
def test_ambiguous_model_metadata_fails(catalogue):
    provider = IdentityProvider()
    entries = provider.catalogue if catalogue else provider.loaded
    entries.append(copy.deepcopy(entries[0]))
    with pytest.raises(RunError, match="unambiguous|ambiguous"):
        validate(provider, expected_context_tokens=16384)
