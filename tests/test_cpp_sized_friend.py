"""Native-clean sized return types must not turn a friend keyword into a name."""

import weakref
from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor
from semclore.normalization import Normalization, normalize
from semclore.rendering import render_syntax


def test_sized_return_friend_is_a_keyword_before_normalization():
    source = "struct V{unsigned long friend value(V a){return 1;}};"
    parser = TreeSitterExtractor("cpp")
    assert not parser.parser.parse(source.encode()).root_node.has_error
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    position = source.index("friend")
    assert not any(s.start <= position < s.end for s in analysis.lexical)


@pytest.mark.parametrize(
    "typ",
    [
        "unsigned",
        "signed",
        "short",
        "long",
        "long long",
        "unsigned long",
        "unsigned long long",
        "signed short",
    ],
)
@pytest.mark.parametrize("owner", ["struct", "class", "union"])
def test_clean_sized_return_roles_match_leading_friend(typ, owner):
    source = f"{owner} V{{public:{typ} friend value(V a){{return 1;}}}};"
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    calls = []

    class Measured:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = Measured()
    a = parser.analyze(source)
    reference = TreeSitterExtractor("cpp").analyze(source.replace(typ + " friend", "friend " + typ))
    assert not a.diagnostics and not reference.diagnostics
    assert a.lexical == reference.lexical and len(a.methods) == 1
    assert calls == [source.encode()]
    (method,) = a.methods
    data = source.encode()
    assert data[method.start : method.end] == f"{typ} friend value(V a){{return 1;}}".encode()
    options = Normalization(identifiers="consistent", literals=True)
    assert "friend" in normalize(source, "cpp", options, lexical_spans=a.lexical)
    classifier = CloneClassifier()
    classifier.prepare_file(
        source,
        "cpp",
        parser,
        a,
        [SimpleNamespace(id="f", start_byte=method.start, end_byte=method.end)],
    )
    assert "TOKEN:friend" in classifier.sequences["f"][1]
    assert "TOKEN:friend" in classifier.sequences["f"][2]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize("template", ["", "template<class T> "])
def test_original_sized_friend_context_preserves_keywords_and_utf8_spans(newline, template):
    fragment = template + "unsigned /* café */ long friend value(V a){return 1;}"
    source = ("// café\nint outside;struct V{\n" + fragment + "\n};int after;").replace(
        "\n", newline
    )
    parser = TreeSitterExtractor("cpp")
    a = parser.analyze(source)
    assert not a.diagnostics
    (m,) = a.methods
    raw = source.encode()
    text = raw[m.start : m.end].decode()
    context = (source, m.start, m.end)
    options = Normalization(identifiers="consistent", strip_comments=True)
    rendered = render_syntax(text, "cpp", options, source_context=context)
    assert "friend" in rendered and "outside" not in rendered and "after" not in rendered
    assert m.start_line == raw[: m.start].count(b"\n") + 1
    assert m.end_line == raw[: m.end - 1].count(b"\n") + 1
    with pytest.raises(ValueError, match="error-free"):
        render_syntax(text, "cpp", options)
    with pytest.raises(ValueError, match="context"):
        render_syntax(text[:-1], "cpp", options, source_context=context)
    reference = render_syntax(text.replace("friend", "inline"), "cpp", options)
    assert rendered == reference.replace("inline", "friend")


@pytest.mark.parametrize(
    "source",
    [
        "typedef unsigned long friend;friend value(friend a){return a;}",
        "struct V{unsigned long friend;};",
        "int value(int friend){return friend;}",
    ],
)
def test_c_identifiers_named_friend_remain_identifiers(source):
    a = TreeSitterExtractor("c").analyze(source)
    assert not a.diagnostics
    data = source.encode()
    positions = [s for s in a.lexical if data[s.start : s.end] == b"friend"]
    assert len(positions) == source.count("friend") and all(
        s.kind == "identifier" for s in positions
    )


def test_opaque_atoms_other_type_names_and_unrelated_errors_are_unchanged():
    source = (
        "typedef int Alias;struct V{unsigned long friend value(V a){"
        'const char*s=R"tag(friend)tag";/* friend */return call(a,1);}'
        "Alias named(V a){return 1;}};int broken( {"
    )
    p = TreeSitterExtractor("cpp")
    data = source.encode()
    a = p.analyze(source)
    from semclore.extraction import _syntax_diagnostics

    assert a.diagnostics == _syntax_diagnostics(p.parser.parse(data).root_node, data, "cpp")
    roles = [(data[s.start : s.end], s.kind) for s in a.lexical]
    assert (b"Alias", "identifier") in roles and (b"call", "call_identifier") in roles
    assert (b'R"tag(friend)tag"', "STR") in roles and (b"/* friend */", "comment") in roles
    assert b"friend" not in [text for text, kind in roles if kind == "identifier"]


def test_native_clean_sized_friend_tree_is_released_before_next_parse():
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    previous = []

    class Tree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class Measured:
        def parse(self, data):
            assert not previous or previous[-1]() is None
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = Measured()
    for _ in range(2):
        assert not parser.analyze("struct V{long long friend f(V a){return 1;}};").diagnostics


@pytest.mark.parametrize("indirection", ["", "*", "&"])
def test_sized_friend_function_declaration_keeps_keyword_in_file_analysis(indirection):
    source = f"struct V{{unsigned long friend{indirection} value(V);}};"
    a = TreeSitterExtractor("cpp").analyze(source)
    assert not a.diagnostics and not a.methods
    pos = source.index("friend")
    assert not any(s.start <= pos < s.end for s in a.lexical)


@pytest.mark.parametrize("rendering", ["source", "syntax"])
def test_serial_json_and_spawned_bundle_preserve_sized_friend_keyword(tmp_path, rendering):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    source = b"struct V{\r\nunsigned long friend value(V a){return 1;}\r\n};"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ["a.cpp", "b.cpp"]:
        (inputs / name).write_bytes(source)
    args = [
        "detect",
        str(inputs),
        "--force-language",
        "cpp",
        "--min-lines",
        "1",
        "--primary",
        "exact",
        "--threshold",
        "1",
        "--parse-errors",
        "strict",
        "--render",
        rendering,
        "--normalize-identifiers",
        "consistent",
        "--include-source",
        "--groups",
        "none",
        "--classify-clones",
    ]
    for fmt, workers in [("json", "1"), ("bundle", "2")]:
        assert (
            main(
                [
                    *args,
                    "--format",
                    fmt,
                    "--workers",
                    workers,
                    "--extraction-workers",
                    workers,
                    "--output",
                    str(tmp_path / fmt),
                ]
            )
            == 0
        )
    report = json.loads((tmp_path / "json/results.json").read_text())
    reader = BundleReader(tmp_path / "bundle")
    for kind in ["units", "pairs", "diagnostics"]:
        assert list(reader.records(kind)) == report[kind]
    assert report["run"]["status"] == "complete" and not report["diagnostics"]
    assert len(report["units"]) == len({u["id"] for u in report["units"]}) == 2
    for unit in report["units"]:
        fragment = source[unit["start_byte"] : unit["end_byte"]]
        assert fragment == b"unsigned long friend value(V a){return 1;}"
        assert unit["source"].encode() == fragment
        assert unit["source_hash"] == hashlib.sha256(fragment).hexdigest()
        assert unit["start_line"] == unit["end_line"] == 2
        assert "friend" in unit["comparison_text"] and "inline" not in unit["comparison_text"]
    (pair,) = report["pairs"]
    assert pair["primary_score"] == 1 and pair["clone_type"] == "T1"


def test_clean_keyword_roles_compose_with_existing_friend_retry():
    source = "struct V{unsigned long friend f(V a){return 1;}int friend g(V a){return 2;}};"
    p = TreeSitterExtractor("cpp")
    a = p.analyze(source)
    assert not a.diagnostics and len(a.methods) == 2
    data = source.encode()
    assert b"friend" not in [data[s.start : s.end] for s in a.lexical]
    options = Normalization(identifiers="consistent")
    assert normalize(source, "cpp", options, lexical_spans=a.lexical).count("friend") == 2


@pytest.mark.parametrize("same_function", [False, True])
def test_original_keyword_roles_survive_pointer_array_tree_views(same_function):
    body = "long**p=new long*[n];return 1;" if same_function else "return 1;"
    source = "struct V{unsigned long friend f(V a,int n){" + body + "}};"
    if not same_function:
        source += "long**g(int n){return new long*[n];}"
    p = TreeSitterExtractor("cpp")
    a = p.analyze(source)
    assert not a.diagnostics
    data = source.encode()
    assert b"friend" not in [data[s.start : s.end] for s in a.lexical]
    c = CloneClassifier()
    m = a.methods[0]
    c.prepare_file(
        source, "cpp", p, a, [SimpleNamespace(id="f", start_byte=m.start, end_byte=m.end)]
    )
    assert "TOKEN:friend" in c.sequences["f"][2]
