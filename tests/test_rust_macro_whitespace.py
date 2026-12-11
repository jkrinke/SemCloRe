"""Rust macro whitespace must not hide functions or change original locations."""

import pytest

from semclore.extraction import TreeSitterExtractor


@pytest.mark.parametrize(
    "definition",
    [
        "macro_rules ! id { ($x:expr) => { $x }; }",
        "macro_rules! id { ($ x:expr) => { $ x }; }",
    ],
)
def test_native_valid_macro_whitespace_is_accepted(definition):
    source = definition + "\nfn f()->i32{id!(1)}\n"
    analysis = TreeSitterExtractor("rust").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert source.encode()[method.start : method.end] == b"fn f()->i32{id!(1)}"


@pytest.mark.parametrize("gap", [" ", "\t", "\n", "\r\n", "\r\r\n", " \t\n "])
@pytest.mark.parametrize("placement", ["bang", "name", "both"])
def test_original_method_and_lexical_coordinates(gap, placement):
    from semclore.normalization import Normalization, normalize

    bang = gap if placement in {"bang", "both"} else ""
    name = gap if placement in {"name", "both"} else ""
    source = (
        "// café\nmacro_rules" + bang + "! id { ($" + name + "x:expr) => { $" + name + "x }; }\n"
        '#[allow(dead_code)]\nfn café(x:i32)->i32{let s="é macro_rules ! $ x"; call(x)}\n'
    )
    raw = source.encode()
    analysis = TreeSitterExtractor("rust").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    start = raw.index(b"#[allow")
    end = raw.index(b"\n", raw.index(b"fn caf"))
    assert (method.start, method.end) == (start, end)
    assert method.name == "café"
    assert method.start_line == raw[:start].count(b"\n") + 1
    assert method.end_line == raw[: end - 1].count(b"\n") + 1
    assert (
        raw[method.body_start : method.body_end] == b'{let s="\xc3\xa9 macro_rules ! $ x"; call(x)}'
    )
    assert [raw[s.start : s.end] for s in analysis.lexical if s.kind == "STR"] == [
        '"é macro_rules ! $ x"'.encode()
    ]
    assert [raw[s.start : s.end] for s in analysis.lexical if s.kind == "call_identifier"] == [
        b"call"
    ]
    text = normalize(
        source, "rust", Normalization(strip_comments=True), lexical_spans=analysis.lexical
    )
    assert '"é macro_rules ! $ x"' in text
    assert "macro_rules" + bang + "!" in text


@pytest.mark.parametrize(
    "protected",
    [
        '"macro_rules ! id { ($ x:expr) => {$ x}; }"',
        'r###"macro_rules ! id { ($ x:expr) => {$ x}; }"###',
        'b"macro_rules ! $ x"',
        'br#"macro_rules ! $ x"#',
    ],
)
def test_literals_and_nested_comments_are_opaque(protected):
    source = (
        "macro_rules ! id { ($ x:expr) => {$ x}; }\n"
        "/* macro_rules ! outer /* $ x */ macro_rules ! nested */\n"
        "fn f(){let s=" + protected + ";}\n"
    )
    analysis = TreeSitterExtractor("rust").analyze(source)
    assert not analysis.diagnostics
    raw = source.encode()
    assert [raw[s.start : s.end] for s in analysis.lexical if s.kind == "STR"] == [
        protected.encode()
    ]
    assert any(
        raw[s.start : s.end] == b"/* macro_rules ! outer /* $ x */ macro_rules ! nested */"
        for s in analysis.lexical
        if s.kind == "comment"
    )


@pytest.mark.parametrize(
    "source",
    [
        "macro_rules ! id { ($ x:expr) => {$ x}; } fn bad( {",
        "macro_rules ! id { ($ x:expr) => {$ x}; } fn f(){let x=;}",
        "macro_rules ! id { ($ x:expr) => {$ x}; } fn f()->Result<i32,()>{try!(Ok(1))}",
        "macro_rules ! id { ($ x:expr) => {$ x};",  # Missing closing delimiter.
        "macro_rules ! id { ($ :expr) => {$ }; }",  # Missing binding name.
        "macro_rules /* gap */ ! id { ($x:expr) => {$x}; }",  # Outside this adapter.
        "macro_rules! id { ($ /* gap */ x:expr) => {$x}; }",
        "macro_rules! id { ($ café:expr) => {$ café}; }",  # Unicode gap target excluded.
        'fn f(){let s="macro_rules ! $ x";} fn bad( {',
        "fn f(){} /* macro_rules ! $ x */ fn bad( {",
        "macro_rules_ ! id { ($x:expr) => {$x}; }",
    ],
)
def test_uncertain_or_unrelated_errors_keep_original_diagnostics(source):
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor("rust")
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "rust")
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_compact_and_upstream_fixed_inputs_do_not_retry():
    parser = TreeSitterExtractor("rust")
    native, calls = parser.parser, []

    class Parser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = Parser()
    compact = b"macro_rules! id {($x:expr)=>{$x};} fn f(){}"
    assert not parser.parse(compact).root_node.has_error
    assert calls == [compact]
    assert parser.metadata["adapter_version"] == "3"
    assert TreeSitterExtractor("go").metadata["adapter_version"] == "2"


def test_only_two_native_parses_for_many_definitions():
    parser = TreeSitterExtractor("rust")
    native, calls = parser.parser, []

    class Parser:
        def parse(self, data):
            calls.append(len(data))
            return native.parse(data)

    parser.parser = Parser()
    source = ("macro_rules ! id {($ x:expr)=>{$ x};}\n" * 256 + "fn f(){}").encode()
    tree = parser.parse(source)
    assert not tree.root_node.has_error and len(calls) == 2
    assert tree.root_node.end_byte == len(source)


def test_classifier_reads_original_macro_atoms_and_unshifted_method_tokens():
    from types import SimpleNamespace

    from semclore.classification import CloneClassifier

    prefix = "macro_rules ! id {($ x:expr)=>{$ x};}\n"
    method = "fn f(){let x=call(1); macro_rules! local {($z:expr)=>{$z};}}"
    results = []
    for source in [method, prefix + method]:
        parser = TreeSitterExtractor("rust")
        analysis = parser.analyze(source)
        (region,) = analysis.methods
        classifier = CloneClassifier()
        unit = SimpleNamespace(id="method", start_byte=region.start, end_byte=region.end)
        classifier.prepare_file(source, "rust", parser, analysis, [unit])
        results.append(classifier.sequences["method"])
    assert results[0] == results[1]


def test_failed_native_tree_released_before_retry():
    import weakref

    parser = TreeSitterExtractor("rust")
    native, previous = parser.parser, []

    class Tree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class Parser:
        def parse(self, data):
            if previous:
                assert previous[-1]() is None
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = Parser()
    assert not parser.parse(b"macro_rules ! id {($ x:expr)=>{$ x};} fn f(){}").root_node.has_error
    assert len(previous) == 2


def test_upstream_fixed_grammar_bypasses_spaced_atom_retry():
    from types import SimpleNamespace

    parser = TreeSitterExtractor("rust")
    calls = []
    fixed = SimpleNamespace(root_node=SimpleNamespace(has_error=False))

    class Parser:
        def parse(self, data):
            calls.append(data)
            return fixed

    parser.parser = Parser()
    source = b"macro_rules ! id {($ x:expr)=>{$ x};} fn f(){}"
    assert parser.parse(source) is fixed
    assert calls == [source]


def test_clean_candidate_without_expected_atoms_restores_original_errors():
    import weakref

    parser = TreeSitterExtractor("rust")
    native, previous, calls = parser.parser, [], []

    class Tree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class Parser:
        def parse(self, data):
            if previous:
                assert previous[-1]() is None
            calls.append(data)
            # A clean parse alone cannot authorize an unrelated replacement tree.
            tree = Tree(native.parse(b"fn unrelated(){}" if len(calls) == 2 else data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = Parser()
    source = b"macro_rules ! id {($ x:expr)=>{$ x};} fn f(){}"
    assert parser.parse(source).root_node.has_error
    assert len(calls) == 3 and calls[-1] == source


def test_coordinate_boundaries_do_not_absorb_deleted_layout():
    from semclore.rust_whitespace import _Coordinates, _Edit

    coordinates = _Coordinates(b"$ \r\n x", [_Edit(1, 5, 0, 6, "metavariable")])
    assert coordinates.end(1) == 1  # End of the preceding '$'.
    assert coordinates.start(1) == 5  # Start of the following 'x'.
    assert coordinates.end(2) == 6  # End of the complete original atom.


def test_source_only_node_interface_does_not_expose_native_view_coordinates():
    parser = TreeSitterExtractor("rust")
    root = parser.parse(b"macro_rules ! id {($ x:expr)=>{$ x};} fn f(){}").root_node
    with pytest.raises(AttributeError):
        _ = root.start_point
    with pytest.raises(AttributeError):
        _ = root.text
