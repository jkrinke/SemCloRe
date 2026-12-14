"""Conditional constructor initialisers retain every branch and original span."""

import pytest

from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics


def test_conditional_constructor_initializers_are_accepted():
    source = "class C { C()\n#if A\n:this(1)\n#else\n:this(2)\n#endif\n{} C(int n){} }"
    result = TreeSitterExtractor("c_sharp").analyze(source)
    assert not result.diagnostics
    assert len(result.methods) == 2
    constructor = result.methods[0]
    assert constructor.kind == "constructor"
    assert source.encode()[constructor.start : constructor.end].endswith(b"#endif\n{}")


def test_non_boolean_preprocessor_literal_keeps_original_errors():
    source = "class C { C()\n#if 1\n:this(1)\n#else\n:this(2)\n#endif\n{} C(int n){} }"
    assert TreeSitterExtractor("c_sharp").analyze(source).diagnostics


def source_with(arms=None, condition="A"):
    arms = arms or [':this(First("α"))', ':this(Second("β"))']
    group = "#if " + condition + "\n" + arms[0] + "\n"
    for index, arm in enumerate(arms[1:]):
        group += ("#else" if index == len(arms) - 2 else "#elif B") + "\n" + arm + "\n"
    return (
        "class C { [Obsolete]\npublic C(int seed=1)\n"
        + group
        + "#endif\n{ Body(); } void Good(){} }"
    )


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize(
    "arms",
    [
        [':this(First("α"))', ':this(Second("β"))'],
        [':base(First("α"))', ':base(Second("β"))'],
        [':this(First("α"))', ':base(Second("β"))'],
        [':this(First("α"))', ':this(Third("γ"))', ':this(Second("β"))'],
    ],
)
@pytest.mark.parametrize("condition", ["A", "!A", "A && (B != false)"])
def test_all_arms_calls_literals_and_original_spans_are_retained(newline, arms, condition):
    from semclore.normalization import Normalization, normalize

    source = source_with(arms, condition).replace("\n", newline)
    raw = source.encode()
    parser = TreeSitterExtractor("c_sharp")
    result = parser.analyze(source)
    assert not result.diagnostics
    assert len(result.methods) == 2
    constructor = result.methods[0]
    assert constructor.start == raw.index(b"[Obsolete]")
    assert raw[constructor.start : constructor.end].endswith(b"{ Body(); }")
    assert raw[constructor.body_start : constructor.body_end] == b"{ Body(); }"
    assert constructor.start_line == raw[: constructor.start].count(b"\n") + 1
    assert constructor.end_line == raw[: constructor.end - 1].count(b"\n") + 1
    calls = [raw[s.start : s.end].decode() for s in result.lexical if s.kind == "call_identifier"]
    assert calls == (
        ["First", "Third", "Second", "Body"] if len(arms) == 3 else ["First", "Second", "Body"]
    )
    literals = [raw[s.start : s.end].decode() for s in result.lexical if s.kind == "STR"]
    assert literals == (['"α"', '"γ"', '"β"'] if len(arms) == 3 else ['"α"', '"β"'])
    text = normalize(
        source, "c_sharp", Normalization(strip_comments=True), lexical_spans=result.lexical
    )
    assert all(arm in text for arm in arms)
    assert "#if " + condition in text and "#else" in text and "#endif" in text
    assert len({(s.start, s.end) for s in result.lexical}) == len(result.lexical)
    assert all(a.end <= b.start for a, b in zip(result.lexical, result.lexical[1:], strict=False))


def test_classifier_uses_all_directives_and_arms_in_original_source_order():
    from types import SimpleNamespace

    from semclore.classification import CloneClassifier

    source = source_with()
    parser = TreeSitterExtractor("c_sharp")
    result = parser.analyze(source)
    constructor = result.methods[0]
    unit = SimpleNamespace(id="ctor", start_byte=constructor.start, end_byte=constructor.end)
    classifier = CloneClassifier()
    classifier.prepare_file(source, "c_sharp", parser, result, [unit])
    raw = classifier.sequences["ctor"][1]
    assert raw.count("TOKEN:#if") == raw.count("TOKEN:#else") == raw.count("TOKEN:#endif") == 1
    assert raw.count("TOKEN:First") == raw.count("TOKEN:Second") == raw.count("TOKEN:Body") == 1
    assert raw.index("TOKEN:First") < raw.index("TOKEN:#else") < raw.index("TOKEN:Second")
    assert raw.count('TOKEN:"α"') == raw.count('TOKEN:"β"') == 1


@pytest.mark.parametrize(
    "arms",
    [
        ['// first\n:this(First("x")) /* tail */', '/* second */ :this(Second("y")) // tail'],
        [':this(First(@"#if literal\n#endif"))', ':this(Second("y"))'],
        [":this(First(new int[]{1,2}))", ":this(Second(new int[]{3,4}))"],
        [":this(First(x => x + 1))", ":this(Second(x => x + 2))"],
    ],
)
def test_opaque_comments_and_argument_contexts(arms):
    source = source_with(arms)
    analysis = TreeSitterExtractor("c_sharp").analyze(source)
    assert not analysis.diagnostics
    raw = source.encode()
    if "// first" in source:
        comments = [raw[s.start : s.end].decode() for s in analysis.lexical if s.kind == "comment"]
        assert comments == ["// first", "/* tail */", "/* second */", "// tail"]


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.replace("#if A", "#if 1"),
        lambda s: s.replace("#if A", '#if "bad"'),
        lambda s: s.replace("#if A", "#if A + B"),
        lambda s: s.replace("#if A", "#if Call()"),
        lambda s: s.replace("#else", "#else invalid"),
        lambda s: s.replace("#endif", "#endif invalid"),
        lambda s: s.replace("#endif", ""),
        lambda s: s.replace("#else", "#elif B"),  # No complete else arm.
        lambda s: s.replace(':this(Second("β"))', ":this(Second()) :this(3)"),
        lambda s: s.replace(':this(Second("β"))', ":this(Second( )"),
        lambda s: s.replace(':this(First("α"))', ""),  # Cannot hide invalid first arm.
        lambda s: s.replace(':this(Second("β"))', ""),  # Cannot hide invalid else arm.
        lambda s: s.replace("Body();", "Body( ;"),
        lambda s: s + " class Bad { void F( {",
        lambda s: s.replace("#if A", "#if A\n#if B").replace("#else", "#endif\n#else"),
        lambda s: s.replace("public C(int seed=1)\n", "public C(int seed=1) "),  # Midline marker.
        lambda s: s.replace("seed=1", "seed="),
        lambda s: s.replace(
            ':this(First("α"))', ":this(() => { return 1; })"
        ),  # Unsupported statement context.
    ],
)
def test_uncertain_and_unrelated_errors_keep_exact_original_diagnostics(change):
    source = change(source_with())
    parser = TreeSitterExtractor("c_sharp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "c_sharp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_many_constructors_use_one_batch_per_phase():
    parser = TreeSitterExtractor("c_sharp")
    native, calls = parser.parser, []

    class Measured:
        def parse(self, data):
            calls.append(len(data))
            return native.parse(data)

    parser.parser = Measured()
    source = "\n".join(
        source_with()
        .replace("class C", "class C" + str(i))
        .replace("public C(", "public C" + str(i) + "(")
        for i in range(128)
    )
    result = parser.analyze(source)
    assert not result.diagnostics and len(result.methods) == 256
    assert len(calls) == 4


def test_clean_and_upstream_fixed_parses_bypass_probe_batches():
    from types import SimpleNamespace

    parser = TreeSitterExtractor("c_sharp")
    calls = []
    clean = SimpleNamespace(root_node=SimpleNamespace(has_error=False))

    class Fixed:
        def parse(self, data):
            calls.append(data)
            return clean

    parser.parser = Fixed()
    assert parser.parse(source_with().encode()) is clean
    assert len(calls) == 1
    assert parser.metadata["adapter_version"] == "4"


def test_native_trees_are_released_between_all_batches():
    import weakref

    parser = TreeSitterExtractor("c_sharp")
    native, previous = parser.parser, []

    class Tree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class Measured:
        def parse(self, data):
            if previous:
                assert previous[-1]() is None
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = Measured()
    assert not parser.parse(source_with().encode()).root_node.has_error
    assert len(previous) == 4


@pytest.mark.parametrize("phase", [2, 3, 4])
def test_unexpected_probe_shapes_restore_original_diagnostics(phase):
    parser = TreeSitterExtractor("c_sharp")
    native, calls = parser.parser, []
    source = source_with().encode()
    expected = _syntax_diagnostics(native.parse(source).root_node, source, "c_sharp")

    class Changed:
        def parse(self, data):
            calls.append(data)
            if len(calls) == phase:
                return native.parse(b"class Unrelated {}")
            return native.parse(data)

    parser.parser = Changed()
    # All three stages must prove their own shape, not just absence of errors.
    assert parser.analyze(source.decode()).diagnostics == expected
    assert calls[-1] == source


def test_extra_groups_in_one_header_do_not_merge_initializers():
    source = source_with().replace("#endif", "#endif\n#if B\n:this(3)\n#else\n:this(4)\n#endif")
    parser = TreeSitterExtractor("c_sharp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "c_sharp")
    assert parser.analyze(source).diagnostics == expected


def test_fake_directive_lines_inside_literals_do_not_create_groups():
    source = source_with(
        [':this(First(@"#if fake\n:this(9)\n#else\n:this(8)\n#endif"))', ':this(Second("y"))']
    )
    result = TreeSitterExtractor("c_sharp").analyze(source)
    assert not result.diagnostics
    assert len([s for s in result.lexical if s.kind == "STR"]) == 2
