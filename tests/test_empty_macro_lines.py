"""Empty function macros must end at their original physical line.

These authored controls cover silent method loss as well as reported errors.
They deliberately compare against the native tree on unsupported inputs: an
unrelated error must roll back the entire compatibility transaction.
"""

import pytest

from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_empty_macro_does_not_hide_the_next_function(language):
    source = "#define EMPTY(x) \nint f(void){return 1;}\n"
    analysis = TreeSitterExtractor(language).analyze(source)
    assert not analysis.diagnostics
    assert [method.name for method in analysis.methods] == ["f"]


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize("tail", [" ", "\t", " \t"])
@pytest.mark.parametrize("ending", ["", "\n"])
def test_adjacent_definitions_keep_original_method_and_literal_spans(
    language, newline, tail, ending
):
    source = (
        "// café\n#define A(x)"
        + tail
        + "\n#define B(...)"
        + tail
        + '\n#define VALUE 7\nint f(void){const char*s="café";/* retained */return VALUE;} '
        + ending
    ).replace("\n", newline)
    raw = source.encode()
    analysis = TreeSitterExtractor(language).analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert method.name == "f" and method.start == raw.index(b"int f")
    assert raw[method.start : method.end].endswith(b"}")
    assert method.start_line == raw[: method.start].count(b"\n") + 1
    assert method.end_line == raw[: method.end - 1].count(b"\n") + 1
    atoms = [raw[span.start : span.end] for span in analysis.lexical]
    assert '"café"'.encode() in atoms and b"/* retained */" in atoms


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize(
    "middle",
    [
        "#if FLAG\n#define A() \n#else\nint left(void){return 1;}\n#endif\n",
        "#if FLAG\n#define A() \n#elif OTHER\nint left(void){return 1;}\n#endif\n",
        "#define A() \n#if FLAG\nint left(void){return 1;}\n#else\n"
        "int right(void){return 2;}\n#endif\n",
        "#define A() \n#define B() \n#if FLAG\n#define C() \n#else\n#define D() \n#endif\n",
        "#define A() \n#define B(x) ((x)+1)\n#define C() \nconst int value=1;\n",
        "#define A() \n/* untouched */\n#define B() \n#pragma once\n",
    ],
)
def test_swallowed_definitions_and_conditional_headers_are_restored(language, middle):
    source = middle + "int f(void){return 3;}\n"
    parser = TreeSitterExtractor(language)
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    expected = [name for name in ("left", "right", "f") if "int " + name in source]
    assert [method.name for method in analysis.methods] == expected
    # A reference spelling without the triggering whitespace must retain the
    # same whole syntax structure, including both conditional arms and macros.
    reference = source.replace("() \n", "()\n")
    # Native extras may attach the same comment to the macro or its parent.
    # Its bytes/bounds are checked separately by the opaque-atom guard.
    actual_tree = str(parser.parse(source.encode()).root_node).replace(" (comment)", "")
    reference_tree = str(parser.parse(reference.encode()).root_node).replace(" (comment)", "")
    assert actual_tree == reference_tree


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize(
    "ending",
    [
        "int broken( {\n",
        "#if FLAG\nint f(void){return 0;}\n",
        "#define EACH(i,n) for(int i=0;i<n;++i)\nint f(void){EACH(i,3){}return 0;}\n",
    ],
)
def test_unrelated_errors_roll_back_all_adjacent_repairs(language, ending):
    source = "#define A() \n#define B() \n" + ending
    parser = TreeSitterExtractor(language)
    raw = source.encode()
    expected = _syntax_diagnostics(parser._parse_view(raw).root_node, raw, language)
    assert expected
    assert parser.analyze(source).diagnostics == expected


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize(
    "definition",
    [
        "#define A() \\\nint body;\n",
        "#define A() \\\r\nint body;\n",
        "#define A() value\n",
        "#define OBJECT \n",
        "#define A( \n",
        "int x; #define A() \n",
    ],
)
def test_continuations_nonempty_and_malformed_headers_are_not_rewritten(language, definition):
    parser = TreeSitterExtractor(language)
    source = (definition + "int f(void){return 0;}\n").encode()
    expected = str(parser._parse_view(source).root_node)
    assert str(parser.parse(source).root_node) == expected


def test_phantom_definition_in_newly_exposed_literal_cannot_be_accepted():
    source = (
        '#define A() \nconst char*s=R"tag(\n#define PHANTOM() \n'
        'int hidden(){return 0;}\n)tag";\nint f(){return 1;}\n'
    )
    parser = TreeSitterExtractor("cpp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser._parse_view(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_many_adjacent_macros_use_batched_retries_without_retaining_trees(language):
    import weakref

    parser = TreeSitterExtractor(language)
    native, previous = parser.parser, []

    class Tree:
        # Native trees cannot be weak-referenced; this owner tracks their lifetime.
        def __init__(self, tree):
            self.tree = tree

        @property
        def root_node(self):
            return self.tree.root_node

    class MeasuredParser:
        def parse(self, data):
            if previous:
                assert previous[-1]() is None
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = MeasuredParser()
    source = "".join(f"#define M{i}() \n" for i in range(128)) + "int f(void){return 1;}\n"
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    assert [method.name for method in analysis.methods] == ["f"]
    assert len(previous) <= 4


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("separator", ["\r", "\r\n", "\n", "\\\n", "\\\r\n"])
def test_multiline_parameter_headers_are_outside_the_physical_line_repair(language, separator):
    parser = TreeSitterExtractor(language)
    source = ("#define A(x," + separator + "y) \nint f(void){return 1;}\n").encode()
    expected = str(parser._parse_view(source).root_node)
    assert str(parser.parse(source).root_node) == expected
