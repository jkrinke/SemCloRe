"""A following identifier statement must not hide a complete pointer-array tail."""

import pytest

from semclore.extraction import TreeSitterExtractor


def test_pointer_array_followed_by_identifier_statement():
    source = "void f(int n){auto p=new int*[n];p=p;}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    assert [method.name for method in analysis.methods] == ["f"]


def test_validation_tree_must_match_the_exact_original_fragment_bytes():
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    source = b"void f(int n){auto p=new int*[n];p=p;}"
    expected = _syntax_diagnostics(native.parse(source).root_node, source, "cpp")
    assert expected

    class ChangedBatchParser:
        def parse(self, data):
            if b"__SemCloRePointerValidation" in data:
                data = data.replace(b"p=p", b"p=q")
            return native.parse(data)

    parser.parser = ChangedBatchParser()
    assert parser.analyze(source.decode()).diagnostics == expected


@pytest.mark.parametrize("typ", ["int", "unsigned long", "T", "ns::T", "Box<int>"])
@pytest.mark.parametrize("stars", ["*", "**", "* \n * "])
@pytest.mark.parametrize("following", ["p=p;", "consume(p);", "p++;"])
def test_type_prefix_pointer_depth_and_following_statement_survive(typ, stars, following):
    source = f"void f(int n){{auto p=new {typ}{stars}[n];{following}}}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert source.encode()[method.start : method.end] == source.encode()


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
def test_original_stars_literals_roles_and_lines_remain_authoritative(newline):
    from types import SimpleNamespace

    from semclore.classification import CloneClassifier
    from semclore.normalization import Normalization, normalize
    from semclore.rendering import render_syntax

    source = (
        '// café\nvoid f(int n){\nconst char*s="café*[n]";\n'
        'auto p=new Box<int>**[n];\np=p;use("a,b",p);\n}'
    ).replace("\n", newline)
    raw = source.encode()
    parser = TreeSitterExtractor("cpp")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert method.start == raw.index(b"void f") and method.end == len(raw)
    assert method.start_line == 2 and method.end_line == raw.count(b"\n") + 1
    roles = {(raw[s.start : s.end], s.kind) for s in analysis.lexical}
    assert ('"café*[n]"'.encode(), "STR") in roles and (b'"a,b"', "STR") in roles
    assert (b"use", "call_identifier") in roles
    options = Normalization(strip_comments=True)
    assert "new Box<int>**[n]" in normalize(source, "cpp", options, lexical_spans=analysis.lexical)
    rendered = render_syntax(source, "cpp", options)
    assert "* * [ n ]" in rendered and "p = p" in rendered
    classifier = CloneClassifier()
    classifier.prepare_file(
        source,
        "cpp",
        parser,
        analysis,
        [SimpleNamespace(id="f", start_byte=method.start, end_byte=method.end)],
    )
    assert classifier.sequences["f"][1].count("TOKEN:*") == 3


@pytest.mark.parametrize(
    "source",
    [
        "void f(int n){auto p=new int*[n+1];p=p;}",
        "void f(int n){auto p=new int*[get(n)];p=p;}",
        "void f(int n){auto p=new int*[n];++p;}",
        "void f(int n){auto p=new int* /* gap */ [n];p=p;}",
        "void f(int n){auto p=new (arena) int*[n];p=p;}",
        "void f(int n){auto p=new int*[n;p=p;}",
        "void f(int n){auto p=new int*[n];p=p}",
        "int** f(int n,int**p){if(n)return new int*[n];p=p;}",
        "void f(int n){auto p=new int*[n];p=p;}int broken( {",
        '#define ALLOC new int*[n]\nconst char*s=R"x(new int*[n];p=p;)x";int broken( {',
    ],
)
def test_unsupported_splits_and_unrelated_errors_keep_original_diagnostics(source):
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor("cpp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


@pytest.mark.parametrize("reject", [None, "batch", "retry"])
def test_batch_and_retry_release_native_owners_before_next_parse(reject):
    import weakref

    parser = TreeSitterExtractor("cpp")
    native, previous = parser.parser, []

    class Node:
        def __init__(self, node, owner):
            self.node, self.owner = node, owner

        def __getattr__(self, name):
            value = getattr(self.node, name)
            if name in {"children", "named_children"}:
                return [Node(n, self.owner) for n in value]
            if name == "parent":
                return Node(value, self.owner) if value else None
            return value

        def child_by_field_name(self, name):
            value = self.node.child_by_field_name(name)
            return Node(value, self.owner) if value else None

    class Tree:
        def __init__(self, tree):
            self.tree = tree

        @property
        def root_node(self):
            return Node(self.tree.root_node, self)

    class MeasuredParser:
        def parse(self, data):
            if previous:
                assert previous[-1]() is None, "a prior native tree survived its stage"
            batch = b"__SemCloRePointerValidation" in data
            retry = b"new int [n]" in data and not batch
            if reject == "batch" and batch or reject == "retry" and retry:
                data = data.replace(b"p=p", b"p=q")
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = MeasuredParser()
    source = b"void f(int n){auto p=new int*[n];p=p;}"
    assert parser.parse(source).root_node.has_error == (reject is not None)
    assert len(previous) == (4 if reject == "retry" else 3)


def test_many_independent_splits_share_one_validation_batch():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    source = "".join(f"void f{i}(int n){{auto p=new int*[n];p=p;}}" for i in range(128))
    analysis = parser.analyze(source)
    assert not analysis.diagnostics and len(analysis.methods) == 128
    assert len(calls) == 3 and sum(b"__SemCloRePointerValidation" in c for c in calls) == 1
    assert len(calls[-1]) == len(source.encode())


@pytest.mark.parametrize("between", ["/* between */", "// between\n"])
def test_original_comments_between_statements_remain_opaque(between):
    source = f"void f(int n){{auto p=new int*[/*bound*/n];{between}p=p;}}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    comments = [source.encode()[s.start : s.end] for s in analysis.lexical if s.kind == "comment"]
    assert b"/*bound*/" in comments and between.rstrip().encode() in comments


def test_return_statement_split_keeps_the_original_following_assignment():
    source = "int** f(int n,int**p){return new int*[n];p=p;}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    assert [m.name for m in analysis.methods] == ["f"]


def test_complete_for_initializer_keeps_legacy_two_parse_path():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    source = b"void f(int n){for(auto p=new int*[n];p=p;){} }"
    assert not parser.parse(source).root_node.has_error
    assert len(calls) == 2 and not any(b"__SemCloRePointerValidation" in c for c in calls)
