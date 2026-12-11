"""Syntax rendering invariants independent of clone labels and fitted thresholds."""

from dataclasses import replace

import pytest

from semclore.extraction import LexicalSpan, TreeSitterExtractor
from semclore.models import ConfigError
from semclore.normalization import PROFILES, normalize
from semclore.rendering import filter_comparison_lines, render_syntax


@pytest.mark.parametrize("language", ["c", "cpp", "java"])
@pytest.mark.parametrize("profile", ["blind", "consistent"])
@pytest.mark.parametrize("policy", ["none", "capitalized", "all"])
def test_formatting_invariance_and_shared_normalization(language, profile, policy):
    """Whitespace/comment changes cannot alter canonical token or line decisions."""
    compact = "int f(int n){int x=12;for(int i=0;i<n;i++){CamelCall(x);lower(x);}return x;}"
    expanded = """int f ( int n ) {
      int x = 12 ; /* statement boundary must not depend on this comment */
      for ( int i = 0 ; i < n ; i ++ ) {
         CamelCall ( x ) ; lower ( x ) ;
      }
      return x ;
    }"""
    options = replace(PROFILES[profile], preserve_calls=policy, layout_literals="normalize")
    a, b = (render_syntax(text, language, options) for text in (compact, expanded))
    assert a == b
    # Independently compare the existing normalizer's entire token sequence.
    analysis = TreeSitterExtractor(language).analyze(compact)
    original = normalize(compact, language, options, lexical_spans=analysis.lexical)
    assert "".join(a.split()) == "".join(original.split())
    header = next(line for line in a.splitlines() if line.startswith("for"))
    assert header.count(";") == 2
    assert ("CamelCall" in a) == (policy != "none")
    assert ("lower" in a) == (policy == "all")


def test_unbraced_control_bodies_and_initializer_terminators():
    """Use syntax fields for bodies and avoid splitting ternary colons."""
    rendered = render_syntax(
        "int f(int x){int a[]={1,2};if(x) while(x) x--;else x=x?1:2;return x;}",
        "c",
        PROFILES["raw"],
    )
    assert "} ;" in rendered.splitlines()
    assert "if ( x )\nwhile ( x )\nx -- ;\nelse\nx = x ? 1 : 2 ;" in rendered
    assert filter_comparison_lines(rendered).count("} ;") == 1
    assert "}" not in filter_comparison_lines(rendered).splitlines()


def test_atomic_strings_comments_and_non_ascii_source():
    """Punctuation inside literal/comment atoms never becomes structure."""
    raw = 'int café(){/* if(x){; */ return puts("}; // 😀");}'
    result = render_syntax(raw, "c", PROFILES["raw"])
    assert '"}; // 😀"' in result
    assert "/* if(x){; */" in result
    assert len(result.splitlines()) == 4
    stripped = render_syntax(raw, "c", replace(PROFILES["comments"], layout_literals="normalize"))
    assert "/*" not in stripped and '"}; // 😀"' in stripped
    cpp = 'auto f(){return R"tag(a\nb;})tag";}'
    assert 'R"tag(a\\nb;})tag"' in render_syntax(cpp, "cpp", PROFILES["raw"])
    assert "STR" in render_syntax(cpp, "cpp", PROFILES["blind"])


def test_label_colons_and_nested_for_bodies():
    """Keep control-header separators intact while terminating inner statements."""
    rendered = render_syntax(
        "void f(){for(;;)for(;;)g();switch(x){case 1:g();break;default:break;}}",
        "c",
        PROFILES["raw"],
    )
    assert "for ( ; ; )\nfor ( ; ; )\ng ( ) ;" in rendered
    assert "case 1 :\ng ( ) ;" in rendered
    assert "default :\nbreak ;" in rendered


def test_explicit_coverage_failures_and_empty_source():
    """Unsupported languages and uncertain syntax are never repaired."""
    with pytest.raises(ConfigError, match="does not support"):
        render_syntax("pass", "python", PROFILES["raw"])
    with pytest.raises(ConfigError, match="languages differ"):
        render_syntax("int x;", "c", PROFILES["raw"], extractor=TreeSitterExtractor("java"))
    with pytest.raises(ValueError, match="error-free"):
        render_syntax("int f( {", "c", PROFILES["raw"])
    assert "#define X 1" in render_syntax("#define X 1\nint x;", "c", PROFILES["raw"])
    with pytest.raises(ConfigError, match="Brace style"):
        render_syntax("int x;", "c", PROFILES["raw"], brace_style="unknown")
    assert render_syntax("", "c", PROFILES["raw"]) == ""
    assert filter_comparison_lines("\n}\n{\n} ;\n") == "{\n} ;"


def test_unprojectable_edits_are_rejected():
    """A caller cannot supply partial token spans that silently erase edits."""
    with pytest.raises(ValueError, match="project all"):
        render_syntax(
            "int foo;", "c", PROFILES["blind"], lexical_spans=(LexicalSpan(4, 5, "identifier"),)
        )


@pytest.mark.parametrize("language", ["c", "cpp", "java"])
def test_control_braces_can_attach_without_attaching_method_braces(language):
    """Change comparison grouping only, independently of the lexical token sequence."""
    source = "int f(int n){if(n){while(n){n--;}}else{n++;}return n;}"
    separate = render_syntax(source, language, PROFILES["raw"])
    attached = render_syntax(source, language, PROFILES["raw"], brace_style="attached-control")
    assert "if ( n ) {" in attached.splitlines()
    assert "while ( n ) {" in attached.splitlines()
    assert "else {" in attached.splitlines()
    assert attached.startswith("int f ( int n )\n{\n")
    assert "".join(separate.split()) == "".join(attached.split())
    assert "if ( n )\n{" in separate


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("style", ["separate", "attached-control"])
def test_every_preprocessor_branch_and_directive_survives(language, style):
    """Never resolve platform conditions or discard an unselected branch."""
    source = """int f(int x) {
#if ENABLE_A
    return Alpha(x);
#elif ENABLE_B
    return Beta(x);
#else
    return Gamma(x);
#endif
}"""
    options = replace(PROFILES["blind"], preserve_calls="capitalized")
    result = render_syntax(source, language, options, brace_style=style)
    assert all(result.count(marker) == 1 for marker in ["#if ", "#elif ", "#else", "#endif"])
    assert all(f"{name} ( ID ) ;" in result for name in ["Alpha", "Beta", "Gamma"])
    assert result.index("#if") < result.index("Alpha") < result.index("#elif")
    assert result.index("Beta") < result.index("#else") < result.index("Gamma")
    assert result.index("Gamma") < result.index("#endif")


def test_macro_spelling_continuations_and_crlf_are_preserved():
    """Keep token pasting, stringification and functionlike-macro adjacency."""
    source = "#define F(x) #x \\\n ## x\n#define G (x)\nint f(){return 1;}"
    result = render_syntax(source, "c", PROFILES["raw"])
    assert "#define F(x) #x" in result and "## x" in result
    assert "#define G (x)" in result
    assert result == render_syntax(source.replace("\n", "\r\n"), "c", PROFILES["raw"])
    assert len([line for line in result.splitlines() if line.startswith("#define")]) == 2


def test_directive_like_text_in_comments_and_strings_remains_atomic():
    """Hashes inside comments and multiline raw strings are not preprocessing."""
    source = '/*\n#define BAD }\n*/\nauto f(){return R"tag(\n#if BAD\n})tag";}'
    result = render_syntax(
        source, "cpp", replace(PROFILES["comments"], layout_literals="normalize")
    )
    assert "#define BAD" not in result
    assert "#if BAD" in result
    assert len(result.splitlines()) == 4


@pytest.mark.parametrize("profile", ["raw", "comments", "blind", "consistent"])
@pytest.mark.parametrize("supplied_spans", [False, True])
@pytest.mark.parametrize(
    "source",
    [
        '@Deprecated public <T> Café(T n) { super(); if(n != null) Call("😀"); }',
        'public Café { /* café */ if(n < 0) throw new IllegalArgumentException("😀"); }',
    ],
)
def test_java_constructor_context_preserves_lexical_edits(source, profile, supplied_spans):
    """Normal and compact constructors render only their original UTF-8 tokens."""
    extractor = TreeSitterExtractor("java")
    prefix = "record Café(int n) {\n"
    full = prefix + source + "\n}"
    analysis = extractor.analyze(full)
    assert not analysis.diagnostics
    offset = len(prefix.encode())
    spans = tuple(
        LexicalSpan(span.start - offset, span.end - offset, span.kind)
        for span in analysis.lexical
        if offset <= span.start and span.end <= offset + len(source.encode())
    )
    options = replace(PROFILES[profile], layout_literals="normalize")
    rendered = render_syntax(
        source,
        "java",
        options,
        extractor=extractor,
        lexical_spans=spans if supplied_spans else None,
    )
    expected = normalize(source, "java", options, lexical_spans=spans)
    assert "".join(rendered.split()) == "".join(expected.split())
    assert "__SemCloReContext__" not in rendered and "record" not in rendered
    assert rendered.count("{") == 1 and rendered.count("}") == 1
    assert render_syntax(source, "java", options) == rendered


def test_java_constructor_comments_and_control_braces():
    """Context removal must preserve surrounding comments and control-body ancestry."""
    source = "/* before */ Counter(int n) { if(n > 0) { n--; } } // after"
    result = render_syntax(source, "java", PROFILES["raw"], brace_style="attached-control")
    assert result.startswith("/* before */ Counter ( int n )\n{")
    assert "if ( n > 0 ) {" in result
    assert result.endswith("// after")
    assert "before" not in render_syntax(
        source, "java", replace(PROFILES["comments"], layout_literals="normalize")
    )


@pytest.mark.parametrize(
    "source",
    [
        "Counter(int n) { this.n = ; }",
        "Counter { if(n > 0) }",
        "Counter() {} void another() {}",
        "class Broken { Broken( }",
    ],
)
def test_constructor_context_does_not_repair_invalid_or_unrelated_input(source):
    """Only a single valid constructor may use the contextual fallback."""
    with pytest.raises(ValueError, match="error-free"):
        render_syntax(source, "java", replace(PROFILES["comments"], layout_literals="normalize"))
