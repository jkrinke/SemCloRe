"""Impossible empty-macro candidates must not walk a native syntax tree.

Syntax rendering reparses individual methods. Most contain no define directive
or no empty function-macro tail, so scanning their complete trees again adds
work to every extracted method without changing the result.
"""

import pytest

from semclore.empty_macro import prepare_empty_macros


@pytest.mark.parametrize(
    "source",
    [
        b"int f(void){return 1;}\n",
        b"#define VALUE 1\nint f(void){return VALUE;}\n",
        b"#define ADD(x) ((x)+1)\nint f(void){return ADD(1);}\n",
        b"#define EMPTY(x) \\\nreplacement\nint f(void){return 1;}\n",
    ],
)
def test_absent_physical_empty_tail_needs_no_native_traversal(source):
    class UnvisitedRoot:
        @property
        def type(self):
            pytest.fail("empty-macro discovery walked an impossible candidate")

    assert prepare_empty_macros(source, UnvisitedRoot()) is None
