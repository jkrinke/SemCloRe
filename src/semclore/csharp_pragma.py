"""Handle a missing end-of-directive newline in the pinned C# grammar."""

from codecs import BOM_UTF8
from dataclasses import dataclass

from semclore.source_coordinates import ProjectedTree


@dataclass(frozen=True)
class _OriginalBounds:
    size: int

    def start(self, offset):
        return min(offset, self.size)

    end = start


def needs_pragma_newline(root, data):
    """Recognise hidden recovery on a final warning directive with clean tokens."""
    if not root.has_error or data.endswith(b"\n") or not root.child_count:
        return False
    directive = root.child(root.child_count - 1)
    if directive.type != "preproc_pragma" or not directive.has_error:
        return False
    # The grammar accepts a mid-line directive after appending LF, but C#
    # permits only whitespace before the directive on its physical line.
    start = data.rfind(b"\n", 0, directive.start_byte) + 1
    start = max(start, data.rfind(b"\r", start, directive.start_byte) + 1)
    if start == 0 and data.startswith(BOM_UTF8):
        start = len(BOM_UTF8)
    if data[start : directive.start_byte].strip(b" \t"):
        return False
    children = directive.children
    return (
        not data[directive.end_byte :].strip(b" \t")
        and len(children) >= 3
        and [child.type for child in children[:2]] == ["#pragma", "warning"]
        and children[2].type in {"disable", "restore"}
        and not any(child.has_error for child in children)
    )


def parse_final_pragma(parser, data):
    """Only accept a clean retry. All public endpoints stop at original EOF."""
    tree = parser.parse(data + b"\n")
    if tree.root_node.has_error:
        del tree
        return parser.parse(data)
    return ProjectedTree(tree, _OriginalBounds(len(data)))
