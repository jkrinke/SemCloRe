"""Optional structural annotations of accepted pairs, independent of detection.

Token sequences come from the original full method/file, never from a possibly
lossy primary representation. Language adapters protect comments and complete
literals. Exact token LCS determines the remaining Type-3 strength bands; labels
are operational syntax categories, not evidence of semantic equivalence.
"""

from bisect import bisect_left, bisect_right
from collections import Counter

from semclore.cpp_friend import sized_friend_keyword

VERSION = 1
LABELS = ("T1", "T2", "T3S", "T3M", "T3W")


def lcs_similarity(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    """Return exact token LCS / maximum length, with two empty streams equal.

    The bit-parallel recurrence stores the LCS row's increments in a Python
    integer. Masks retain token identity, order and multiplicity; this is not a
    set-overlap approximation. Working storage scales with the shorter sequence
    and its distinct-token masks, avoiding a quadratic Python cell matrix.
    """
    if len(left) < len(right):
        left, right = right, left
    if not left:
        return 1.0
    masks: dict[str, int] = {}
    for position, token in enumerate(right):
        masks[token] = masks.get(token, 0) | (1 << position)
    row = 0
    for token in left:
        matches = masks.get(token, 0) | row
        row = matches & ~(matches - ((row << 1) | 1))
    return row.bit_count() / len(left)


def type3_label(similarity: float) -> str:
    """Use inclusive 70% and 50% boundaries, combining strong and very strong."""
    return "T3S" if similarity >= 0.7 else "T3M" if similarity >= 0.5 else "T3W"


class CloneClassifier:
    """Prepare lexical snapshots once, then annotate only accepted pair records."""

    def __init__(self):
        """Own detached token streams and label counts for one detection run."""
        self.sequences: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {}
        self.counts: Counter[str] = Counter()

    @staticmethod
    def metadata():
        """Describe the exact classification policy for report consumers."""
        return {
            "version": VERSION,
            "basis": "original full method/file",
            "similarity": "LCS(blind normalized tokens) / max(token counts)",
            "type2": "blind identifiers and typed literals; no call preservation",
            "strong_minimum": 0.7,
            "medium_minimum": 0.5,
            "labels": list(LABELS),
        }

    def prepare_file(self, source, language, extractor, analysis, units):
        """Detach original tokens using the full-file grammar and lexical roles.

        Traversing full-file syntax preserves enclosing-language context. Opaque
        spans prevent comment-looking text inside strings from disappearing and
        retain literal interiors for T1. Python block markers retain indentation
        structure while allowing indentation-width changes. Range slicing avoids
        reparsing every extracted method, including nested ones.
        """
        if not units:
            return
        data = source.encode("utf-8")
        roles = {(s.start, s.end): s.kind for s in analysis.lexical}
        exec_ends = {s.start: s.end for s in analysis.lexical if s.kind == "exec_keyword"}
        root = (
            extractor.parse(data, lexical_spans=analysis.lexical).root_node
            if getattr(extractor, "python_dialect", None) == "python2"
            else extractor.parse(data).root_node
        )
        # Records contain token range, raw/abstract forms and owner range.
        # Block markers belong to their parent construct, so a surrounding class
        # is excluded even when its closing position equals the last method end.
        tokens = []
        pending = [(root, False)]
        while pending:
            node, closing = pending.pop()
            if closing:
                tokens.append(
                    (
                        node.end_byte,
                        node.end_byte,
                        "BLOCK_END",
                        "BLOCK_END",
                        node.parent.start_byte,
                        node.parent.end_byte,
                    )
                )
                continue
            kind = roles.get((node.start_byte, node.end_byte))
            if kind == "exec_keyword":
                kind = None
            # Some grammars use additional leaf roles (e.g. Go package names).
            # Never collapse a composite scoped identifier and its punctuation.
            # A corrected C++ friend keyword deliberately has no lexical span;
            # do not recreate its erroneous identifier role from the native leaf.
            if (
                kind is None
                and not node.children
                and "identifier" in node.type
                and not (language == "cpp" and sized_friend_keyword(node, data=data))
            ):
                kind = "identifier"
            if kind == "comment":
                continue
            # The syntax-view unary token is shorter than the original exec
            # keyword. Retain that complete keyword as one unchanged raw token.
            end_byte = (
                node.end_byte if node.children else exec_ends.get(node.start_byte, node.end_byte)
            )
            text = (
                data[node.start_byte : end_byte].decode("utf-8")
                if kind is not None or not node.children
                else ""
            )
            if kind is not None:
                raw = "TOKEN:" + text
                normalized = (
                    "IDENTIFIER" if kind in {"identifier", "call_identifier"} else "LITERAL:" + kind
                )
                tokens.append(
                    (
                        node.start_byte,
                        node.end_byte,
                        raw,
                        normalized,
                        node.start_byte,
                        node.end_byte,
                    )
                )
            elif node.children:
                if language == "python" and node.type == "block":
                    tokens.append(
                        (
                            node.start_byte,
                            node.start_byte,
                            "BLOCK_START",
                            "BLOCK_START",
                            node.parent.start_byte,
                            node.parent.end_byte,
                        )
                    )
                    pending.append((node, True))
                pending.extend((child, False) for child in reversed(node.children))
            elif text.strip():
                raw = "TOKEN:" + text
                tokens.append((node.start_byte, end_byte, raw, raw, node.start_byte, end_byte))
        starts = [token[0] for token in tokens]
        for unit in units:
            selected = []
            # Slice only this range, not the entire remaining file for every method.
            for token in tokens[
                bisect_left(starts, unit.start_byte) : bisect_right(starts, unit.end_byte)
            ]:
                if (
                    token[1] <= unit.end_byte
                    and token[4] >= unit.start_byte
                    and token[5] <= unit.end_byte
                ):
                    selected.append(token)
            self.sequences[unit.id] = (
                language,
                tuple(token[2] for token in selected),
                tuple(token[3] for token in selected),
            )

    def classify(self, left, right):
        """Return a label and supporting similarity, without changing acceptance."""
        language_a, raw_a, normalized_a = self.sequences[left]
        language_b, raw_b, normalized_b = self.sequences[right]
        same_language = language_a == language_b
        if same_language and raw_a == raw_b:
            label, similarity = "T1", 1.0
        elif same_language and normalized_a == normalized_b:
            label, similarity = "T2", 1.0
        else:
            similarity = lcs_similarity(normalized_a, normalized_b)
            label = type3_label(similarity)
        self.counts[label] += 1
        return {"clone_type": label, "classification_similarity": similarity}
