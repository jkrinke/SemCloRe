"""Original byte coordinates for parser views that delete known source ranges."""

from bisect import bisect_left, bisect_right


class DeletedCoordinates:
    """Index deleted parser bytes; endpoints on either side have different owners."""

    def __init__(self, data, edits):
        self.data = data
        self.cuts, self.deleted = [], [0]
        removed = 0
        for edit in edits:
            self.cuts.append(edit.start - removed)
            removed += edit.end - edit.start
            self.deleted.append(removed)

    def start(self, offset):
        # A token starting at a cut belongs AFTER its removed bytes.
        return offset + self.deleted[bisect_right(self.cuts, offset)]

    def end(self, offset):
        # A token ending there belongs BEFORE it; never absorb following removed bytes.
        return offset + self.deleted[bisect_left(self.cuts, offset)]


class ProjectedNode:
    """Expose only the node operations used by extraction/classification.

    Each wrapper owns its native node/tree and coordinate index. Do not forward
    arbitrary native APIs: that could leak parser-view offsets into new callers.
    No wrapper or tree survives the detached Analysis/MethodRegion boundary.
    """

    def __init__(self, node, owner):
        self._node, self._owner = node, owner

    @property
    def start_byte(self):
        return self._owner.coordinates.start(self._node.start_byte)

    @property
    def end_byte(self):
        return self._owner.coordinates.end(self._node.end_byte)

    @property
    def children(self):
        return [self._owner.wrap(n) for n in self._node.children]

    @property
    def named_children(self):
        return [self._owner.wrap(n) for n in self._node.named_children]

    @property
    def parent(self):
        return self._owner.wrap(self._node.parent)

    @property
    def prev_named_sibling(self):
        return self._owner.wrap(self._node.prev_named_sibling)

    def child_by_field_name(self, name):
        return self._owner.wrap(self._node.child_by_field_name(name))

    def __getattr__(self, name):
        if name in {"type", "has_error", "is_error", "is_missing"}:
            return getattr(self._node, name)
        raise AttributeError(name)


class ProjectedTree:
    def __init__(self, tree, coordinates):
        self._tree, self.coordinates = tree, coordinates

    def wrap(self, node):
        return ProjectedNode(node, self) if node is not None else None

    @property
    def root_node(self):
        return self.wrap(self._tree.root_node)
