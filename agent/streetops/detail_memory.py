"""Reuse only native pixels present in this sheet's earlier detail turns."""

from .contracts import prior_detail


def area(box):
    a, b, c, d = box
    return (c - a) * (d - b)


def fresh_strip(box, sent):
    """Return one remaining rectangle with a 128 px overlap for visual registration.

    Keep complete views at corners, in narrow slivers and for small savings.
    The omitted region must be covered by a single actual earlier crop.
    """
    if prior_detail(box, sent) is not None:
        return None
    choices = []
    for prior in sent:
        for axis in (0, 1):
            cross = 1 - axis
            if prior[cross] > box[cross] or prior[cross + 2] < box[cross + 2]:
                continue
            sub = list(box)
            if prior[axis] <= box[axis]:
                sub[axis] = prior[axis + 2] - 128
            elif prior[axis + 2] >= box[axis + 2]:
                sub[axis + 2] = prior[axis] + 128
            else:
                continue
            if sub[axis + 2] - sub[axis] < 256 or 5 * area(sub) > 4 * area(box):
                continue
            choices.append((area(sub), sub, list(prior)))
    if choices:
        _, sub, prior = min(choices)
        return sub, prior
    return None
