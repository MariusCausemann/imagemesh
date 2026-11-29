"""Tests for imagemesh.handles (handle removal)."""

import cc3d
import nbmorph
import numpy as np
from scipy import ndimage as ndi

from imagemesh.handles import (
    _cross_section,
    components_per_label,
    fill_handles,
    handle_counts,
    skeleton_loops,
    tighten_loop,
)


def ring(shape=(40, 40, 12)):
    """A square ring of label 1 (one handle) around a 12 x 12 hole along z."""
    img = np.zeros(shape, dtype=np.uint16)
    img[8:32, 8:32, 3:9] = 1
    img[14:26, 14:26, 3:9] = 0
    return img


def test_fill_handles_fills_the_hole():
    img = ring()
    assert handle_counts(img, 1)[1] == 1
    out = fill_handles(img)
    assert handle_counts(out, 1)[1] == 0
    assert np.all(out[img == 1] == 1)  # only background was filled
    assert (out == 1).sum() > (img == 1).sum()


def test_fill_handles_keeps_long_loops():
    img = ring()
    out = fill_handles(img, max_loop_length=40)
    np.testing.assert_array_equal(out, img)


def test_fill_handles_min_loop_nodes():
    """A one-voxel tunnel through a 4 x 4 x 3 block: its skeleton loop has fewer than
    8 nodes, so only min_loop_nodes=4 fills it."""
    img = np.zeros((8, 8, 7), dtype=np.uint16)
    img[2:6, 2:6, 2:5] = 1
    img[4, 4, :] = 0
    assert handle_counts(img, 1)[1] == 1
    assert handle_counts(fill_handles(img), 1)[1] == 1
    out = fill_handles(img, min_loop_nodes=4)
    assert handle_counts(out, 1)[1] == 0
    assert np.all(out[img == 1] == 1)


def test_fill_handles_keeps_other_cells_whole():
    """A rod (label 2) across the hole, in its middle plane: a membrane would take it,
    so the ring is cut instead and the rod stays whole."""
    img = ring()
    img[15:25, 20, 6] = 2
    out = fill_handles(img)
    assert handle_counts(out, 2)[1] == 0
    assert np.all(out[img == 2] == 2)
    assert components_per_label(out, 2)[2] == 1


def test_fill_handles_cuts_threaded_cell():
    """A rod (label 2) through the ring: a membrane would cut the rod, so the ring is
    cut instead; both cells stay whole and separated."""
    img = ring((40, 40, 24))
    img[8:32, 8:32, 3:9] = 0
    img[8:32, 8:32, 9:15] = 1
    img[14:26, 14:26, 9:15] = 0
    img[18:22, 18:22, 2:22] = 2
    out = fill_handles(img)
    assert handle_counts(out, 2)[1] == 0
    np.testing.assert_array_equal(nbmorph.separate_labels_box(out), out)
    assert components_per_label(out, 2)[1:].tolist() == [1, 1]


def test_tighten_loop_hugs_the_hole():
    """In a sheet with a small hole, the skeleton loop lies far from the hole; the
    tightened loop runs around it, inside the sheet."""
    m = np.zeros((20, 90, 90), bool)
    m[8:13, 5:85, 5:85] = True
    y, x = np.mgrid[:90, :90]
    m[8:13][:, (y - 40) ** 2 + (x - 50) ** 2 <= 16] = False
    (loop,) = skeleton_loops(m)
    tight = tighten_loop(m, loop)
    assert m[tuple(tight.T)].all()
    assert np.all(np.max(np.abs(np.diff(np.vstack([tight, tight[:1]]), axis=0)), axis=1) == 1)
    d = np.hypot(tight[:, 1] - 40, tight[:, 2] - 50)
    assert d.max() < 7 < np.hypot(loop[:, 1] - 40, loop[:, 2] - 50).min()


def test_fill_handles_curved_sheet():
    """A small hole in a curved sheet is closed by a small membrane, not by a wall
    across the curvature of the sheet."""
    z, y, x = np.mgrid[:100, :100, :100]
    r = np.hypot(y - 70, x - 50)
    ang = np.degrees(np.arctan2(y - 70, x - 50))
    shell = (np.abs(r - 30) <= 2) & (ang < -10) & (ang > -170) & (z > 10) & (z < 90)
    hole = (z - 50) ** 2 + (x - 50) ** 2 <= 16
    img = (shell & ~(hole & (y < 70))).astype(np.uint16)
    out = fill_handles(img, fillet_radius=0)
    assert handle_counts(out, 1)[1] == 0
    added = (out == 1) & (img == 0)
    assert added.sum() < 2 * (hole & shell).sum()
    assert (added & ((z - 50) ** 2 + (x - 50) ** 2 > 36)).sum() < 0.1 * added.sum()


def test_fill_local_cavities_keeps_enclosed_cells():
    """An enclosed ECS pocket is filled; a pocket that holds another cell is kept."""
    from imagemesh.handles import _fill_local_cavities

    img = np.zeros((12, 12, 24), np.int32)
    img[1:11, 1:11, 1:11] = 1
    img[3:8, 3:8, 3:8] = 0  # ECS pocket: filled
    img[1:11, 1:11, 13:23] = 1
    img[3:8, 3:8, 15:20] = 0  # pocket with cell 2 inside: kept
    img[5, 5, 17] = 2
    out = img.copy()
    n = _fill_local_cavities(out, 1, (slice(None),) * 3)
    assert n == 125
    assert (out[3:8, 3:8, 3:8] == 1).all()
    assert (out[:, :, 12:] == img[:, :, 12:]).all()


def test_cross_section_is_the_slab_component():
    """The flood around a loop point finds the part of the slab that the connected
    components of the whole slab give, and stops at a side of the mask and at the
    size limit."""
    rng = np.random.default_rng(0)
    grid = np.moveaxis(np.indices((24, 24, 24)), 0, -1)
    c = np.array([12, 12, 12])
    inner = 0
    for trial in range(60):
        m = ndi.gaussian_filter(rng.standard_normal((24, 24, 24)), 2) > 0
        if trial % 2:  # nothing at the sides: the part lies inside
            m[:3] = m[-3:] = m[:, :3] = m[:, -3:] = m[:, :, :3] = m[:, :, -3:] = False
        t = rng.integers(-4, 5, 3)  # also (1, 2, 2): voxels exactly at distance 1
        if not m[tuple(c)] or not t.any():
            continue
        slab = m & (((grid - c) @ t) ** 2 <= t @ t)
        comp = cc3d.connected_components(slab.view(np.uint8), connectivity=26)
        want = comp == comp[tuple(c)]
        at_side = any(want.take(i, axis=a).any() for a in range(3) for i in (0, -1))
        got, lo, hi, size = _cross_section(m, c, t, 1.0, m.size + 1)
        if at_side:
            assert size == -1
            continue
        inner += 1
        assert size == want.sum() and (got == want).all()
        w = np.argwhere(want)
        assert (lo == w.min(0)).all() and (hi == w.max(0)).all()
        assert _cross_section(m, c, t, 1.0, size)[3] == -2
        assert _cross_section(m, c, t, 1.0, size + 1)[3] == size
    assert inner > 10


def test_fill_handles_cuts_when_membrane_closes_nothing(monkeypatch):
    """A membrane that leaves the Euler characteristic unchanged (it closes one
    handle and opens another) is not applied; the handle is then cut, as when the
    membrane would lower it."""
    import imagemesh.handles as handles

    monkeypatch.setattr(handles, "_apply_membrane", lambda *a: 0)
    img = ring()
    out = fill_handles(img)
    assert handle_counts(out, 1)[1] == 0
    assert components_per_label(out, 1)[1] == 1
    assert (out == 1).sum() < (img == 1).sum()  # cut, not filled


def test_cut_handle_looks_at_every_loop_point():
    """A thick ring with a neck one voxel wide and three voxels long: only the slab
    around the middle of the neck holds the neck alone, so that is the cut."""
    from imagemesh.handles import _cut_handle

    img = np.zeros((40, 40, 11), dtype=np.uint16)
    img[6:34, 6:34, 3:8] = 1
    img[11:29, 11:29, 3:8] = 0  # ring with a 5 x 5 cross-section, centre line at 8 and 31
    img[19:22, 6:11, 3:8] = 0
    img[19:22, 8, 5] = 1  # the neck, around (20, 8, 5)
    sq = [(x, 8) for x in range(19, 32)] + [(31, y) for y in range(9, 32)]
    sq += [(x, 31) for x in range(30, 7, -1)] + [(8, y) for y in range(30, 7, -1)]
    sq += [(x, 8) for x in range(9, 19)]
    loop = np.array([(x, y, 5) for x, y in sq])  # loop[1] is the middle of the neck
    assert tuple(loop[1]) == (20, 8, 5) and np.all(img[tuple(loop.T)] == 1)
    out = img.copy()
    assert _cut_handle(out, 1, loop) is not None
    assert np.argwhere(out != img).tolist() == [[19, 8, 5], [20, 8, 5], [21, 8, 5]]
    assert handle_counts(out, 1)[1] == 0 and components_per_label(out, 1)[1] == 1
