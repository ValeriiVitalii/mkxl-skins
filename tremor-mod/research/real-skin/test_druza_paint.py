import os

import numpy as np
import pytest
from PIL import Image

from donor import ROOT
from druza_mesh import apply, dilate
from druza_paint import allowed_mask, paint
from druza_testlib import crop, load_original, raster, raster_foreign
from slots import MeshEdit

SRC = [os.path.join(ROOT, 'out', f'Tremor_A1_{n}.png') for n in ('Diff', 'Norm', 'Pmsk')]


@pytest.fixture(scope='module')
def edit0():
    return MeshEdit.load(load_original())


@pytest.fixture(scope='module')
def built():
    edit = MeshEdit.load(load_original())
    return edit, apply(edit)


@pytest.fixture(scope='module')
def edit(built):
    return built[0]


@pytest.fixture(scope='module')
def layout(built):
    return built[1]


@pytest.fixture(scope='module')
def src():
    return [Image.open(p) for p in SRC]


@pytest.fixture(scope='module')
def out(edit, layout, src):
    return paint(edit, layout, *src)


def test_sizes_and_modes(out, src):
    for a, b in zip(out, src):
        assert a.size == b.size and a.mode == b.mode       # Diff 2048, Norm 4096, Pmsk 2048


def test_something_is_painted(out, src):
    for a, b in zip(out, src):
        assert (np.asarray(a) != np.asarray(b)).any(-1).sum() > 10000


def test_only_allowed_pixels_change(out, src, edit0, layout):
    for a, b in zip(out, src):
        changed = (np.asarray(a) != np.asarray(b)).any(-1)
        assert not (changed & ~allowed_mask(edit0, layout, a.size[0])).any()


def test_foreign_untouched_on_small_mips(out, src, edit0, layout):     # «на что смотреть» №1
    # чешуя — это кожа самой руки, её соседи в атласе — та же рука; «чужие» здесь — остальные детали
    relief = dilate(raster(edit0.UV[layout.relief_tris][..., :2] % 1, 256), 2)
    foreign = raster_foreign(edit0, 256, shrink=1) & ~relief
    for a, b in zip(out, src):
        d = np.abs(np.asarray(a.resize((256, 256), Image.LANCZOS), int) - np.asarray(b.resize((256, 256), Image.LANCZOS), int))
        assert d[foreign].max() <= 6


def test_relief_is_sleeve_layer(out, layout, edit):
    a = np.asarray(out[2])[..., 3]
    core = raster(edit.UV[layout.relief_tris][..., :2] % 1, 2048, where=(layout.height[layout.relief_tris] > 1.0).all(1))
    assert core.sum() > 1000
    assert (a[core] == 255).mean() > 0.98


def test_crystals_are_blue(out, layout):
    r, g, b = crop(np.asarray(out[0]), layout.crystal_rect, 2048)[..., :3].reshape(-1, 3).mean(0)
    assert b > r + 40 and g > r


def test_slab_is_matte_crystals_glossy(out, layout):
    # R маски: у родных пластин 0, у маски и пряжек 127–128 (проверено по оригиналу)
    pm = np.asarray(out[2])
    assert (crop(pm, layout.slab_rect, 2048)[..., 0] == 0).all()
    assert (crop(pm, layout.crystal_rect, 2048)[..., 0] == 128).all()


def test_crystal_color_is_a_parameter(edit, layout, src, out):
    # «Друза» поверх скина красит кристаллы в его цвет; остальная покраска от цвета кристаллов не зависит
    red = paint(edit, layout, *src, crystal_rgb=(230, 40, 30))
    r, g, b = crop(np.asarray(red[0]), layout.crystal_rect, 2048)[..., :3].reshape(-1, 3).mean(0)
    assert r > g + 60 and r > b + 60
    outside = np.ones((2048, 2048), bool)
    x0, y0, x1, y1 = [int(round(c * 2048)) for c in layout.crystal_rect]
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(np.asarray(red[0])[outside], np.asarray(out[0])[outside])
    for a, c in zip(red[1:], out[1:]):
        assert np.array_equal(np.asarray(a), np.asarray(c))


def test_crystals_have_green_inclusions(out, layout):
    # зелёные пятна занимают заметную, но не большую часть кристалла и лежат не одной полосой
    px = crop(np.asarray(out[0]), layout.crystal_rect, 2048)[..., :3].astype(int)
    green = (px[..., 1] > px[..., 0] + 60) & (px[..., 1] > px[..., 2] + 60)
    assert 0.08 < green.mean() < 0.40
    long_axis = 1 if px.shape[1] >= px.shape[0] else 0
    across = green.mean(axis=1 - long_axis)
    assert (across > 0).mean() > 0.5
