import os

import numpy as np
import pytest
from PIL import Image

import build_druza
import mkx_texture
from druza_testlib import BACKUP, load_original
from mkx_package import Package
from mkx_skelmesh import read_mesh, read_streams
from slots import MeshEdit, find_slot

ALLOWED = {('Tremor_A', 'SkeletalMesh'), ('Tremor_A1_Diff', 'Texture2D'),
           ('Tremor_A1_Norm', 'Texture2D'), ('Tremor_A1_Pmsk', 'Texture2D')}


@pytest.fixture(scope='module')
def built_path():
    return build_druza.main()


@pytest.fixture(scope='module')
def orig():
    return load_original()


@pytest.fixture(scope='module')
def built(built_path):
    return Package.load(built_path)


def test_file_size(built_path):
    assert os.path.getsize(built_path) == os.path.getsize(BACKUP) == 57606144


def test_only_allowed_exports_change(orig, built):
    assert len(orig.data) == len(built.data)
    assert [(e.name, e.offset, e.size) for e in orig.exports] == [(e.name, e.offset, e.size) for e in built.exports]
    keep = np.ones(len(orig.data), bool)
    for e in orig.exports:
        if (e.name, e.class_name) in ALLOWED:
            keep[e.offset:e.offset + e.size] = False
    a, b = np.frombuffer(orig.data, 'u1'), np.frombuffer(built.data, 'u1')
    assert np.array_equal(a[keep], b[keep])


def test_mesh_counts_unchanged(orig, built):
    m0, m1 = read_mesh(orig, 'Tremor_A'), read_mesh(built, 'Tremor_A')
    assert [(s.material, s.chunk, s.base_index, s.triangles) for s in m0.sections] == \
           [(s.material, s.chunk, s.base_index, s.triangles) for s in m1.sections]
    s0, s1 = read_streams(orig, m0), read_streams(built, m1)
    assert s0['count'] == s1['count'] == 23362
    assert np.array_equal(np.asarray(s0['tail']), np.asarray(s1['tail']))


def test_mesh_has_druza(orig, built):
    e0, e1 = MeshEdit.load(orig), MeshEdit.load(built)
    for side in (-1, 1):
        v = find_slot(e0, side).verts[:544]
        assert np.linalg.norm(e1.P[v] - e0.P[v], axis=1).max() > 5


def test_textures_decode(built):
    for name in ('Tremor_A1_Diff', 'Tremor_A1_Pmsk', 'Tremor_A1_Norm'):
        t = mkx_texture.read_texture(built, name)
        assert mkx_texture.decode_mip(built, t.mips[0]).size == (t.mips[0].width, t.mips[0].height)


def test_built_diff_has_crystals(orig, built):
    layout = __import__('druza_mesh').apply(MeshEdit.load(load_original()))
    t = mkx_texture.read_texture(built, 'Tremor_A1_Diff')
    img = np.asarray(mkx_texture.decode_mip(built, t.mips[0]).convert('RGB'), int)
    S = img.shape[0]
    u0, v0, u1, v1 = [int(round(c * S)) for c in layout.crystal_rect]
    r, g, b = img[v0:v1, u0:u1].reshape(-1, 3).mean(0)
    assert b > r + 40 and g > r


def test_box_mips_ignore_alpha():
    # альфа в этих текстурах — слой материала, а не прозрачность: цвет уровней от неё не зависит
    a = np.zeros((16, 16, 4), 'u1'); a[..., 0] = 200; a[..., 2] = 90; a[:8, :8, 3] = 255
    for level in build_druza.box_mips(Image.fromarray(a, 'RGBA'), [(8, 8), (4, 4)]):
        px = np.asarray(level)
        assert (px[..., 0] == 200).all() and (px[..., 2] == 90).all()


def _levels(pkg, name):
    t = mkx_texture.read_texture(pkg, name)
    return t, [np.asarray(mkx_texture.decode_mip(pkg, m).convert('RGBA'), int) for m in t.mips[:6]]


@pytest.fixture(scope='module')
def paint_mask():
    from druza_mesh import apply, dilate
    from druza_paint import allowed_mask
    e0, layout = MeshEdit.load(load_original()), apply(MeshEdit.load(load_original()))
    return lambda size, r: dilate(allowed_mask(e0, layout, size), r)


def test_mips_untouched_outside_paint(orig, built, paint_mask):
    # вне перекрашенного места (с запасом на блок BC7 4×4) уровни — это чистая пересборка оригинала тем же способом
    for name in ('Tremor_A1_Diff', 'Tremor_A1_Pmsk', 'Tremor_A1_Norm'):
        t, lo = _levels(orig, name)
        _, lb = _levels(built, name)
        clean = build_druza.box_mips(Image.fromarray(lo[0].astype('u1'), 'RGBA'), [(m.width, m.height) for m in t.mips[:6]])
        for lvl in range(1, 6):
            ref = np.asarray(mkx_texture.decode_bc7(mkx_texture.encode_bc7(clean[lvl]), *clean[lvl].size).convert('RGBA'), int)
            keep = ~paint_mask(ref.shape[0], 4)
            assert np.abs(lb[lvl] - ref)[keep].mean(0).max() <= 0.5, (name, lvl)


def test_pmsk_mips_match_original(orig, built, paint_mask):
    # дефект с альфой давал на уровне 1 расхождение 50 и больше; предел самого способа там 0.8. Глубже
    # оригинал построен чуть другим фильтром (даже один шаг 2×2 от его же уровня расходится на 0.4–4 к уровню 6),
    # поэтому глубокие уровни сверяются с чистой пересборкой оригинала (тест выше), а не с ним самим
    _, lo = _levels(orig, 'Tremor_A1_Pmsk')
    _, lb = _levels(built, 'Tremor_A1_Pmsk')
    keep = ~paint_mask(lo[1].shape[0], 2)
    assert np.abs(lo[1] - lb[1])[keep].mean(0).max() <= 2


@pytest.fixture(scope='module')
def skin_base(tmp_path_factory):
    import druza_skins
    meta = next(m for m in druza_skins.finished_skins() if m['id'] == 'tremor-blood-crystal')
    path = tmp_path_factory.mktemp('base') / 'CHAR_Tremor_A.xxx'
    path.write_bytes(druza_skins.skin_file(druza_skins.DIST, meta, 'CHAR_Tremor_A.xxx'))
    return Package.load(str(path)), str(path)


@pytest.fixture(scope='module')
def on_skin(skin_base, tmp_path_factory):
    out = tmp_path_factory.mktemp('druza') / 'CHAR_Tremor_A.xxx'
    return Package.load(build_druza.main(str(out), base=skin_base[1], crystal_rgb=(230, 40, 30)))


def test_on_skin_keeps_skin_materials(skin_base, on_skin):
    import mkx_material
    for mic in ('Tremor_CrystalMimic_MIC', 'TR_A1_Skin_T1_Crystal_MIC', 'TR_A1_Metal_AP_MIC'):
        assert mkx_material.vector_params(on_skin, mic) == mkx_material.vector_params(skin_base[0], mic)


def test_on_skin_keeps_skin_textures(skin_base, on_skin, paint_mask):
    # вне перекрашенного места верхний уровень — текстура скина, а не оригинала (разница — только повторное сжатие BC7)
    for name in ('Tremor_A1_Diff', 'Tremor_A1_Pmsk', 'Tremor_A1_Norm'):
        _, lo = _levels(skin_base[0], name)
        _, lb = _levels(on_skin, name)
        keep = ~paint_mask(lo[0].shape[0], 4)
        assert np.abs(lo[0] - lb[0])[keep].mean(0).max() <= 1, name


def test_on_skin_crystals_take_given_color(on_skin):
    layout = __import__('druza_mesh').apply(MeshEdit.load(load_original()))
    _, lb = _levels(on_skin, 'Tremor_A1_Diff')
    S = lb[0].shape[0]
    u0, v0, u1, v1 = [int(round(c * S)) for c in layout.crystal_rect]
    r, g, b = lb[0][v0:v1, u0:u1, :3].reshape(-1, 3).mean(0)
    assert r > g + 60 and r > b + 60


def test_on_skin_same_geometry_as_plain(built, on_skin):
    e0, e1 = MeshEdit.load(built), MeshEdit.load(on_skin)
    assert np.array_equal(e0.P, e1.P) and np.array_equal(e0.tris, e1.tris) and np.array_equal(e0.adj, e1.adj)
