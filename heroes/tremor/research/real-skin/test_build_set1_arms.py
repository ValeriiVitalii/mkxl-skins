import os
import warnings

import numpy as np
import pytest
from PIL import Image

import build_set1_arms as bb
import mkx_texture
import set1_arms as sa
from mkx_package import Package
from mkx_skelmesh import read_mesh, read_streams
from slots import MeshEdit

warnings.filterwarnings('ignore', category=RuntimeWarning)    # ложные предупреждения matmul у numpy на Accelerate

TEXTURES = ('Tremor_A1_Diff', 'Tremor_A1_Norm', 'Tremor_A1_Pmsk')
ALLOWED = {('Tremor_A', 'SkeletalMesh')} | {(n, 'Texture2D') for n in TEXTURES}
SIZE = 57606144


def test_entry_points():
    here = os.path.dirname(os.path.abspath(__file__))
    assert bb.BASE == os.path.join(here, 'build', 'druza-skins', 'tremor-set1', 'belt', 'CHAR_Tremor_A.xxx')
    assert bb.OUT == os.path.join(here, 'build', 'set1-tests', 'arms', 'CHAR_Tremor_A.xxx')
    assert bb.SHEET == os.path.join(here, 'img', 'set1_arms_build.jpg')


@pytest.fixture(scope='module')
def built_path(tmp_path_factory):
    d = tmp_path_factory.mktemp('arms')
    return bb.build(str(d / 'pkg' / 'CHAR_Tremor_A.xxx'), bb.BASE)


@pytest.fixture(scope='module')
def base():
    return Package.load(bb.BASE)


@pytest.fixture(scope='module')
def built(built_path):
    return Package.load(built_path)


@pytest.fixture(scope='module')
def arms(base):
    edit = MeshEdit.load(base)
    return edit, sa.apply(edit)


def test_file_size(built_path):
    assert os.path.getsize(built_path) == os.path.getsize(bb.BASE) == SIZE


def test_only_allowed_exports_change(base, built):
    assert len(base.data) == len(built.data)
    assert [(e.name, e.offset, e.size) for e in base.exports] == [(e.name, e.offset, e.size) for e in built.exports]
    keep = np.ones(len(base.data), bool)
    for e in base.exports:
        if (e.name, e.class_name) in ALLOWED:
            keep[e.offset:e.offset + e.size] = False
    a, b = np.frombuffer(base.data, 'u1'), np.frombuffer(built.data, 'u1')
    assert np.array_equal(a[keep], b[keep])


def test_mesh_counts_unchanged(base, built):
    m0, m1 = read_mesh(base, 'Tremor_A'), read_mesh(built, 'Tremor_A')
    assert [(s.material, s.chunk, s.base_index, s.triangles) for s in m0.sections] == \
           [(s.material, s.chunk, s.base_index, s.triangles) for s in m1.sections]
    assert [(c.base_vertex, c.rigid, list(c.bone_map)) for c in m0.chunks] == [(c.base_vertex, c.rigid, list(c.bone_map)) for c in m1.chunks]
    assert m0.indices == m1.indices
    s0, s1 = read_streams(base, m0), read_streams(built, m1)
    assert s0['count'] == s1['count'] == 23362 and s0['adjacency_count'] == s1['adjacency_count']
    assert np.array_equal(np.asarray(s0['tail']), np.asarray(s1['tail']))


def test_mesh_bytes_only_arm_positions_and_tangents(base, built, arms):
    # внутри меша меняются только позиции и касательные сдвинутых вершин; индексы, соседство, веса, UV — как в основе
    s = read_streams(base, read_mesh(base, 'Tremor_A'))
    e = next(x for x in base.exports if (x.name, x.class_name) == ('Tremor_A', 'SkeletalMesh'))
    a = np.frombuffer(base.data, 'u1')[e.offset:e.offset + e.size]
    b = np.frombuffer(built.data, 'u1')[e.offset:e.offset + e.size]
    ok = np.zeros(e.size, bool)
    for v in arms[1].moved:
        for at, size in ((s['positions_at'] + 12 * v, 12), (s['tangents_at'] + 8 * v, 8)):
            ok[at - e.offset:at - e.offset + size] = True
    diff = a != b
    assert diff.sum() > 1000
    assert not (diff & ~ok).any()


def _blocks_changed(pkg0, pkg1, mip):
    a = np.frombuffer(pkg0.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
    b = np.frombuffer(pkg1.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
    return (a != b).any(1).reshape(max(mip.height // 4, 1), max(mip.width // 4, 1))


def _pool(mask, f):
    h, w = mask.shape
    return mask.reshape(h // f, f, w // f, f).any((1, 3))


def test_texture_blocks_change_only_under_paint(base, built, arms):
    # перекодируются только блоки BC7 4×4, в которые попала краска; маска Pmsk не меняется вовсе
    for name in TEXTURES[:2]:
        t = mkx_texture.read_texture(base, name)
        allowed = sa.allowed_mask(arms[0], arms[1], t.mips[0].width)
        for k, mip in enumerate(t.mips):
            if mip.width < 4:
                break
            changed = _blocks_changed(base, built, mip)
            assert not (changed & ~_pool(allowed, t.mips[0].width // mip.width * 4)).any(), (name, k)
            if k < 4:
                assert changed.sum() > 10, (name, k)
    t = mkx_texture.read_texture(base, 'Tremor_A1_Pmsk')
    lo, hi = t.mips[0].offset, max(m.offset + m.size for m in t.mips)
    assert base.data[lo:hi] == built.data[lo:hi]


def _decoded(pkg, name, level=0):
    t = mkx_texture.read_texture(pkg, name)
    return np.asarray(mkx_texture.decode_mip(pkg, t.mips[level]).convert('RGBA'), int)


def lum(px):
    return px[..., :3] @ np.array([0.30, 0.59, 0.11])


def test_lines_in_package(base, built, arms):
    m = sa.masks(arms[0], arms[1], 2048)
    old, new = _decoded(base, 'Tremor_A1_Diff'), _decoded(built, 'Tremor_A1_Diff')
    assert lum(new[m.shadow]).mean() < 0.4 * lum(old[m.shadow]).mean()
    assert lum(new[m.lip]).mean() > 1.1 * lum(old[m.lip]).mean()
    # мелкие уровни тоже пересобраны: на уровне 1 (1024) тень видна (полоса у самой кромки узкая, 2–3 точки)
    small = _pool(m.shadow, 2) & ~_pool(~m.shadow, 2)
    o1, n1 = _decoded(base, 'Tremor_A1_Diff', 1), _decoded(built, 'Tremor_A1_Diff', 1)
    assert small.sum() > 200 and lum(n1[small]).mean() < 0.5 * lum(o1[small]).mean()


def test_textures_saved_next_to_package(built_path):
    d = os.path.join(os.path.dirname(built_path), 'textures')
    for n in TEXTURES:
        assert Image.open(os.path.join(d, n + '.png')).size[0] in (2048, 4096)


def test_render_sheet(built_path, tmp_path):
    path = bb.render_sheet(bb.BASE, built_path, str(tmp_path / 'sheet.jpg'))
    img = Image.open(path)
    assert img.size[0] == 2 * 760 and img.size[1] > 2 * 760


# --- на расцветке: «Кровавый кристалл» с «Набором 1» ----------------------------------------------------------------

@pytest.fixture(scope='module')
def on_skin(tmp_path_factory):
    d = tmp_path_factory.mktemp('arms-skin')
    return bb.build(str(d / 'pkg' / 'CHAR_Tremor_A.xxx'), bb.SKIN_BASE)


def test_on_skin_changes_only_mesh_and_textures(on_skin):
    assert os.path.getsize(on_skin) == SIZE
    test_only_allowed_exports_change(Package.load(bb.SKIN_BASE), Package.load(on_skin))


def test_on_skin_same_shape(on_skin, built):
    a, b = MeshEdit.load(Package.load(on_skin)), MeshEdit.load(built)
    assert np.array_equal(a.P, b.P) and np.array_equal(a.T, b.T)


def test_on_skin_takes_stone_from_the_skin(on_skin, built, arms):
    # тень и кромки — множитель на краску самой основы: на расцветке её прожилки остаются, цвет не с «По умолчанию»
    m = sa.masks(arms[0], arms[1], 2048)
    skin0 = _decoded(Package.load(bb.SKIN_BASE), 'Tremor_A1_Diff')
    skin1 = _decoded(Package.load(on_skin), 'Tremor_A1_Diff')
    default = _decoded(built, 'Tremor_A1_Diff')
    assert lum(skin1[m.shadow]).mean() < 0.4 * lum(skin0[m.shadow]).mean()
    assert np.abs(skin1[m.lip, :3] - default[m.lip, :3]).mean() > 8
    plain = m.plate & ~m.shadow_any & ~m.lip_any
    assert np.abs(skin1[plain] - skin0[plain]).mean() < 2
