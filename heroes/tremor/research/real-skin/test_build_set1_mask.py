import os

import numpy as np
import pytest

import build_set1_mask as bm
import mkx_texture
import set1_mask as sm
from mkx_package import Package
from mkx_skelmesh import read_mesh, read_streams
from set1_belt import rock_pixels
from slots import MeshEdit

TEXTURES = ('Tremor_A1_Diff', 'Tremor_A1_Norm', 'Tremor_A1_Pmsk')
ALLOWED = {('Tremor_A', 'SkeletalMesh')} | {(n, 'Texture2D') for n in TEXTURES}
SKIN = os.path.join(bm.HERE, 'build', 'druza-skins', 'tremor-blood-crystal-set1', 'belt', 'CHAR_Tremor_A.xxx')


@pytest.fixture(scope='module')
def built_path(tmp_path_factory):
    d = tmp_path_factory.mktemp('mask')
    stamp = os.stat(bm.BASE).st_mtime_ns
    path = bm.build(str(d / 'pkg' / 'CHAR_Tremor_A.xxx'), base=bm.BASE)
    assert os.stat(bm.BASE).st_mtime_ns == stamp          # основа только читается
    return path


@pytest.fixture(scope='module')
def base():
    return Package.load(bm.BASE)


@pytest.fixture(scope='module')
def built(built_path):
    return Package.load(built_path)


@pytest.fixture(scope='module')
def mask(base):
    edit = MeshEdit.load(base)
    return edit, sm.apply(edit)


def test_file_size(built_path):
    assert os.path.getsize(built_path) == os.path.getsize(bm.BASE) == 57606144


def test_textures_for_viewing_next_to_package(built_path):
    d = os.path.join(os.path.dirname(built_path), 'textures')
    assert sorted(os.listdir(d)) == sorted(f'{n}.png' for n in TEXTURES)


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


def test_mesh_bytes_only_mask_positions_and_tangents(base, built, mask):
    # внутри меша меняются только позиции и касательные сдвинутых вершин маски
    s = read_streams(base, read_mesh(base, 'Tremor_A'))
    e = next(x for x in base.exports if (x.name, x.class_name) == ('Tremor_A', 'SkeletalMesh'))
    a = np.frombuffer(base.data, 'u1')[e.offset:e.offset + e.size]
    b = np.frombuffer(built.data, 'u1')[e.offset:e.offset + e.size]
    ok = np.zeros(e.size, bool)
    for v in mask[1].moved:
        for at, size in ((s['positions_at'] + 12 * v, 12), (s['tangents_at'] + 8 * v, 8)):
            ok[at - e.offset:at - e.offset + size] = True
    diff = a != b
    assert diff.sum() > 1000
    assert not (diff & ~ok).any()


def test_mesh_in_package_is_apply_result(built, mask):
    edit = MeshEdit.load(built)
    assert np.array_equal(edit.P, mask[0].P) and np.array_equal(edit.T, mask[0].T)


def _blocks_changed(pkg0, pkg1, mip):
    a = np.frombuffer(pkg0.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
    b = np.frombuffer(pkg1.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
    return (a != b).any(1).reshape(max(mip.height // 4, 1), max(mip.width // 4, 1))


def _pool(m, f):
    h, w = m.shape
    return m.reshape(h // f, f, w // f, f).any((1, 3))


def test_texture_blocks_change_only_under_paint(base, built, mask):
    # перекодируются только блоки BC7 4×4, в которые попала краска; остальные байты — как в основе
    for name in TEXTURES:
        t = mkx_texture.read_texture(base, name)
        allowed = sm.allowed_mask(mask[0], mask[1], t.mips[0].width)
        for k, mip in enumerate(t.mips):
            if mip.width < 4:
                break
            changed = _blocks_changed(base, built, mip)
            ok = _pool(allowed, t.mips[0].width // mip.width * 4)
            assert not (changed & ~ok).any(), (name, k)
            if k < 4:
                assert changed.sum() > 10, (name, k)


def _decoded(pkg, name, level=0):
    t = mkx_texture.read_texture(pkg, name)
    return np.asarray(mkx_texture.decode_mip(pkg, t.mips[level]).convert('RGBA'), int)


def test_pmsk_in_package(built, mask):
    m = sm.texels(mask[0], mask[1], 2048)
    a = _decoded(built, 'Tremor_A1_Pmsk')[..., 3]
    assert np.median(a[m]) >= 250
    small = _decoded(built, 'Tremor_A1_Pmsk', 3)[..., 3]          # мелкие уровни тоже пересобраны
    assert np.median(small[_pool(m, 8) & ~_pool(~m, 8)]) >= 240


def test_diff_in_package_is_stone(base, built, mask):
    m = sm.texels(mask[0], mask[1], 2048)
    old, new = _decoded(base, 'Tremor_A1_Diff')[m], _decoded(built, 'Tremor_A1_Diff')[m]
    warm = lambda px: (px[:, 0] - px[:, 2]).mean()
    assert warm(new) > warm(old) + 6


# --- маска на расцветке: основа — «Набор 1 — Кровавый кристалл» (в ней уже «Друза», пояс и колени) --------------

@pytest.fixture(scope='module')
def on_skin(tmp_path_factory):
    d = tmp_path_factory.mktemp('mask-skin')
    stamp = os.stat(SKIN).st_mtime_ns
    path = bm.build(str(d / 'pkg' / 'CHAR_Tremor_A.xxx'), base=SKIN)
    assert os.stat(SKIN).st_mtime_ns == stamp
    return path


def test_on_skin_changes_only_mesh_and_textures(on_skin):
    assert os.path.getsize(on_skin) == 57606144
    test_only_allowed_exports_change(Package.load(SKIN), Package.load(on_skin))


def test_on_skin_same_shape(on_skin, built):
    # форма маски от расцветки не зависит
    a, b = MeshEdit.load(Package.load(on_skin)), MeshEdit.load(built)
    assert np.array_equal(a.P, b.P) and np.array_equal(a.T, b.T)


def test_on_skin_takes_stone_from_the_skin(on_skin, built, mask):
    # камень берётся с предплечья скина-основы, поэтому краска маски не совпадает с маской на «По умолчанию»
    m = sm.texels(mask[0], mask[1], 2048)
    a, b = _decoded(Package.load(on_skin), 'Tremor_A1_Diff')[m], _decoded(built, 'Tremor_A1_Diff')[m]
    assert np.abs(a[:, :3] - b[:, :3]).mean() > 8
    rock = rock_pixels(mask[0], _decoded(Package.load(SKIN), 'Tremor_A1_Diff'))
    assert np.linalg.norm(a[:, :3].mean(0) - rock[:, :3].mean(0)) < np.linalg.norm(b[:, :3].mean(0) - rock[:, :3].mean(0))
