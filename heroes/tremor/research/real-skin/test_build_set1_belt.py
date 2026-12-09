import os

import numpy as np
import pytest
from PIL import Image

import build_druza
import build_set1_belt as bb
import druza_skins
import mkx_texture
import set1_belt as sb
from mkx_package import Package
from mkx_skelmesh import read_mesh, read_streams
from slots import MeshEdit

TEXTURES = ('Tremor_A1_Diff', 'Tremor_A1_Norm', 'Tremor_A1_Pmsk')
ALLOWED = {('Tremor_A', 'SkeletalMesh')} | {(n, 'Texture2D') for n in TEXTURES}


@pytest.fixture(scope='module')
def built_path(tmp_path_factory):
    d = tmp_path_factory.mktemp('belt')
    return bb.build(str(d / 'pkg' / 'CHAR_Tremor_A.xxx'), base=bb.ensure_base())


@pytest.fixture(scope='module')
def base():
    return Package.load(bb.ensure_base())


@pytest.fixture(scope='module')
def built(built_path):
    return Package.load(built_path)


@pytest.fixture(scope='module')
def belt(base):
    edit = MeshEdit.load(base)
    return edit, sb.apply(edit)


def test_file_size(built_path):
    assert os.path.getsize(built_path) == os.path.getsize(bb.BASE) == 57606144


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


def test_mesh_bytes_only_knee_positions_and_tangents(base, built, belt):
    # внутри меша меняются только позиции и касательные сдвинутых вершин; индексы, соседство, веса, UV — как в основе
    s = read_streams(base, read_mesh(base, 'Tremor_A'))
    e = next(x for x in base.exports if (x.name, x.class_name) == ('Tremor_A', 'SkeletalMesh'))
    a = np.frombuffer(base.data, 'u1')[e.offset:e.offset + e.size]
    b = np.frombuffer(built.data, 'u1')[e.offset:e.offset + e.size]
    ok = np.zeros(e.size, bool)
    for v in belt[1].moved:
        for at, size in ((s['positions_at'] + 12 * v, 12), (s['tangents_at'] + 8 * v, 8)):
            ok[at - e.offset:at - e.offset + size] = True
    diff = a != b
    assert diff.sum() > 100
    assert not (diff & ~ok).any()


def _blocks_changed(pkg0, pkg1, mip):
    a = np.frombuffer(pkg0.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
    b = np.frombuffer(pkg1.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
    return (a != b).any(1).reshape(max(mip.height // 4, 1), max(mip.width // 4, 1))


def _pool(mask, f):
    h, w = mask.shape
    return mask.reshape(h // f, f, w // f, f).any((1, 3))


def test_texture_blocks_change_only_under_paint(base, built, belt):
    # перекодируются только блоки BC7 4×4, в которые попала краска; остальные байты — как в основе
    for name in TEXTURES:
        t = mkx_texture.read_texture(base, name)
        allowed = sb.allowed_mask(belt[0], belt[1], t.mips[0].width)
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


def test_pmsk_in_package(built, belt):
    m = sb.masks(belt[0], belt[1], 2048)
    a = _decoded(built, 'Tremor_A1_Pmsk')[..., 3]
    assert np.median(a[m.plate]) >= 250 and np.median(a[m.stone]) <= 5
    small = _decoded(built, 'Tremor_A1_Pmsk', 3)[..., 3]          # мелкие уровни тоже пересобраны
    assert np.median(small[_pool(m.plate, 8) & ~_pool(~m.plate, 8)]) >= 240


def test_write_blocks_keeps_other_blocks(base):
    pkg = Package.load(bb.BASE)
    name = 'Tremor_A1_Pmsk'
    img = Image.fromarray(_decoded(pkg, name).astype('u1'))
    a = np.asarray(img).copy()
    a[1000:1010, 1001:1011] = (10, 200, 30, 0)
    bb.write_blocks(pkg, name, Image.fromarray(a))
    t = mkx_texture.read_texture(pkg, name)
    for k, mip in enumerate(t.mips[:6]):
        f = 2 ** k
        want = np.zeros((2048 // f, 2048 // f), bool)
        want[1000 // f:1009 // f + 1, 1001 // f:1010 // f + 1] = True
        assert np.array_equal(_blocks_changed(base, pkg, mip), _pool(want, 4)), k
    px = _decoded(pkg, name)[1002:1008, 1003:1009]
    assert np.abs(px - (10, 200, 30, 0)).max() <= 3


# --- пояс на расцветке: основа — «Друза», собранная поверх скина ---------------------------------------------------

@pytest.fixture(scope='module')
def on_skin(tmp_path_factory):
    v = next(v for v in druza_skins.variants() if v.id == 'tremor-blood-crystal-set1')
    d = tmp_path_factory.mktemp('belt-skin')
    druza = build_druza.main(str(d / 'druza' / 'CHAR_Tremor_A.xxx'), base=v.base_path, crystal_rgb=v.crystal)
    return druza, bb.build(str(d / 'pkg' / 'CHAR_Tremor_A.xxx'), base=druza)


def test_on_skin_changes_only_mesh_and_textures(on_skin):
    druza, path = on_skin
    assert os.path.getsize(path) == 57606144
    test_only_allowed_exports_change(Package.load(druza), Package.load(path))


def test_on_skin_takes_stone_from_the_skin(on_skin, built):
    # камень берётся с предплечья скина-основы, поэтому краска пластины не совпадает с поясом на «По умолчанию»
    _, path = on_skin
    edit = MeshEdit.load(Package.load(path))
    rows = sb.plate_rows(edit)
    uv = np.mod(edit.UV[edit.tris[rows]][:, :, :2].mean(1), 1.0)
    px = (uv * 2048).astype(int)
    a, b = _decoded(Package.load(path), 'Tremor_A1_Diff'), _decoded(built, 'Tremor_A1_Diff')
    assert np.abs(a[px[:, 1], px[:, 0], :3] - b[px[:, 1], px[:, 0], :3]).mean() > 8
