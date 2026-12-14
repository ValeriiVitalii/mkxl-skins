import json
import os

import numpy as np
import pytest
from PIL import Image

import gear_lib as gl
from mkx_package import Package
from mkx_skelmesh import read_mesh, read_streams
from render import unpack_bones, unpack_normals


def _read(path):
    with open(path, 'rb') as f:
        return f.read()


@pytest.fixture(scope='module')
def orig_bytes():
    return _read(gl.ORIG)


@pytest.fixture
def pkg():
    return Package.load(gl.ORIG)


@pytest.fixture(scope='module')
def orig_body():
    return gl.Edit.load(Package.load(gl.ORIG), gl.BODY)


@pytest.fixture(scope='module')
def orig_hat():
    return gl.Edit.load(Package.load(gl.ORIG), gl.HAT)


def _snapshot(edit):
    return {k: getattr(edit, k).copy() for k in ('P', 'T', 'SK', 'UV', 'PM', 'tris', 'adj')}


def _same(edit, snap):
    return all(np.array_equal(getattr(edit, k), v) for k, v in snap.items())


def _tetra(center, size=4.0):
    """Тетраэдр с плоскими гранями: 12 вершин, 4 треугольника с обходом «наружу», 4 точки по положению."""
    c = np.asarray(center, 'f8')
    a = size / np.sqrt(8)
    corners = c + a * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], 'f8')
    pos, nrm, tris, uv = [], [], [], []
    for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        p = corners[list(f)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(n, p.mean(0) - c) < 0:
            p, n = p[[0, 2, 1]], -n
        b = len(pos)
        pos += list(p)
        nrm += [n / np.linalg.norm(n)] * 3
        uv += [(0.1, 0.1), (0.2, 0.1), (0.1, 0.2)]
        tris.append((b, b + 1, b + 2))
    return np.array(pos, 'f4'), np.array(nrm, 'f4'), np.array(tris, 'i4'), np.array(uv, 'f4')


def _body_stock(edit):
    v = gl.section_verts(edit, 0)
    return gl.Stock.of(edit, v[gl.hidden(gl.BODY)[v]])


def _hat_frame(edit):
    """Куски каркаса шляпы: всё, кроме самого большого (конус с полями)."""
    return gl.components(edit, gl.section_rows(edit, 0))[1:]


def _same_pos(P, a, b):
    return np.all(np.isclose(P[a], P[b], atol=1e-4), axis=-1)


def _adjacency_consistent(P, tris, adj):
    """Доля строк, у которых пары рёбер и углы соседства совпадают по положению с вершинами треугольника."""
    ok = np.ones(len(tris), bool)
    for k in range(3):
        ok &= _same_pos(P, adj[:, 3 + 2 * k], tris[:, k]) & _same_pos(P, adj[:, 4 + 2 * k], tris[:, (k + 1) % 3])
        ok &= _same_pos(P, adj[:, 9 + k], tris[:, k])
    ok &= np.all(adj[:, :3] == tris, axis=1)
    return ok


# --- константы и раскладка буферов ---

def test_constants():
    assert gl.CHAR == 'CHAR_Raiden_B.xxx' and gl.BODY == 'Raiden_B' and gl.HAT == 'Raiden_B_Hat_sk'
    assert gl.TEXTURES == ('Raiden_B_DIFF', 'Raiden_B_Norm', 'Raiden_B_Pmsk')
    assert os.path.basename(gl.ORIG) == gl.CHAR and os.path.getsize(gl.ORIG) == 41680896
    assert gl.BUILD == os.path.join(os.path.dirname(os.path.abspath(gl.__file__)), 'build')


@pytest.mark.parametrize('name, verts, rows', [(gl.BODY, 14632, 24752), (gl.HAT, 2534, 3568)])
def test_buffer_layout(pkg, name, verts, rows):
    # блок развёрток записан дважды подряд, соседство — 12 номеров на треугольник: проверено, а не предположено
    m = read_mesh(pkg, name)
    s = read_streams(pkg, m)
    assert s['count'] == verts and len(m.indices) == 3 * rows
    raw = np.frombuffer(pkg.data, '<u2', len(s['uv']) * 4, s['uv_at']).reshape(-1, 4)
    assert len(raw) == 2 * verts and np.array_equal(raw[:verts], raw[verts:])
    assert s['adjacency_count'] == 12 * rows
    e = gl.Edit.load(pkg, name)
    assert _adjacency_consistent(e.P, e.tris, e.adj).all()


@pytest.mark.parametrize('name', [gl.BODY, gl.HAT])
def test_load_write_roundtrip_bytes(pkg, orig_bytes, tmp_path, name):
    e = gl.Edit.load(pkg, name)
    e.write()
    assert pkg.data == pkg._orig
    out = gl.save_package(pkg, str(tmp_path / 'x' / gl.CHAR))
    assert _read(out) == orig_bytes


def test_both_meshes_roundtrip_bytes(pkg, orig_bytes, tmp_path):
    body, hat = gl.Edit.load(pkg, gl.BODY), gl.Edit.load(gl.ORIG, gl.HAT)
    assert hat.pkg is not pkg                     # путь тоже годится: пакет читается заново
    hat = gl.Edit.load(pkg, gl.HAT)
    body.write()
    hat.write()
    assert _read(gl.save_package(pkg, str(tmp_path / gl.CHAR))) == orig_bytes


def test_write_changes_both_uv_copies(pkg):
    e = gl.Edit.load(pkg, gl.HAT)
    e.UV[5] = (0.25, 0.5, 0.75, 0.125)
    e.P[5] += 1.0
    e.tris[3] = (1, 2, 3)
    e.adj[3] = np.arange(12)
    e.write()
    m = read_mesh(pkg, gl.HAT)
    s = read_streams(pkg, m)
    n = s['count']
    assert np.array_equal(s['uv'][5], [0.25, 0.5, 0.75, 0.125])
    assert np.array_equal(s['uv'][n + 5], [0.25, 0.5, 0.75, 0.125])
    assert np.array_equal(s['positions'][5], e.P[5])
    assert np.array_equal(np.array(m.indices).reshape(-1, 3)[3], (1, 2, 3))
    adj = np.frombuffer(pkg.data, '<u2', s['adjacency_count'], s['adjacency_at']).reshape(-1, 12)
    assert np.array_equal(adj[3], np.arange(12))
    assert gl.changed_exports(Package.load(gl.ORIG), pkg) == {gl.HAT}


# --- секции, кости, куски ---

def test_sections(orig_body, orig_hat):
    e = orig_body
    assert len(e.mesh.sections) == 8
    for i in range(8):
        rows = gl.section_rows(e, i)
        assert len(rows) == e.mesh.sections[i].triangles
        assert np.array_equal(np.unique(e.tris[rows]), gl.section_verts(e, i))
    assert len(gl.section_verts(e, 0)) == 3032 and len(gl.section_rows(e, 0)) == 5140
    assert len(gl.section_verts(orig_hat, 0)) == 2534 and len(gl.section_rows(orig_hat, 0)) == 3568


def test_main_bone(orig_body, orig_hat):
    assert gl.main_bone(orig_hat, gl.section_verts(orig_hat, 0)) == 'Scale'
    e = orig_body
    v = gl.section_verts(e, 1)
    left_fore = v[(e.P[v, 1] < -60) & (e.P[v, 2] > 130)]
    right_shin = v[(e.P[v, 1] > 0) & (e.P[v, 2] > 25) & (e.P[v, 2] < 55)]
    assert 'Left' in gl.main_bone(e, left_fore) and 'Arm' in gl.main_bone(e, left_fore)
    assert gl.main_bone(e, right_shin) in ('RightLeg', 'RightLegRoll')


def test_components_hat(orig_hat):
    parts = gl.components(orig_hat, gl.section_rows(orig_hat, 0))
    sizes = [len(np.unique(orig_hat.tris[p])) for p in parts]
    assert sizes == [1720, 216, 210, 200, 100, 88]
    tris = {len(np.unique(orig_hat.tris[p])): len(p) for p in parts}
    assert tris[216] == 256 and tris[100] + tris[88] == 232
    assert sum(len(p) for p in parts) == 3568
    assert len(np.unique(np.concatenate(parts))) == 3568


def test_components_glue_by_position(pkg):
    # швы развёртки: разные вершины в одной точке склеивают куски, номера точек не нужны
    e = gl.Edit.load(pkg, gl.HAT)
    e.PM[:] = np.arange(len(e.PM))
    parts = gl.components(e, gl.section_rows(e, 0))
    assert [len(np.unique(e.tris[p])) for p in parts] == [1720, 216, 210, 200, 100, 88]


# --- нормали и касательные ---

def test_recompute_frames_matches_original(pkg, orig_body):
    # соглашение о нормалях (обход в буфере обратный) и касательных выводится из оригинала
    e = gl.Edit.load(pkg, gl.BODY)
    v = gl.section_verts(e, 1)
    gl.recompute_frames(e, v)
    n0, n1 = unpack_normals(orig_body.T[v]), unpack_normals(e.T[v])
    assert (np.sum(n0 * n1, axis=1) > 0.9).mean() > 0.9
    tx = lambda t: (t[:, 0:3].astype('f4') - 127.5) / 127.5
    assert (np.sum(tx(orig_body.T[v]) * tx(e.T[v]), axis=1) > 0.7).mean() > 0.9
    assert (e.T[v, 7] == orig_body.T[v, 7]).mean() > 0.95
    assert (e.T[:, 3] == 0).all()
    others = np.setdiff1d(np.arange(len(e.P)), v)
    assert np.array_equal(e.T[others], orig_body.T[others])


def test_recompute_frames_shared_normal_at_seams(pkg):
    e = gl.Edit.load(pkg, gl.BODY)
    v = gl.section_verts(e, 1)
    e.P[v] += unpack_normals(e.T[v]) * 0.5
    gl.recompute_frames(e, v)
    key = np.round(e.P[v].astype('f8'), 3)
    g = np.unique(key, axis=0, return_inverse=True)[1].ravel()
    seam = np.bincount(g)[g] > 1
    assert seam.sum() > 50
    N = e.T[v, 4:7]
    first = {}
    for gi, n in zip(g[seam], N[seam]):
        assert np.array_equal(first.setdefault(gi, n), n)


# --- скрытые вершины ---

def test_hidden_counts():
    body, hat = gl.hidden(gl.BODY), gl.hidden(gl.HAT)
    assert body.dtype == bool and len(body) == 14632 and len(hat) == 2534
    e = gl.Edit.load(Package.load(gl.ORIG), gl.BODY)
    assert body[gl.section_verts(e, 0)].sum() == 276
    assert hat.sum() == 373


def test_hidden_vertices_have_only_hidden_triangles(orig_body):
    h = gl.hidden(gl.BODY)
    rows = gl.hidden_rows(gl.BODY)
    touching = np.isin(orig_body.tris, np.where(h)[0]).any(1)
    assert rows[touching].all()
    assert rows[gl.section_rows(orig_body, 0)].sum() == 591


def test_hidden_uses_cache(monkeypatch):
    gl.hidden(gl.BODY)
    files = [f for f in os.listdir(gl.CACHE) if f.startswith('visibility_')]
    assert files
    gl._VISIBILITY.clear()

    def boom(*a, **k):
        raise AssertionError('видимость пересчитывается, хотя есть кэш')

    monkeypatch.setattr(gl, '_compute_visibility', boom)
    assert gl.hidden(gl.HAT).sum() == 373


# --- запас и запись деталей ---

def test_stock_of_body(orig_body):
    st = _body_stock(orig_body)
    assert len(st.verts) == 276 and st.chunk == 0
    assert np.isin(st.tri_rows, gl.section_rows(orig_body, 0)).all()
    touching = np.where(np.isin(orig_body.tris, st.verts).any(1))[0]
    assert np.isin(touching, st.tri_rows).all()
    outside = np.setdiff1d(np.arange(len(orig_body.PM)), st.verts)
    assert not np.isin(st.point_ids, orig_body.PM[outside]).any()


def test_stock_of_rejects_open_stock(orig_body):
    v = gl.section_verts(orig_body, 0)
    with pytest.raises(ValueError):
        gl.Stock.of(orig_body, v[:10], rows=[])          # треугольники вершин не в запасе
    with pytest.raises(ValueError):
        gl.Stock.of(orig_body, np.concatenate([v[:3], gl.section_verts(orig_body, 1)[:3]]))   # два чанка


def test_fill_stock_body(pkg, orig_body):
    e = gl.Edit.load(pkg, gl.BODY)
    st = _body_stock(e)
    pos, nrm, tris, uv = _tetra((14, 0, 125))
    w = np.tile([0.7, 0.3], (12, 1))
    rest = gl.fill_stock(e, st, pos, nrm, tris, uv, uv + 0.5, [['Hips', 'Spine']] * 12, w)
    target, rows = rest.placed_verts, rest.placed_rows
    assert len(target) == 12 and len(rows) == 4
    assert np.isin(target, st.verts).all() and np.isin(rows, st.tri_rows).all()
    assert np.array_equal(e.P[target], pos)
    # развёртка в буфере 16-битная: в памяти она сразу такая, как ляжет в пакет
    assert np.array_equal(e.UV[target, :2], uv.astype('f2')) and np.array_equal(e.UV[target, 2:], (uv + 0.5).astype('f2'))
    # обход в буфере обратный: нормаль грани по обходу смотрит против нормали вершины
    t = e.tris[rows].astype('i8')
    P = e.P.astype('f8')
    face = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    assert (np.sum(face * unpack_normals(e.T)[t[:, 0]], axis=1) < 0).all()
    # веса: две кости из карты чанка, по убыванию, сумма 255, только мягкие вершины
    ch = e.mesh.chunks[0]
    assert (target >= ch.base_vertex + ch.rigid).all()
    bi, bw = unpack_bones(e.SK[target])
    bmap = np.array(ch.bone_map)
    assert [e.names[b] for b in bmap[bi[0, :2]]] == ['Hips', 'Spine']
    assert np.allclose(bw[:, :2] * 255, [[179, 76]] * 12, atol=1) and np.allclose(bw.sum(1), 1)
    # остаток — то, что не тронуто
    assert not np.isin(rest.verts, target).any() and not np.isin(rest.tri_rows, rows).any()
    assert set(rest.verts.tolist()) < set(st.verts.tolist())


def test_fill_stock_mixed_bones(pkg):
    # в запасе секции 0 первыми (по номеру) идут жёсткие вершины чанка: на них — только вершины с одной костью
    e = gl.Edit.load(pkg, gl.BODY)
    st = _body_stock(e)
    ch = e.mesh.chunks[0]
    soft_lo = ch.base_vertex + ch.rigid
    assert st.verts[0] < soft_lo
    pos, nrm, tris, uv = _tetra((14, 0, 125))
    bones = [['Hips', 'Spine']] * 6 + [['Spine', 'Hips']] * 6
    w = [[1.0, 0.0]] * 6 + [[0.5, 0.5]] * 6
    rest = gl.fill_stock(e, st, pos, nrm, tris, uv, None, bones, w)
    t = rest.placed_verts
    assert (t[6:] >= soft_lo).all()
    bi, bw = unpack_bones(e.SK[t])
    assert (bw[:6, 0] == 1).all() and (bw[6:, :2] > 0.45).all()
    rigid = t[t < soft_lo]
    assert len(rigid) and (unpack_bones(e.SK[rigid])[1][:, 0] == 1).all()


def test_fill_stock_keeps_rest_of_mesh(pkg, orig_body):
    e = gl.Edit.load(pkg, gl.BODY)
    st = _body_stock(e)
    rest = gl.fill_stock(e, st, *_tetra((14, 0, 125))[:3], _tetra((14, 0, 125))[3], None, 'Hips')
    taken = np.setdiff1d(st.verts, rest.verts)
    taken_rows = np.setdiff1d(st.tri_rows, rest.tri_rows)
    o = orig_body
    keep = np.setdiff1d(np.arange(len(o.P)), taken)
    for k in ('P', 'T', 'SK', 'UV', 'PM'):
        assert np.array_equal(getattr(e, k)[keep], getattr(o, k)[keep]), k
    other = np.setdiff1d(np.arange(len(o.tris)), taken_rows)
    assert np.array_equal(e.tris[other], o.tris[other])
    # соседство вне запаса меняется только там, где ребро или угол ссылались на забранные вершины
    a1, a0 = e.adj[other], o.adj[other]
    assert np.array_equal(a1[:, :3], a0[:, :3])
    for cols in ([3, 4], [5, 6], [7, 8], [9], [10], [11]):
        changed = (a1[:, cols] != a0[:, cols]).any(1)
        assert np.isin(a0[changed][:, cols], taken).any(1).all()
    assert (e.adj != o.adj).any()
    e.write()
    assert gl.changed_exports(Package.load(gl.ORIG), pkg) == {gl.BODY}


def test_fill_stock_adjacency_consistent(pkg):
    e = gl.Edit.load(pkg, gl.BODY)
    st = _body_stock(e)
    rest = gl.fill_stock(e, st, *_tetra((14, 0, 125))[:3], _tetra((14, 0, 125))[3], None, 'Hips')
    e.write()
    m = read_mesh(pkg, gl.BODY)
    s = read_streams(pkg, m)
    adj = np.frombuffer(pkg.data, '<u2', s['adjacency_count'], s['adjacency_at']).reshape(-1, 12)
    tris = np.array(m.indices).reshape(-1, 3)
    assert _adjacency_consistent(s['positions'], tris, adj).all()
    # новые и вырожденные треугольники ссылаются только на свои вершины
    taken_rows = np.setdiff1d(st.tri_rows, rest.tri_rows)
    assert (adj[taken_rows, :] == adj[taken_rows][:, [0, 1, 2, 0, 1, 1, 2, 2, 0, 0, 1, 2]]).all()
    taken = np.setdiff1d(st.verts, rest.verts)
    others = np.setdiff1d(np.arange(len(tris)), taken_rows)
    assert not np.isin(adj[others], taken).any()


def test_fill_stock_point_ids(pkg):
    e = gl.Edit.load(pkg, gl.BODY)
    st = _body_stock(e)
    pos, nrm, tris, uv = _tetra((14, 0, 125))
    rest = gl.fill_stock(e, st, pos, nrm, tris, uv, uv, 'Hips')
    taken = np.setdiff1d(st.verts, rest.verts)
    new = rest.placed_verts
    outside = np.setdiff1d(np.arange(len(e.PM)), taken)
    assert not np.isin(e.PM[new], e.PM[outside]).any()
    assert len(np.unique(e.PM[new])) == 4                    # четыре угла тетраэдра
    # каждый номер точки — одно положение во всём меше, как в оригинале
    key = np.unique(np.round(e.P.astype('f8'), 4), axis=0, return_inverse=True)[1].ravel()
    for pid in np.unique(e.PM[taken]):
        assert len(np.unique(key[e.PM == pid])) == 1


def test_fill_stock_collapses_spare(pkg):
    # три вершины, но 60 треугольников: строк не хватает, берутся лишние вершины — их схлопывают
    e = gl.Edit.load(pkg, gl.BODY)
    st = _body_stock(e)
    pos = np.array([[14, 0, 125], [14, 2, 125], [14, 0, 127]], 'f4')
    nrm = np.tile([[1, 0, 0]], (3, 1)).astype('f4')
    uv = np.array([[0.1, 0.1], [0.2, 0.1], [0.1, 0.2]], 'f4')
    tris = np.tile([[0, 1, 2]], (60, 1))
    rest = gl.fill_stock(e, st, pos, nrm, tris, uv, uv, 'Spine')
    taken = np.setdiff1d(st.verts, rest.verts)
    taken_rows = np.setdiff1d(st.tri_rows, rest.tri_rows)
    spare = np.setdiff1d(taken, rest.placed_verts)
    assert len(taken_rows) >= 60 and len(spare) > 0
    anchor = rest.placed_verts[0]
    assert np.array_equal(e.P[spare], np.repeat(e.P[anchor][None], len(spare), 0))
    assert not np.isin(e.tris, spare).any()
    degenerate = np.setdiff1d(taken_rows, rest.placed_rows)
    assert len(degenerate) == len(taken_rows) - 60
    assert (e.tris[degenerate] == anchor).all()
    ch = e.mesh.chunks[0]
    bi, bw = unpack_bones(e.SK[spare])
    assert (bw[:, 0] == 1).all() and (bi[:, 0] < len(ch.bone_map)).all()


def test_fill_stock_rigid_slots_single_bone(pkg, orig_hat):
    e = gl.Edit.load(pkg, gl.HAT)
    frame = _hat_frame(e)
    st = gl.Stock.of(e, np.unique(e.tris[frame[0]]))
    rest = gl.fill_stock(e, st, *_tetra((0, 0, 21))[:3], _tetra((0, 0, 21))[3], None, 'Scale')
    bi, bw = unpack_bones(e.SK[rest.placed_verts])
    assert (bw[:, 0] == 1).all() and (bi[:, 0] == 0).all()
    assert np.array_equal(e.SK[rest.placed_verts], np.tile(orig_hat.SK[0], (12, 1)))


def test_fill_stock_bone_outside_chunk_map(pkg):
    e = gl.Edit.load(pkg, gl.BODY)
    snap = _snapshot(e)
    st = _body_stock(e)
    pos, nrm, tris, uv = _tetra((14, 0, 125))
    with pytest.raises(ValueError, match='Head'):
        gl.fill_stock(e, st, pos, nrm, tris, uv, uv, 'Head')
    with pytest.raises(ValueError):
        gl.fill_stock(e, st, pos, nrm, tris, uv, uv, [['Hips', 'LeftHand']] * 12, [[0.5, 0.5]] * 12)
    with pytest.raises(ValueError):
        gl.fill_stock(e, st, pos, nrm, tris, uv, uv, [['Hips', 'Spine', 'Spine1', 'Spine2', 'Spine3']] * 12)
    assert _same(e, snap)
    h = gl.Edit.load(pkg, gl.HAT)
    hs = gl.Stock.of(h, np.unique(h.tris[_hat_frame(h)[0]]))
    with pytest.raises(ValueError):           # у чанка шляпы одна кость на вершину
        gl.fill_stock(h, hs, pos, nrm, tris, uv, uv, [['Scale', 'Root']] * 12, [[0.5, 0.5]] * 12)


def test_fill_stock_too_big(pkg):
    e = gl.Edit.load(pkg, gl.HAT)
    snap = _snapshot(e)
    frame = _hat_frame(e)
    st = gl.Stock.of(e, np.unique(e.tris[frame[-1]]))          # перемычка: 88 вершин
    pos, nrm, tris, uv = _tetra((0, 0, 21))
    big = lambda a, n: np.concatenate([a] * n)
    with pytest.raises(ValueError, match='не влезает'):
        gl.fill_stock(e, st, big(pos, 8), big(nrm, 8), tris, big(uv, 8), None, 'Scale')
    with pytest.raises(ValueError, match='не влезает'):
        gl.fill_stock(e, st, pos, nrm, big(tris, 200), uv, None, 'Scale')
    assert _same(e, snap)


def test_fill_stock_exhausted(pkg, orig_hat):
    # детали нужны все строки перемычки: строк в остатке нет, следующей вещи не влезет
    e = gl.Edit.load(pkg, gl.HAT)
    st = gl.Stock.of(orig_hat, np.unique(orig_hat.tris[_hat_frame(orig_hat)[-1]]))
    pos, nrm, tris, uv = _tetra((0, 0, 21))
    rest = gl.fill_stock(e, st, pos, nrm, np.resize(tris, (len(st.tri_rows), 3)), uv, None, 'Scale')
    # вершины, все треугольники которых ушли с соседями, остаются в запасе без строк и ни на что не ссылаются
    assert len(rest.tri_rows) == 0 and not np.isin(e.tris, rest.verts).any()
    left = gl.stock_left(e, orig_hat, st)
    assert left.verts.tolist() == rest.verts.tolist() and len(left.tri_rows) == 0
    snap = _snapshot(e)
    with pytest.raises(ValueError, match='не влезает'):
        gl.fill_stock(e, left, pos, nrm, tris, uv, None, 'Scale')
    assert _same(e, snap)


def test_fill_stock_occupied_stock(pkg):
    e = gl.Edit.load(pkg, gl.HAT)
    st = gl.Stock.of(e, np.unique(e.tris[_hat_frame(e)[0]]))
    args = (*_tetra((0, 0, 21))[:3], _tetra((0, 0, 21))[3], None, 'Scale')
    gl.fill_stock(e, st, *args)
    snap = _snapshot(e)
    with pytest.raises(ValueError, match='занят'):
        gl.fill_stock(e, st, *args)
    assert _same(e, snap)


def test_fill_stock_rest_and_stock_left(pkg, orig_hat, tmp_path):
    e = gl.Edit.load(pkg, gl.HAT)
    frame = _hat_frame(e)
    st = gl.Stock.of(e, np.concatenate([np.unique(e.tris[p]) for p in frame[:1] + frame[-2:]]))
    assert len(st.verts) == 216 + 100 + 88
    assert gl.stock_left(e, orig_hat, st).verts.tolist() == st.verts.tolist()
    rest = gl.fill_stock(e, st, *_tetra((0, 0, 21))[:3], _tetra((0, 0, 21))[3], None, 'Scale')
    e.write()
    out = gl.save_package(pkg, str(tmp_path / gl.CHAR))
    e2 = gl.Edit.load(out, gl.HAT)
    left = gl.stock_left(e2, orig_hat, st)
    assert left.verts.tolist() == rest.verts.tolist()
    assert left.tri_rows.tolist() == rest.tri_rows.tolist()
    assert sorted(left.point_ids) == sorted(rest.point_ids)
    # вторая вещь берёт из остатка и не задевает первую
    rest2 = gl.fill_stock(e2, left, *_tetra((5, 0, 21))[:3], _tetra((5, 0, 21))[3], None, 'Scale')
    assert not np.isin(rest2.placed_verts, rest.placed_verts).any()
    assert not np.isin(rest2.placed_rows, rest.placed_rows).any()
    assert np.allclose(e2.P[rest.placed_verts], _tetra((0, 0, 21))[0])
    assert np.allclose(e2.P[rest2.placed_verts], _tetra((5, 0, 21))[0])
    assert not np.isin(e2.PM[rest2.placed_verts], e2.PM[rest.placed_verts]).any()


def test_fill_stock_takes_in_stock_order(pkg):
    # сначала забирается то, что стоит в запасе первым (верхнее кольцо раньше перемычек)
    e = gl.Edit.load(pkg, gl.HAT)
    frame = _hat_frame(e)
    ring = np.unique(e.tris[frame[0]])
    st = gl.Stock.of(e, np.concatenate([ring, np.unique(e.tris[frame[-1]])]))
    rest = gl.fill_stock(e, st, *_tetra((0, 0, 21))[:3], _tetra((0, 0, 21))[3], None, 'Scale')
    assert np.isin(rest.placed_verts, ring).all()
    assert np.isin(np.unique(e.tris[frame[-1]]), rest.verts).all()


# --- текстуры и маски ---

def test_read_write_textures(pkg):
    imgs = gl.read_textures(pkg)
    assert set(imgs) == set(gl.TEXTURES)
    assert imgs['Raiden_B_DIFF'].size == (2048, 2048) and imgs['Raiden_B_Norm'].size == (4096, 4096)
    assert imgs['Raiden_B_Pmsk'].mode == 'RGBA'
    assert gl.write_textures(pkg, imgs) == {n: 0 for n in gl.TEXTURES}
    assert pkg.data == pkg._orig
    a = np.asarray(imgs['Raiden_B_DIFF']).copy()
    a[100:108, 200:216, :3] = (255, 0, 0)
    blocks = gl.write_textures(pkg, {'Raiden_B_DIFF': Image.fromarray(a)})
    assert blocks['Raiden_B_DIFF'] >= 8
    assert gl.changed_exports(Package.load(gl.ORIG), pkg) == {'Raiden_B_DIFF'}
    back = np.asarray(gl.read_textures(pkg)['Raiden_B_DIFF'])
    assert (np.abs(back[100:108, 200:216, :3].astype(int) - (255, 0, 0)) < 12).all()
    with pytest.raises(ValueError):
        gl.write_textures(pkg, {'Raiden_B_DIFF': Image.new('RGBA', (1024, 1024))})


def test_texel_mask():
    uv = np.array([[0, 0], [1, 0], [0, 1], [0.5, 0.5]], 'f4')
    m = gl.texel_mask(uv, [[0, 1, 2]], 8)
    assert m.shape == (8, 8) and m.dtype == bool
    assert m[0, 0] and m[7, 0] and m[0, 7] and not m[7, 7]
    assert 30 <= m.sum() <= 44
    tiny = gl.texel_mask(np.array([[0.33, 0.63], [0.34, 0.63], [0.33, 0.64]]), [[0, 1, 2]], 10)
    assert tiny[6, 3] and tiny.sum() == 1
    wrapped = gl.texel_mask(np.array([[1.33, 0.63], [1.34, 0.63], [1.33, 0.64]]), [[0, 1, 2]], 10)
    assert np.array_equal(tiny, wrapped)
    assert not gl.texel_mask(uv, [[3, 3, 3]], 8).any()          # вырожденные строки не красят


def test_save_mask(tmp_path):
    m = np.zeros((16, 16), bool)
    m[2:5, 3:9] = True
    path = gl.save_mask('lib-test', m, str(tmp_path / 'sub'))
    assert path == str(tmp_path / 'sub' / 'lib-test.png')
    back = np.asarray(Image.open(path))
    assert back.dtype == np.uint8 and set(np.unique(back)) == {0, 255}
    assert np.array_equal(back > 0, m)
    assert not os.path.exists(os.path.join(gl.MASKS, 'lib-test.png'))


def test_pool_mask():
    m = np.zeros((8, 8), bool)
    m[3, 5] = True
    assert np.array_equal(np.argwhere(gl.pool_mask(m, 4)), [[1, 2]])
    assert gl.pool_mask(m, 8) is not m and np.array_equal(gl.pool_mask(m, 8), m)


def test_bleed_yields_to_other_islands():
    """Разгон делит щель между островами посередине: от порядка записи вещей ничего не зависит."""
    S = 32
    covered = np.zeros((S, S), bool)
    covered[8:24, 4:8] = True          # свой остров
    covered[8:24, 16:20] = True        # чужой остров, щель — столбцы 8–15
    painted = covered.copy()
    painted[:, 16:] = False
    a = np.zeros((S, S, 2))
    a[painted] = (100, 7)
    filled = gl.bleed(a, painted, covered, 6)
    assert filled[8:24, 8:12].all() and not filled[:, 12:].any()   # до середины щели, не дальше
    assert filled[8:24, 0:4].all()                                     # в другую сторону щели нет — до r
    assert np.allclose(a[filled], (100, 7)) and not a[~filled].any()
    assert not filled[covered & ~painted].any()
    empty = np.zeros((S, S), bool)
    assert gl.bleed(a, empty, covered, 3) is empty


# --- проверки пакета ---

def test_tables_and_changed_exports(pkg, tmp_path):
    assert gl.tables(gl.ORIG) == gl.tables(Package.load(gl.ORIG))
    assert gl.changed_exports(gl.ORIG, gl.ORIG) == set()
    e = gl.Edit.load(pkg, gl.BODY)
    e.P[0] += 1
    e.write()
    out = gl.save_package(pkg, str(tmp_path / gl.CHAR))
    assert gl.changed_exports(gl.ORIG, out) == {gl.BODY}
    assert gl.tables(out) == gl.tables(gl.ORIG)
    assert gl.assert_package_ok(out, gl.ORIG, {gl.BODY}) == {gl.BODY}


def test_assert_package_ok_rejects(pkg, tmp_path):
    eyes = pkg.export('Raiden_B_EyesMouth_Diff')
    pkg.data[eyes.offset + eyes.size - 1] ^= 0xFF
    out = gl.save_package(pkg, str(tmp_path / gl.CHAR))
    with pytest.raises(AssertionError, match='Raiden_B_EyesMouth_Diff'):
        gl.assert_package_ok(out, gl.ORIG, gl.ALLOWED)
    short = tmp_path / 'short.xxx'
    short.write_bytes(_read(gl.ORIG)[:-16])
    with pytest.raises(AssertionError):
        gl.assert_package_ok(str(short), gl.ORIG, gl.ALLOWED)


def test_assert_package_ok_counts(pkg, tmp_path):
    # число треугольников секции — в объекте меша, то есть «разрешённый» объект, но счётчики менять нельзя
    m = read_mesh(pkg, gl.HAT)
    import struct
    at = m.binary_at + 12 + 8          # секция: материал u16, чанк u16, первый индекс u32, треугольников u32
    struct.pack_into('<I', pkg.data, at, m.sections[0].triangles - 1)
    out = gl.save_package(pkg, str(tmp_path / gl.CHAR))
    with pytest.raises(AssertionError, match='счётчики'):
        gl.assert_package_ok(out, gl.ORIG, gl.ALLOWED)


def test_startup_hash_window():
    """Первое окно проверки при запуске — середина первого куска 0x8000: байты 0x2000–0x5ffc сжатого файла."""
    data = _read(gl.ORIG)
    assert gl.startup_checked_ranges(data)[0] == (0x2000, 0x5ffc)
    assert gl.startup_hash_ok(data) and gl.startup_hash_ok(gl.ORIG)
    for at in (0x2000, 0x3a51, 0x5ffb):
        bad = bytearray(data)
        bad[at] ^= 0x01
        assert not gl.startup_hash_ok(bad), hex(at)
    outside = bytearray(data)
    outside[0x1fff] ^= 0x01                 # до первого окна: таблица чанков сюда и попадает при правках
    assert gl.startup_hash_ok(outside)
    assert not gl.startup_hash_ok(data[:-1])


def test_startup_hash_rejects(tmp_path):
    bad = bytearray(_read(gl.ORIG))
    bad[0x3000] ^= 0x01
    path = tmp_path / gl.CHAR
    path.write_bytes(bytes(bad))
    with pytest.raises(AssertionError, match='сверяет при запуске'):
        gl.assert_package_ok(str(path), gl.ORIG)
    with pytest.raises(ValueError, match='сверяет при запуске'):
        gl.pack_item(str(tmp_path / 'menu'), 'raiden-gear-x', 'x', str(path))
    assert not (tmp_path / 'menu').exists()


def _broken(what):
    """Оригинал с одной поломкой меша, которую assert_package_ok не видит (счётчики и раскладка те же)."""
    p = Package.load(gl.ORIG)
    e = gl.Edit.load(p, gl.BODY if what != 'hat_nan' else gl.HAT)
    c0, c1 = e.mesh.chunks[0], e.mesh.chunks[-1]
    if what == 'index':
        e.tris[0, 0] = e.adj[0, 0] = c1.base_vertex      # секция 0, а вершина из чанка 1
    elif what == 'bone':
        v = c0.base_vertex + c0.rigid          # мягкая вершина: первый индекс кости — за картой чанка
        raw = int.from_bytes(bytes(e.SK[v, :5]), 'little') & ~0x3ff | len(c0.bone_map)
        e.SK[v, :5] = np.frombuffer(raw.to_bytes(5, 'little'), 'u1')
        e.SK[v, 5:8] = (255, 0, 0)
    elif what == 'adjacency':
        e.adj[5, 4] = len(e.P)
    elif what in ('nan', 'hat_nan'):
        e.P[3, 1] = np.nan
    e.write()
    if what == 'uv_copy':
        s = e.streams
        n = len(e.P)
        at = s['uv_at'] + n * 8 + 10 * 8      # вторая копия, вершина 10
        p.data[at] ^= 0x01
    return p


@pytest.mark.parametrize('what, text', [('index', 'вне чанка'), ('bone', 'вне карты'), ('adjacency', 'несуществующие'),
                                        ('nan', 'NaN'), ('hat_nan', 'Raiden_B_Hat_sk'), ('uv_copy', 'развёрток')])
def test_structure_errors(what, text):
    errs = gl.structure_errors(_broken(what))
    assert errs and any(text in x for x in errs), errs


def test_structure_ok():
    assert gl.structure_errors(gl.ORIG) == []


def test_recolored_base(tmp_path):
    dst = gl.recolored_base(str(tmp_path / 'r' / gl.CHAR))
    assert os.path.getsize(dst) == os.path.getsize(gl.ORIG)
    assert gl.tables(dst) == gl.tables(gl.ORIG)
    assert gl.changed_exports(gl.ORIG, dst) == {'Raiden_B_DIFF'}
    a = np.asarray(gl.read_textures(Package.load(gl.ORIG), ['Raiden_B_DIFF'])['Raiden_B_DIFF']).astype(int)
    b = np.asarray(gl.read_textures(Package.load(dst), ['Raiden_B_DIFF'])['Raiden_B_DIFF']).astype(int)
    assert np.abs(a[..., :3] - b[..., :3]).mean() > 10
    gl.assert_package_ok(dst, gl.ORIG, {'Raiden_B_DIFF'})


# --- рендер и поза ---

@pytest.fixture(scope='module')
def model():
    return gl.Model(gl.ORIG)


def test_model_shot(model):
    img = model.shot(0.0, (0, 0, 110), 1.5, size=(180, 340), ss=1)
    assert img.size == (180, 340)
    a = np.asarray(img).astype(int)
    assert (np.abs(a - a[0, 0]).sum(-1) > 30).mean() > 0.1
    no_hat = np.asarray(model.shot(0.0, (0, 0, 110), 1.5, size=(180, 340), ss=1, hat=False)).astype(int)
    diff = np.abs(a - no_hat).sum(-1) > 30
    rows = np.where(diff.any(1))[0]
    assert len(rows) and rows.max() < 340 * 0.25            # шляпа — только вверху кадра


def test_hat_on_head(model):
    head = model.bones['Head']
    c = model.HP.mean(0)
    assert np.linalg.norm(c[:2] - head[:2]) < 8 and 0 < c[2] - head[2] < 20


def test_pose(model):
    i = np.argmin(np.linalg.norm(model.P - model.bones['LeftHand'], axis=1))
    down = model.posed(gl.POSES['arms_down'])[0]
    up = model.posed(gl.POSES['arms_up'])[0]
    assert down[i, 2] < model.P[i, 2] - 20 and up[i, 2] > model.P[i, 2] + 20
    shoulder = model.bones['LeftArm']
    bent = model.posed({'LeftForeArm': 90})[0]
    assert np.linalg.norm(bent[i] - shoulder) < np.linalg.norm(model.P[i] - shoulder) - 10
    foot = np.argmin(np.linalg.norm(model.P - model.bones['LeftFoot'], axis=1))
    knee = model.posed({'LeftLeg': 90})[0]
    assert knee[foot, 0] < model.P[foot, 0] - 20 and knee[foot, 2] > model.P[foot, 2] + 20
    P, N, HP, HN = model.posed({'Neck': ((0, 1, 0), 30)})
    assert np.abs(HP - model.HP).max() > 3                    # шляпа идёт за головой
    assert np.allclose(np.linalg.norm(N, axis=1), 1, atol=1e-3)
    with pytest.raises(ValueError):
        model.posed({'Neck': 30})                             # оси по умолчанию у шеи нет
    with pytest.raises(ValueError):
        model.posed({'NoSuchBone': 30})


def test_pose_shot_differs(model):
    a = np.asarray(model.shot(0.0, (0, 0, 110), 1.5, size=(180, 340), ss=1)).astype(int)
    b = np.asarray(model.shot(0.0, (0, 0, 110), 1.5, size=(180, 340), ss=1, pose=gl.POSES['arms_up'])).astype(int)
    assert (np.abs(a - b).sum(-1) > 30).mean() > 0.02


def test_own_hat_follows_body_texture(model):
    """Без своей шляпы она рисуется текущей tex: gear_wraps.Shots подменяет tex на вид relief или p2."""
    tex = model.tex
    try:
        model.tex = Image.new('RGB', tex.size, (0, 255, 0))
        assert model.htex is model.tex
    finally:
        model.tex = tex
    assert model.htex is tex


def test_orig_package_loaded_once():
    assert gl._orig_package() is gl._orig_package(gl.ORIG)
    assert gl._orig_package(os.path.relpath(gl.ORIG)) is gl._orig_package()


def test_sheet(model, tmp_path):
    img = Image.new('RGB', (40, 60), (90, 0, 0))
    path = gl.sheet([(img, 'а'), (img, 'б'), (img, 'в')], 2, str(tmp_path / 's' / 'x.jpg'), 'Лист')
    out = Image.open(path)
    assert out.width == 80 and out.height > 120


# --- пункт меню ---

def test_pack_item(pkg, tmp_path):
    import skinpatch
    e = gl.Edit.load(pkg, gl.BODY)
    e.P[0] += 1
    e.write()
    char = gl.save_package(pkg, str(tmp_path / 'b' / gl.CHAR))
    out = tmp_path / 'menu' / 'raiden-gear-x'
    meta = gl.pack_item(str(out), 'raiden-gear-x', 'Рейден — тест: x', char)
    j = json.loads((out / 'skin.json').read_text(encoding='utf-8'))
    assert j == meta
    assert j['format'] == 1 and j['id'] == 'raiden-gear-x' and j['title'] == 'Рейден — тест: x'
    assert j['hero_id'] == 'Raiden' and j['hero_title'] == 'Рейден'
    assert j['set'] == gl.SET_ID and j['set_title'] == gl.SET_TITLE
    assert j['palette'] == 'raiden-gear-x' and j['palette_title'] == 'Рейден — тест: x'
    p = j['packages'][gl.CHAR]
    assert p['size'] == os.path.getsize(gl.ORIG) and p['patch'] == 'CHAR_Raiden_B.patch'
    import hashlib
    assert p['original_sha256'] == hashlib.sha256(_read(gl.ORIG)).hexdigest()
    assert p['result_sha256'] == hashlib.sha256(_read(char)).hexdigest()
    assert skinpatch.apply_patch(_read(gl.ORIG), (out / p['patch']).read_bytes()) == _read(char)
    assert sorted(os.listdir(out)) == ['CHAR_Raiden_B.patch', 'skin.json']
    meta = gl.pack_item(str(out), 'raiden-gear-x', 'Рейден — тест: x', char, palette='p', palette_title='П')
    assert (meta['palette'], meta['palette_title']) == ('p', 'П')


def test_pack_item_rejects(tmp_path):
    short = tmp_path / gl.CHAR
    short.write_bytes(_read(gl.ORIG)[:-16])
    with pytest.raises(ValueError):
        gl.pack_item(str(tmp_path / 'm'), 'x', 'x', str(short))
    assert not (tmp_path / 'm' / 'skin.json').exists()
