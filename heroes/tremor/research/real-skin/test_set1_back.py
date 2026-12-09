import os

import numpy as np
import pytest

import set1_back as sb
from druza_mesh import _rows, free_rects
from druza_testlib import load_original
from mkx_package import Package
from mkx_skelmesh import read_mesh, read_streams
from slots import MeshEdit, find_slot

BODY = (2, 3, 6, 7)


@pytest.fixture(scope='module')
def orig():
    return MeshEdit.load(load_original())


@pytest.fixture(scope='module')
def pkg():
    return Package.load(sb.BASE)


@pytest.fixture(scope='module')
def edit0(pkg):
    return MeshEdit.load(pkg)


@pytest.fixture(scope='module')
def rect(orig):
    return sb.stone_rect(orig)


@pytest.fixture(scope='module')
def parts(edit0, rect):
    return sb.slabs(edit0, rect)


def surface_x(e, yz):
    """Самая задняя точка тела и ремней (секции 2, 3, 6, 7) на луче вдоль x через (y, z) — независимо от модуля."""
    P = e.P.astype('f8')
    t = P[e.tris[_rows(e, BODY)].astype('i8')]
    t = t[(t[:, :, 0] < 0).all(1)]
    out = []
    for y, z in np.asarray(yz, 'f8'):
        a, b, c = t[:, 0, 1:], t[:, 1, 1:], t[:, 2, 1:]
        v0, v1, p = b - a, c - a, np.array([y, z]) - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        ok = np.abs(den) > 1e-9
        u = np.where(ok, (p[:, 0] * v1[:, 1] - v1[:, 0] * p[:, 1]) / np.where(ok, den, 1), -1)
        w = np.where(ok, (v0[:, 0] * p[:, 1] - p[:, 0] * v0[:, 1]) / np.where(ok, den, 1), -1)
        hit = (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)
        x = t[hit, 0, 0] + u[hit] * (t[hit, 1, 0] - t[hit, 0, 0]) + w[hit] * (t[hit, 2, 0] - t[hit, 0, 0])
        out.append(x.min() if len(x) else np.nan)
    return np.array(out)


def spine_x(e, z):
    """Самая задняя точка тела и ремней у позвоночника (|y| < 6) на высоте z ± 3.5 см."""
    v = np.unique(e.tris[_rows(e, BODY)])
    P = e.P[v].astype('f8')
    return P[(np.abs(P[:, 1]) < 6) & (np.abs(P[:, 2] - z) < 3.5) & (P[:, 0] < 0), 0].min()


def tri_normals(pos, tris):
    pos = pos.astype('f8')
    n = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    return n, np.linalg.norm(n, axis=1)


# --- геометрия щитков ----------------------------------------------------------------------------------------------

def test_four_slabs_of_42_vertices(parts):
    assert len(parts) == 4
    for p in parts:
        assert p.pos.shape == (42, 3) and p.nrm.shape == (42, 3) and p.uv.shape == (42, 2) and p.local.shape == (42, 2)
        assert p.tris.shape == (18, 3) and set(np.unique(p.tris)) == set(range(42))
        # 13 разных положений: 6 вершин площадки, 6 основания и пик
        assert len(np.unique(np.round(p.pos, 4), axis=0)) == 13


def test_outer_points_match_sketch(parts):
    # площадка и пик — как в эскизе ideas_sketch._slab с той же таблицей и тем же зерном; основание — своё
    from ideas_lib import Model
    from ideas_sketch import _slab
    m = Model(sb.BASE)
    for k, (p, row) in enumerate(zip(parts, sb.SLABS)):
        want = np.unique(np.round(_slab(m, *row, k)[0].astype('f8'), 3), axis=0)
        outer = np.vstack([p.top, p.peak[None]])
        got = np.round(outer, 3)
        assert all((np.abs(want - g).max(1) < 2e-3).any() for g in got), k


def test_triangles_not_degenerate_and_outward(parts):
    for p in parts:
        n, area = tri_normals(p.pos, p.tris)
        assert (area > 0.1).all()
        # обход «наружу»: нормаль по обходу совпадает с нормалью грани
        assert (np.sum(n / area[:, None] * p.nrm[p.tris[:, 0]], axis=1) > 0.9).all()
        # и смотрит от тела: от точки в 3 см перед серединой щитка
        inner = p.center + np.array([3.0, 0, 0])
        mid = p.pos[p.tris].mean(1)
        assert (np.sum(n * (mid - inner), axis=1) > 0).all()
        assert np.allclose(np.linalg.norm(p.nrm, axis=1), 1, atol=1e-5)


def test_faces_consistently_oriented(parts):
    for p in parts:
        key = [tuple(v) for v in np.round(p.pos, 4).tolist()]
        edges = [key[i] + key[j] for a, b in ((0, 1), (1, 2), (2, 0)) for i, j in zip(p.tris[:, a], p.tris[:, b])]
        assert len(edges) == len(set(edges))


def test_slabs_overlap_like_tiles(edit0, parts):
    # низ верхнего щитка ниже верха следующего и висит над ним снаружи (черепица)
    for a, b in zip(parts, parts[1:]):
        assert a.top[[3, 4], 2].max() < b.top[[0, 1], 2].min() - 1.0
        assert a.top[[3, 4], 0].max() < b.top[[0, 1], 0].min() - 0.3
    raise_ = lambda pts: np.array([spine_x(edit0, z) for z in pts[:, 2]]) - pts[:, 0]
    for p in parts:      # низ щитка приподнят над спиной сильнее верха
        assert raise_(p.top[[3, 4]]).mean() > raise_(p.top[[0, 1]]).mean() + 0.5


def test_base_sunk_peak_raised(edit0, parts):
    s = np.linspace(0, 1, 11)[:, None]
    for p, (_, _, _, _, thick) in zip(parts, sb.SLABS):
        # весь контур основания (не только углы) утоплен в тело не меньше чем на SINK: иначе над ложбиной
        # позвоночника под кромкой осталась бы щель
        edge = np.concatenate([p.base[i] * (1 - s) + p.base[(i + 1) % 6] * s for i in range(6)])
        surf = surface_x(edit0, edge[:, 1:])
        assert not np.isnan(surf).any()
        assert (edge[:, 0] - surf >= sb.SINK - 0.02).all()
        assert (p.base[:, 0] - surface_x(edit0, p.base[:, 1:]) <= sb.SINK + 3.0).all()
        top_surf = surface_x(edit0, p.top[:, 1:])
        assert (top_surf - p.top[:, 0] > 0.8).all()                               # площадка снаружи тела
        lift = spine_x(edit0, p.peak[2]) - p.peak[0]
        assert thick <= lift <= thick + 1.5                                       # пик выступает на толщину


def test_symmetric_within_jitter(parts):
    for p in parts:
        u = np.unique(np.round(p.pos.astype('f8'), 4), axis=0)
        mirror = u * [1, -1, 1]
        d = np.linalg.norm(mirror[:, None] - u[None], axis=-1).min(1)
        assert d.max() < 1.5


def test_deterministic(edit0, rect, parts):
    again = sb.slabs(edit0, rect)
    for a, b in zip(parts, again):
        assert np.array_equal(a.pos, b.pos) and np.array_equal(a.uv, b.uv)


def test_top_slab_below_hood(edit0, parts):
    # верх первого щитка опущен под нижний край капюшона: ткань лежит на коже, места под ней нет
    P = edit0.P.astype('f8')
    cloth = np.unique(edit0.tris[_rows(edit0, (1,))])
    top = parts[0]
    w = np.abs(top.pos[:, 1]).max() + 1.0
    hood = cloth[(P[cloth, 0] < -5) & (P[cloth, 2] > 150) & (np.abs(P[cloth, 1]) < w)]
    assert len(hood) > 20
    assert top.pos[:, 2].max() <= P[hood, 2].min() - sb.HOOD_GAP


def test_inside_mesh_bounds(edit0, parts):
    lo, hi = sb.mesh_bounds(edit0)
    for p in parts:
        assert (p.pos > lo + 0.3).all() and (p.pos < hi - 0.3).all()


def test_bend_directions(orig):
    # X — вперёд, Z — вверх: в наклоне вперёд шея уходит вперёд и вниз, в прогибе назад — назад
    neck = orig.names.index('Neck')
    _, T0, _, T1 = sb.skeleton_pose(orig, *sb.POSES['вперёд'])
    assert T1[neck, 0] > T0[neck, 0] + 10 and T1[neck, 2] < T0[neck, 2]
    _, T0, _, T1 = sb.skeleton_pose(orig, *sb.POSES['назад'])
    assert T1[neck, 0] < T0[neck, 0] - 5
    for label, axis, deg in sb.BEND_SHOTS:
        if label.startswith('наклон вперёд'):
            assert (axis, deg) == sb.POSES['вперёд']


def test_bones_follow_skin(orig):
    # каждый щиток на той кости секции 0, которая лучше всех повторяет движение кожи под ним в наклонах
    ch = orig.mesh.chunks[0]
    for row, bone in zip(sb.SLABS, sb.SLAB_BONES):
        assert orig.names.index(bone) in ch.bone_map
        err = {b: sb.follow_error(orig, row, b) for b in ('Spine3', 'Spine1', 'Spine', 'Hips')}
        assert min(err, key=err.get) == bone, err
        assert err[bone] < 1.5


# --- развёртка -----------------------------------------------------------------------------------------------------

def test_stone_rect_is_druza_slab(orig, rect):
    assert rect == free_rects(orig, find_slot(orig, 1))[0]
    x0, y0, x1, y1 = [round(c * 2048) for c in rect]
    assert x1 - x0 >= 200 and y1 - y0 >= 200


def test_uv_inside_stone_rect(parts, rect):
    m = sb.UV_MARGIN_PX / 2048
    for p in parts:
        assert (p.uv[:, 0] >= rect[0] + m).all() and (p.uv[:, 0] <= rect[2] - m).all()
        assert (p.uv[:, 1] >= rect[1] + m).all() and (p.uv[:, 1] <= rect[3] - m).all()
        assert (p.local >= 0).all() and (p.local <= 1).all()


def test_uv_density_and_no_flat_triangles(parts):
    # камень мельче, чем на плите «Друзы» (7 точек на см): на щитке длиной 17 см должно читаться несколько
    # ячеек, как в эскизе. Площадка — одна проекция на плоскость щитка, поэтому на наклонных гранях плотность
    # чуть ниже; считается по площади треугольника в плоскости его грани
    assert sb.UV_PX_PER_CM >= 11
    for p in parts:
        n, _ = tri_normals(p.pos, p.tris)
        area3 = np.abs(np.sum(n * p.nrm[p.tris[:, 0]], axis=1))
        uv = p.uv.astype('f8') * 2048
        d1, d2 = uv[p.tris[:, 1]] - uv[p.tris[:, 0]], uv[p.tris[:, 2]] - uv[p.tris[:, 0]]
        area2 = np.abs(d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1])
        assert (area2 > 1.0).all()
        density = np.sqrt(area2 / area3)
        # сверху допуск 1%: скос сложен по настоящим расстояниям, а неплоский четырёхугольник в плоскости
        # грани чуть меньше себя
        assert (density <= sb.UV_PX_PER_CM * 1.01).all() and (density >= sb.UV_PX_PER_CM * 0.9).all()


def test_stone_continuous_over_top(parts):
    # у всех копий вершины площадки и пика одна точка развёртки: трещины камня не рвутся на рёбрах площадки
    # и на верхних кромках скосов
    for p in parts:
        outer = np.vstack([p.top, p.peak[None]])
        for q in outer:
            same = np.linalg.norm(p.pos - q, axis=1) < 1e-6
            assert same.sum() >= 3
            assert np.ptp(p.uv[same], axis=0).max() < 1e-9


def test_slabs_take_different_stone(parts):
    # у каждого щитка свой участок камня, чтобы рисунок не повторялся
    centers = np.array([p.uv.mean(0) for p in parts]) * 2048
    d = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
    assert d[np.triu_indices(4, 1)].min() > 30


# --- запись в свободные вершины слотов -----------------------------------------------------------------------------

@pytest.fixture(scope='module')
def applied(pkg, orig):
    edit = MeshEdit.load(pkg)
    return edit, sb.apply(edit, orig)


@pytest.fixture(scope='module')
def edit(applied):
    return applied[0]


@pytest.fixture(scope='module')
def back(applied):
    return applied[1]


def free_verts(e0, orig):
    live = e0.tris[np.ptp(e0.tris, axis=1) > 0]
    slot = np.concatenate([find_slot(orig, s).verts for s in (-1, 1)])
    return np.setdiff1d(slot, live.ravel())


def changed_verts(a, b):
    diff = (a.P != b.P).any(1) | (a.T != b.T).any(1) | (a.SK != b.SK).any(1) | (a.UV != b.UV).any(1) | (a.PM != b.PM)
    return np.where(diff)[0]


def mine(back):
    return np.concatenate(back.verts), np.concatenate(back.rows)


def test_only_free_slot_vertices_change(edit0, edit, back, orig):
    free = free_verts(edit0, orig)
    assert len(free) == 168
    v, _ = mine(back)
    assert len(v) == len(np.unique(v)) == 168
    assert np.array_equal(np.sort(v), free)
    assert np.array_equal(changed_verts(edit0, edit), free)


def test_only_degenerate_slot_rows_change(edit0, edit, back, orig):
    _, rows = mine(back)
    assert len(rows) == len(np.unique(rows)) == 72
    slot_rows = np.concatenate([find_slot(orig, s).tri_rows for s in (-1, 1)])
    assert np.isin(rows, slot_rows).all()
    assert (np.ptp(edit0.tris[rows], axis=1) == 0).all()          # были вырожденными
    keep = np.setdiff1d(np.arange(len(edit0.tris)), rows)
    assert np.array_equal(edit.tris[keep], edit0.tris[keep]) and np.array_equal(edit.adj[keep], edit0.adj[keep])
    degenerate = lambda e: int((np.ptp(e.tris, axis=1) == 0).sum())
    assert degenerate(edit0) - degenerate(edit) == 72


def test_druza_untouched(edit0, edit, orig):
    for s in (-1, 1):
        v = find_slot(orig, s).verts[:544]
        for a, b in ((edit.P, edit0.P), (edit.T, edit0.T), (edit.SK, edit0.SK), (edit.UV, edit0.UV), (edit.PM, edit0.PM)):
            assert np.array_equal(a[v], b[v])


def test_written_geometry_is_slabs(edit, back):
    for p, v, r in zip(back.slabs, back.verts, back.rows):
        assert np.allclose(edit.P[v], p.pos, atol=1e-4)
        assert np.allclose(edit.UV[v, :2], p.uv, atol=1e-6)
        # в буфере обход обратный: нормаль по обходу смотрит внутрь
        P = edit.P.astype('f8')
        t = edit.tris[r].astype('i8')
        face = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
        assert (np.sum(face * p.nrm[p.tris[:, 0]], axis=1) < 0).all()
        assert np.array_equal(np.sort(np.unique(t)), np.sort(v))


def test_one_bone_weight(edit, back):
    from render import unpack_bones
    bmap = edit.mesh.chunks[0].bone_map
    idx, w = unpack_bones(edit.SK)
    for v, bone in zip(back.verts, sb.SLAB_BONES):
        assert np.allclose(w[v], [1, 0, 0, 0])
        assert {edit.names[bmap[i]] for i in idx[v, 0]} == {bone}
    assert back.bones == list(sb.SLAB_BONES)


def test_point_ids(edit, back):
    v, _ = mine(back)
    outside = np.setdiff1d(np.arange(len(edit.PM)), v)
    assert not np.isin(edit.PM[v], edit.PM[outside]).any()
    for side in (-1, 1):
        vs = np.concatenate([x for x, s in zip(back.verts, sb.SLAB_SIDES) if s == side])
        g = np.unique(np.round(edit.P[vs].astype('f8'), 4), axis=0, return_inverse=True)[1].ravel()
        assert g.max() + 1 == 26
        ids = edit.PM[vs]
        for k in range(g.max() + 1):
            assert len(np.unique(ids[g == k])) == 1
        assert len(np.unique(ids)) == 26


def test_slabs_in_their_side_slots(back, orig):
    for v, side in zip(back.verts, sb.SLAB_SIDES):
        assert np.isin(v, find_slot(orig, side).verts[544:]).all()


def test_adjacency_open_edges(edit, back):
    from slots import _own_adjacency
    v, rows = mine(back)
    assert np.array_equal(edit.adj[rows], _own_adjacency(edit.tris[rows]))
    rest = np.setdiff1d(np.arange(len(edit.tris)), rows)
    assert not np.isin(edit.adj[rest], v).any()


def test_tangents_game_format(edit, back):
    from slots import tangent_frames
    for p, v in zip(back.slabs, back.verts):
        n = (edit.T[v, 4:7].astype('f8') - 127.5) / 127.5
        assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=0.02)
        # нормаль в 8 битах: после нормировки — та же нормаль грани с точностью до полуградуса
        assert (np.sum(n / np.linalg.norm(n, axis=1, keepdims=True) * p.nrm, axis=1) > 0.9995).all()
        t = (edit.T[v, :3].astype('f8') - 127.5) / 127.5
        assert np.abs(np.sum(t * n, axis=1)).max() < 0.05
        ref = tangent_frames(p.pos, p.uv, p.tris, p.nrm)
        assert np.array_equal(edit.T[v], ref)
        assert set(np.unique(edit.T[v, 7])) <= {0, 255}


def test_uv1_in_slot_range(edit, back, orig):
    for v, side, p in zip(back.verts, sb.SLAB_SIDES, back.slabs):
        slot = find_slot(orig, side)
        assert np.allclose(edit.UV[v, 2:4], slot.uv1_lo + p.local * (slot.uv1_hi - slot.uv1_lo), atol=1e-6)


def test_stone_texels_only_druza(edit, back):
    # в атласе щитки делят точки только с плитой «Друзы» (тот же камень); чужих треугольников там нет
    from druza_mesh import ATLAS_SECTIONS, raster
    v, rows = mine(back)
    mask = raster(np.concatenate([p.uv[p.tris] for p in back.slabs]), 2048)
    assert mask.sum() > 20000
    t = edit.tris[_rows(edit, ATLAS_SECTIONS)]
    live = t[(np.ptp(t, axis=1) > 0) & ~np.isin(t, v).any(1)]
    slot_verts = np.concatenate([find_slot(MeshEdit.load(load_original()), s).verts[:544] for s in (-1, 1)])
    others = live[~np.isin(live, slot_verts).all(1)]
    from druza_mesh import erode
    assert not (mask & erode(raster(edit.UV[others, :2], 2048), 1)).any()


# --- сборка пакета -------------------------------------------------------------------------------------------------

PALETTE = os.path.join(sb.HERE, 'build', 'druza-skins', 'tremor-blood-crystal-set1', 'belt', 'CHAR_Tremor_A.xxx')
MESH = ('Tremor_A', 'SkeletalMesh')


@pytest.fixture(scope='module')
def built_path(tmp_path_factory):
    return sb.build(str(tmp_path_factory.mktemp('back') / 'pkg' / 'CHAR_Tremor_A.xxx'), sb.BASE)


@pytest.fixture(scope='module')
def built(built_path):
    return Package.load(built_path)


def only_mesh_changed(base, built):
    assert len(base.data) == len(built.data)
    assert [(e.name, e.offset, e.size) for e in base.exports] == [(e.name, e.offset, e.size) for e in built.exports]
    keep = np.ones(len(base.data), bool)
    for e in base.exports:
        if (e.name, e.class_name) == MESH:
            keep[e.offset:e.offset + e.size] = False
    a, b = np.frombuffer(base.data, 'u1'), np.frombuffer(built.data, 'u1')
    assert np.array_equal(a[keep], b[keep])          # текстуры тоже не меняются: камень уже в атласе


def test_file_size(built_path):
    assert os.path.getsize(built_path) == os.path.getsize(sb.BASE) == 57606144


def test_only_mesh_changes(pkg, built):
    only_mesh_changed(pkg, built)


def test_mesh_counts_unchanged(pkg, built):
    m0, m1 = read_mesh(pkg, 'Tremor_A'), read_mesh(built, 'Tremor_A')
    assert [(s.material, s.chunk, s.base_index, s.triangles) for s in m0.sections] == \
           [(s.material, s.chunk, s.base_index, s.triangles) for s in m1.sections]
    assert [(c.base_vertex, c.rigid, c.soft, list(c.bone_map)) for c in m0.chunks] == \
           [(c.base_vertex, c.rigid, c.soft, list(c.bone_map)) for c in m1.chunks]
    assert len(m0.indices) == len(m1.indices)
    s0, s1 = read_streams(pkg, m0), read_streams(built, m1)
    assert s0['count'] == s1['count'] == 23362 and s0['adjacency_count'] == s1['adjacency_count']
    assert np.array_equal(np.asarray(s0['tail']), np.asarray(s1['tail']))


def test_mesh_bytes_only_free_slots(pkg, built, back):
    # внутри меша меняются только записи своих вершин (позиции, касательные, веса, обе копии UV, номера точек)
    # и своих строк (индексы и соседство)
    m = read_mesh(pkg, 'Tremor_A')
    s = read_streams(pkg, m)
    e = next(x for x in pkg.exports if (x.name, x.class_name) == MESH)
    a = np.frombuffer(pkg.data, 'u1')[e.offset:e.offset + e.size]
    b = np.frombuffer(built.data, 'u1')[e.offset:e.offset + e.size]
    ok = np.zeros(e.size, bool)
    v, rows = mine(back)
    n = s['count']
    spans = [(s['positions_at'], 12, v), (s['tangents_at'], 8, v), (s['skin_at'], 8, v), (s['uv_at'], 8, v),
             (s['uv_at'] + 8 * n, 8, v), (s['point_map_at'], 2, v), (m.index_at, 6, rows), (s['adjacency_at'], 24, rows)]
    for at, size, items in spans:
        for i in items:
            ok[at + size * i - e.offset:at + size * (i + 1) - e.offset] = True
    diff = a != b
    assert diff.sum() > 3000
    assert not (diff & ~ok).any()


def test_built_reads_back(built, edit):
    e1 = MeshEdit.load(built)
    for a, b in ((e1.P, edit.P), (e1.T, edit.T), (e1.SK, edit.SK), (e1.PM, edit.PM), (e1.tris, edit.tris), (e1.adj, edit.adj)):
        assert np.array_equal(a, b)
    assert np.allclose(e1.UV, edit.UV, atol=1e-3)                   # UV в файле — половинная точность


@pytest.fixture(scope='module')
def on_palette(tmp_path_factory):
    return sb.build(str(tmp_path_factory.mktemp('back-palette') / 'CHAR_Tremor_A.xxx'), PALETTE)


def test_on_palette_changes_only_mesh(on_palette):
    assert os.path.getsize(on_palette) == 57606144
    only_mesh_changed(Package.load(PALETTE), Package.load(on_palette))


def test_on_palette_same_slabs(on_palette, built, back):
    a, b = MeshEdit.load(Package.load(on_palette)), MeshEdit.load(built)
    v, rows = mine(back)
    for x, y in ((a.P, b.P), (a.T, b.T), (a.SK, b.SK), (a.UV, b.UV), (a.PM, b.PM)):
        assert np.array_equal(x[v], y[v])
    assert np.array_equal(a.tris[rows], b.tris[rows]) and np.array_equal(a.adj[rows], b.adj[rows])


def test_on_palette_takes_its_stone(on_palette, built, back):
    # щитки смотрят в камень плиты «Друзы» самого пакета, поэтому на расцветке камень её (с прожилками)
    import mkx_texture
    from druza_mesh import raster
    mask = raster(np.concatenate([p.uv[p.tris] for p in back.slabs]), 2048)

    def diff(pkg):
        t = mkx_texture.read_texture(pkg, 'Tremor_A1_Diff')
        return np.asarray(mkx_texture.decode_mip(pkg, t.mips[0]).convert('RGB'), int)[mask]
    assert np.abs(diff(Package.load(on_palette)) - diff(built)).mean() > 8
