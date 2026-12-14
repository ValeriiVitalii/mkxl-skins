import os

import numpy as np
import pytest
from PIL import Image

import gear_belt as gb
import gear_lib as gl
import mkx_texture
from mkx_package import Package
from render import unpack_bones, unpack_normals

ATLAS_SECTIONS = (0, 1, 2, 3, 4)     # секции 5–7 берут свои текстуры (глаза, рот)


@pytest.fixture(scope='module')
def orig():
    return gl.Edit.load(gl.ORIG, gl.BODY)


@pytest.fixture(scope='module')
def parts(orig):
    return gb.belt_parts(orig)


@pytest.fixture(scope='module')
def built_path(tmp_path_factory):
    return gb.build(str(tmp_path_factory.mktemp('belt') / gl.CHAR), gl.ORIG)


@pytest.fixture(scope='module')
def built(built_path):
    return gl.Edit.load(built_path, gl.BODY)


@pytest.fixture(scope='module')
def result(orig):
    """То же, что build делает с мешем, но с подробностями: что сдвинуто и куда легли сидэ."""
    e = gl.Edit.load(gl.ORIG, gl.BODY)
    return e, gb.apply(e, orig)


@pytest.fixture(scope='module')
def tex0():
    return gl.read_textures(gl.ORIG)


@pytest.fixture(scope='module')
def tex1(built_path):
    return gl.read_textures(built_path)


def arr(img):
    return np.asarray(img).astype(int)


def mask_of(edit, rows, size):
    uv = edit.UV[edit.tris[np.asarray(rows)], :2].reshape(-1, 2)
    return gl.texel_mask(uv, np.arange(len(uv)).reshape(-1, 3), size)


def pool(m, f):
    h, w = m.shape
    return m.reshape(h // f, f, w // f, f).any((1, 3))


def blocks(m):
    """Точки блоков BC7 4×4, задетых маской."""
    return np.kron(pool(m, 4), np.ones((4, 4), bool))


def dilate(m, r):
    from druza_mesh import dilate as d
    return d(m, r)


def covered(size):
    """Точки атласа под любым треугольником тела (секции 0–4) или шляпы."""
    e = gl.Edit.load(gl.ORIG, gl.BODY)
    h = gl.Edit.load(gl.ORIG, gl.HAT)
    from druza_mesh import raster
    rows = np.concatenate([gl.section_rows(e, i) for i in ATLAS_SECTIONS])
    return raster(e.UV[e.tris[rows], :2], size) | raster(h.UV[h.tris, :2], size)


def others_covered(orig, parts, size):
    """Точки атласа под треугольниками тела (секции 0–4, кроме строк жгута) и шляпы — обе растеризации."""
    from druza_mesh import raster
    h = gl.Edit.load(gl.ORIG, gl.HAT)
    rows = np.concatenate([gl.section_rows(orig, i) for i in ATLAS_SECTIONS])
    rows = np.setdiff1d(rows, np.concatenate([parts.band_rows, parts.knot_rows, parts.tail_rows]))
    return (raster(orig.UV[orig.tris[rows], :2], size) | raster(h.UV[h.tris, :2], size)
            | mask_of(orig, rows, size) | mask_of(h, np.arange(len(h.tris)), size))


def closest_on_tris(p, A, B, C):
    """Ближайшие точки треугольников (A, B, C) [m, 3] к точке p (по Эриксону) -> [m, 3]."""
    ab, ac, ap = B - A, C - A, p - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - B
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - C
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 1e-12, va + vb + vc, 1e-12)
    v, w = vb / den, vc / den
    out = A + ab * v[:, None] + ac * w[:, None]
    cases = [
        ((d1 <= 0) & (d2 <= 0), A),
        ((d3 >= 0) & (d4 <= d3), B),
        ((d6 >= 0) & (d5 <= d6), C),
    ]
    vab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    tab = d1 / np.where(np.abs(d1 - d3) > 1e-12, d1 - d3, 1e-12)
    vac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    tac = d2 / np.where(np.abs(d2 - d6) > 1e-12, d2 - d6, 1e-12)
    vbc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    tbc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-12, (d4 - d3) + (d5 - d6), 1e-12)
    for cond, val in ((vbc, B + (C - B) * tbc[:, None]), (vac, A + ac * tac[:, None]), (vab, A + ab * tab[:, None])):
        out = np.where(cond[:, None], val, out)
    for cond, val in cases[::-1]:
        out = np.where(cond[:, None], val, out)
    return out


def apron_gap(P, apron_tris, pts):
    """Зазор каждой точки до фартука вдоль внешней нормали ближайшего треугольника фартука, см."""
    A, B, C = (P[apron_tris[:, k]].astype('f8') for k in range(3))
    face = -np.cross(B - A, C - A)                 # в буфере игры обход обратный
    ok = np.linalg.norm(face, axis=1) > 1e-9
    A, B, C, face = A[ok], B[ok], C[ok], face[ok]
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    out = []
    for p in np.asarray(pts, 'f8'):
        q = closest_on_tris(p, A, B, C)
        i = int(np.argmin(np.linalg.norm(q - p, axis=1)))
        out.append(float((p - q[i]) @ face[i]))
    return np.array(out)


def fake_other_item(src, dst):
    """Чужая вещь для проверки порядка слоёв: рубаха на плечах +0,5 см наружу и красный квадрат в её атласе."""
    pkg = Package.load(src)
    e = gl.Edit.load(pkg, gl.BODY)
    v = gl.section_verts(e, 0)
    v = v[(e.P[v, 2] > 160) & (np.abs(e.P[v, 1]) > 18)]
    N = unpack_normals(e.T[v]).astype('f8')
    e.P[v] = (e.P[v].astype('f8') + 0.5 * N).astype('f4')
    gl.recompute_frames(e, v)
    e.write()
    img = gl.read_textures(pkg, ['Raiden_B_DIFF'])['Raiden_B_DIFF']
    a = np.asarray(img).copy()
    a[100:164, 1100:1164, :3] = (200, 30, 30)
    gl.write_textures(pkg, {'Raiden_B_DIFF': Image.fromarray(a, 'RGBA')})
    return gl.save_package(pkg, dst)


# --- строение пояса ------------------------------------------------------------------------------------------------

def test_parts(orig, parts):
    rows3 = gl.section_rows(orig, 3)
    for r in (parts.band_rows, parts.knot_rows, parts.tail_rows):
        assert np.isin(r, rows3).all()
    assert len(parts.band) == 187 and len(parts.band_rows) == 300
    assert len(parts.knot) == 34
    assert set(np.intersect1d(parts.band, parts.knot).tolist()) == set()
    # обхват — полоса развёртки во всю длину; концы висят ниже пояса на костях качания
    assert np.ptp(orig.UV[parts.band, 0]) > 0.5 and np.ptp(orig.UV[parts.band, 1]) < 0.05
    assert orig.P[parts.tails, 2].min() < 110 and gl.main_bone(orig, parts.tails).startswith('C_LeftTassleJoint')
    assert gl.main_bone(orig, parts.band) in ('Spine', 'Spine1')


def test_atlas_not_shared(orig, parts):
    """Точки атласа пояса (обхват, узел, концы) не делит никакой другой видимый треугольник тела или шляпы."""
    hat = gl.Edit.load(gl.ORIG, gl.HAT)
    mine = np.concatenate([parts.band_rows, parts.knot_rows, parts.tail_rows])
    rows = np.setdiff1d(np.concatenate([gl.section_rows(orig, i) for i in ATLAS_SECTIONS]), mine)
    rows = rows[~gl.hidden_rows(gl.BODY)[rows]]
    other = mask_of(orig, rows, 2048) | mask_of(hat, np.arange(len(hat.tris)), 2048)
    for r in (parts.band_rows, parts.knot_rows, parts.tail_rows):
        assert (mask_of(orig, r, 2048) & other).sum() == 0


# --- валик -----------------------------------------------------------------------------------------------------------

def test_rope_shift(orig, parts):
    verts, shift = gb.rope_shift(orig, parts)
    assert set(verts.tolist()) <= set(parts.band.tolist())
    size = np.linalg.norm(shift, axis=1)
    assert np.allclose(shift[:, 2], 0)                      # только по горизонтали
    # середина пояса вдали от узла: +1–1,5 см (план)
    knot = orig.P[np.concatenate([parts.knot, parts.tails])].astype('f8')
    far = np.linalg.norm(orig.P[verts, None].astype('f8') - knot[None], axis=-1).min(1) > gb.KNOT_FADE
    assert 1.0 <= size[far].max() <= 1.5
    assert np.percentile(size[far], 75) >= 1.0
    # наружу: по горизонтальной части родной нормали
    N = unpack_normals(orig.T[verts]).astype('f8')
    assert ((shift[size > 0] * N[size > 0]).sum(1) > 0).all()


def test_rope_keeps_welded(orig, parts):
    """Губы пояса сварены с рубахой и фартуком, середина под узлом — с узлом и концами: они не двигаются."""
    verts, shift = gb.rope_shift(orig, parts)
    g = np.unique(np.round(orig.P, 3), axis=0, return_inverse=True)[1].ravel()
    outside = np.setdiff1d(np.arange(len(orig.P)), parts.band)
    welded = np.isin(g[verts], g[outside])
    assert welded.sum() >= 60
    assert np.abs(shift[welded]).max() == 0


def test_only_band_moves(orig, result):
    e, res = result
    moved = np.where((e.P != orig.P).any(1))[0]
    new = np.asarray(res.placed_verts)
    taken = np.asarray(res.taken)
    assert set(moved.tolist()) <= set(parts_band(orig).tolist()) | set(taken.tolist())
    assert set(np.setdiff1d(moved, taken).tolist()) == set(res.moved.tolist())
    assert len(res.moved) >= 100
    assert set(new.tolist()) <= set(taken.tolist())


def parts_band(orig):
    return gb.belt_parts(orig).band


def test_rest_of_mesh_unchanged(orig, result):
    e, res = result
    taken = np.asarray(res.taken)
    keep = np.ones(len(orig.P), bool)
    keep[taken] = False
    keep[res.moved] = False
    keep[res.orphans] = False
    for key in ('P', 'T', 'SK', 'UV', 'PM'):
        assert np.array_equal(getattr(e, key)[keep], getattr(orig, key)[keep]), key
    # у сирот латки меняется первая развёртка и под неё — касательные (test_orphan_frames)
    for key in ('P', 'SK', 'PM'):
        assert np.array_equal(getattr(e, key)[res.orphans], getattr(orig, key)[res.orphans]), key
    assert np.array_equal(e.UV[res.orphans, 2:4], orig.UV[res.orphans, 2:4])
    assert np.array_equal(e.SK[res.moved], orig.SK[res.moved])
    assert np.array_equal(e.UV[res.moved], orig.UV[res.moved])
    rows = np.where((e.tris != orig.tris).any(1))[0]
    assert set(rows.tolist()) <= set(res.stock.tri_rows.tolist())


def test_orphan_frames(orig, result):
    """Касательные и знак бинормали сирот латки пересчитаны под их новую (отражённую) развёртку при прежних нормалях:
    совпадают с tangent_frames по готовому мешу и в основном отличаются от записанных в оригинале."""
    from slots import tangent_frames
    e, res = result
    o = np.asarray(res.orphans)
    assert len(o) > 0
    assert np.array_equal(e.T[o, 3:7], orig.T[o, 3:7])
    t = e.tris[np.isin(e.tris, o).any(1)].astype('i8')
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    fr = tangent_frames(e.P, e.UV[:, :2], t, unpack_normals(orig.T))
    assert np.array_equal(e.T[o][:, [0, 1, 2, 7]], fr[o][:, [0, 1, 2, 7]])

    def tan(T):
        return (T[:, :3].astype('f8') - 127.5) / 127.5

    a, b = tan(e.T[o]), tan(orig.T[o])
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    assert (cos < np.cos(np.radians(5))).sum() + (e.T[o, 7] != orig.T[o, 7]).sum() > len(o) // 2


def test_welded_stay_together(orig, result):
    e, res = result
    keep = np.setdiff1d(np.arange(len(orig.P)), res.taken)
    g = np.unique(np.round(orig.P[keep], 3), axis=0, return_inverse=True)[1].ravel()
    P = e.P[keep].astype('f8')
    for grp in np.unique(g):
        sel = P[g == grp]
        if len(sel) > 1:
            assert np.ptp(sel, axis=0).max() < 1e-4


def test_rope_frames(orig, result):
    e, res = result
    v = res.moved
    N0, N1 = unpack_normals(orig.T[v]).astype('f8'), unpack_normals(e.T[v]).astype('f8')
    assert ((N0 * N1).sum(1) > 0.3).all()
    assert (e.T[v, 3] == 0).all() and np.isin(e.T[v, 7], (0, 255)).all()
    # валик выпуклый: середина пояса смотрит наружу по горизонтали
    horiz = N1[:, :2] / np.maximum(np.linalg.norm(N1[:, :2], axis=1, keepdims=True), 1e-9)
    r = res.shift[np.isin(res.shift_verts, v)][:, :2]
    r = r / np.linalg.norm(r, axis=1, keepdims=True)
    assert np.median((horiz * r).sum(1)) > 0.9


# --- сидэ ------------------------------------------------------------------------------------------------------------

def test_shide_counts(result):
    e, res = result
    assert len(res.placed_verts) == 2 * 2 * 2 * (gb.SHIDE_LINKS + 1)   # 2 полоски × 2 стороны × кромки звеньев
    assert len(res.placed_rows) == 2 * 2 * 2 * gb.SHIDE_LINKS
    assert len(np.unique(res.placed_verts)) == len(res.placed_verts)


def test_shide_shape(orig, result, parts):
    e, res = result
    sh = res.shide
    P = e.P[res.placed_verts].astype('f8')
    assert np.allclose(P, sh.pos, atol=1e-3)
    lip = orig.P[parts.band, 2].min()
    for k in range(2):
        strip = P[sh.strip == k]
        assert 17.5 <= np.ptp(strip[:, 2]) - gb.SHIDE_TUCK <= 18.5     # видно около 18 см, верх — под жгутом
        assert strip[:, 2].max() > lip + 0.5                            # верх уходит под жгут
        assert 2.8 * gb.SHIDE_W >= np.ptp(strip[:, 1]) >= gb.SHIDE_W + 2.0   # зигзаг: звенья сдвинуты вбок
        assert (strip[:, 0] > 10).all()                                 # спереди
    # полоски по обе стороны от середины
    ys = [P[sh.strip == k, 1].mean() for k in range(2)]
    assert min(ys) < -2 and max(ys) > 2
    # каждое звено — полоска шириной SHIDE_W: кромки звеньев горизонтальны
    for k in range(2):
        for f in (True, False):
            sel = np.where((sh.strip == k) & (sh.front == f))[0]
            pts = sh.pos[sel].reshape(-1, 2, 3)
            assert np.allclose(np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1), gb.SHIDE_W, atol=0.15)
            assert np.allclose(pts[:, 1, 2], pts[:, 0, 2], atol=0.3)


def test_shide_on_apron_rows(orig, result):
    """Кромки звеньев лежат на строках вершин фартука (кроме верхней, она над фартуком): между строками фартук
    гнётся костями качания, и точка с усреднёнными весами внутри треугольника ушла бы сквозь него."""
    e, res = result
    sh = res.shide
    av = np.unique(orig.tris[gb.apron_rows(orig)])
    for k in range(2):
        for f in (True, False):
            pts = sh.pos[(sh.strip == k) & (sh.front == f)].reshape(-1, 2, 3)[1:]
            gap = gb.GAP_FRONT if f else gb.GAP_BACK
            for p in pts.reshape(-1, 3):
                d = np.linalg.norm(orig.P[av].astype('f8') - p, axis=1)
                near = orig.P[av[np.argsort(d)[:2]]].astype('f8')
                assert abs(p[2] - near[:, 2].mean()) < gap + 0.3


def test_shide_outside_apron(orig, result):
    e, res = result
    gap = apron_gap(orig.P, orig.tris[gb.apron_rows(orig)], e.P[res.placed_verts])
    assert gap.min() > 0.2
    assert gap.max() < 1.5


def test_shide_double_sided(orig, result):
    e, res = result
    sh = res.shide
    rows = res.placed_rows
    t = e.tris[rows].astype('i8')
    face = -np.cross(e.P[t[:, 1]] - e.P[t[:, 0]], e.P[t[:, 2]] - e.P[t[:, 0]]).astype('f8')
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    out = np.array([1.0, 0, 0])
    front = (face @ out) > 0.5
    back = (face @ out) < -0.5
    assert front.sum() == back.sum() == len(rows) // 2
    # у каждой вершины лицевой стороны есть вершина оборотной на расстоянии толщины бумаги
    F, B = sh.pos[sh.front], sh.pos[~sh.front]
    d = np.linalg.norm(F[:, None] - B[None], axis=-1).min(1)
    assert np.allclose(d, gb.GAP_FRONT - gb.GAP_BACK, atol=0.02)
    N = unpack_normals(e.T[res.placed_verts]).astype('f8')
    assert (N[sh.front, 0] > 0.8).all() and (N[~sh.front, 0] < -0.8).all()


def test_shide_bones(orig, result):
    e, res = result
    bmap = list(e.mesh.chunks[0].bone_map)
    assert (e.chunk_of(res.placed_verts) == 0).all()
    bi, bw = unpack_bones(e.SK[res.placed_verts])
    apron_v = np.unique(orig.tris[gb.apron_rows(orig)])
    abi, abw = unpack_bones(orig.SK[apron_v])
    apron_bones = {bmap[b] for b, w in zip(abi.ravel(), abw.ravel()) if w > 0}
    used = {bmap[b] for b, w in zip(bi.ravel(), bw.ravel()) if w > 0}
    assert used <= apron_bones
    assert any('DragJoint' in e.names[b] for b in used)
    # веса — как у фартука под вершиной (между двумя вершинами строки фартука), до 3/255
    W = np.zeros((len(res.placed_verts), len(e.names)))
    for k in range(4):
        np.add.at(W, (np.arange(len(W)), np.array(bmap)[bi[:, k]]), bw[:, k])
    assert np.abs(W - res.shide.weight_matrix(len(e.names))).max() <= 3 / 255


def test_shide_follows_apron(built_path, orig, result):
    """Фартук поднят костями качания и ноги согнуты: сидэ остаются снаружи фартука (веса как у него)."""
    m = gl.Model(built_path)
    new = result[1].placed_verts
    apron = gb.apron_rows(orig)
    for pose in (gb.SHEET_POSES['apron_up'], gl.POSES['knees']):
        P = m.posed(pose)[0]
        gap = apron_gap(P, orig.tris[apron], P[new])
        assert gap.min() > 0.05, pose


def drawn_rows(edit):
    t = edit.tris
    return np.where(~((t[:, 0] == t[:, 1]) & (t[:, 1] == t[:, 2])))[0]


def ring_blocks(m, f=1):
    """Блоки BC7 (4 × 4 точки уровня), задетые маской, и кольцо соседних блоков вокруг них — на уровне m."""
    b = pool(m, 4)
    p = np.pad(b, 1)
    out = np.zeros_like(b)
    for dy in range(3):
        for dx in range(3):
            out |= p[dy:dy + b.shape[0], dx:dx + b.shape[1]]
    return out


def test_paper_atlas_free(orig, result):
    """Бумага — в своих точках атласа под забранными треугольниками штанов. Ни один рисуемый треугольник тела или
    шляпы не задевает блок BC7 с бумагой и кольцо блоков вокруг."""
    e, res = result
    painted = gb.paper_mask(2048)
    paper = mask_of(e, res.placed_rows, 2048)
    assert paper.sum() > 0 and (paper & ~painted).sum() == 0
    assert (painted & ~mask_of(orig, res.spent_rows, 2048)).sum() == 0
    hat = gl.Edit.load(gl.ORIG, gl.HAT)
    atlas = np.concatenate([gl.section_rows(e, i) for i in ATLAS_SECTIONS])
    rows = np.setdiff1d(np.intersect1d(atlas, drawn_rows(e)), res.placed_rows)
    drawn = mask_of(e, rows, 2048) | mask_of(hat, np.arange(len(hat.tris)), 2048)
    assert not (ring_blocks(painted) & pool(drawn, 4)).any()
    hb, hh = gl.hidden(gl.BODY), gl.hidden(gl.HAT)
    vis = mask_of(orig, atlas[(~hb[orig.tris[atlas]]).any(1)], 2048)
    vis |= mask_of(hat, np.where((~hh[hat.tris]).any(1))[0], 2048)
    # уровни 2048 и 1024: ни блок с бумагой, ни кольцо блоков вокруг не задевают видимых; 512: общих блоков нет.
    # Мельче бумага (20 × 76 точек, до видимых 22 точки) неизбежно делит блоки с соседями
    for size in (2048, 1024):
        f = 2048 // size
        assert not (ring_blocks(pool(painted, f)) & pool(pool(vis, f), 4)).any(), size
    assert not (pool(pool(painted, 4), 4) & pool(pool(vis, 4), 4)).any()


def test_paper_paint(orig, result, tex0, tex1):
    """Бумага чуть светлее и холоднее ткани фартука, серо-голубая кромка, тень на сгибах зигзага."""
    pp = gb.paper_layout()
    d0, d1 = arr(tex0['Raiden_B_DIFF']).astype('f8'), arr(tex1['Raiden_B_DIFF']).astype('f8')
    cloth = np.median(d0[gb.apron_own(2048)][:, :3], axis=0)

    def at(u, v):
        x, y = pp.px(u, v)
        return d1[int(y), int(x), :3]

    W, folds = pp.width, pp.folds
    mids = [(a + b) / 2 for a, b in zip((0.0,) + folds, folds + (pp.length,))]
    core = np.array([at(W / 2, v) for v in mids])
    lum = lambda c: c @ np.array([0.3, 0.59, 0.11])
    assert (lum(core) > lum(cloth) * 1.02).all()                          # светлее ткани
    assert ((core[:, 2] - core[:, 0]) > (cloth[2] - cloth[0]) + 2).all()   # холоднее
    edge = np.array([at(0.5 / pp.du, v) for v in mids] + [at(W - 0.5 / pp.du, v) for v in mids])
    assert (lum(edge) < lum(core).min() * 0.92).all()                     # кромка темнее
    assert ((edge[:, 2] - edge[:, 0]) > (core[:, 2] - core[:, 0]).min()).all()   # и голубее
    for f, m in zip(folds, mids[1:]):
        assert lum(at(W / 2, f + 0.2)) < lum(at(W / 2, m)) * 0.9          # тень под сгибом
    # нормали бумаги ровные
    n = arr(tex1['Raiden_B_Norm'])
    x, y = pp.px(W / 2, mids[1])
    assert np.abs(n[int(2 * y), int(2 * x), :2] - 127.5).max() < 3


# --- латка ---------------------------------------------------------------------------------------------------------

def pos_edges(P, tris):
    """Открытые рёбра по положениям вершин (швы развёртки не считаются краем)."""
    from collections import Counter
    g = np.unique(np.round(P, 3), axis=0, return_inverse=True)[1].ravel()
    c = Counter()
    for a, b, cc in g[tris].tolist():
        if a == b or b == cc or a == cc:
            continue
        for x, y in ((a, b), (b, cc), (cc, a)):
            c[(min(x, y), max(x, y))] += 1
    return {k for k, n in c.items() if n == 1}, g


def test_patch_closes_hole(orig, result):
    """Латка: забранные вершины стянуты к соседним оставшимся — новых открытых краёв у штанов нет, кроме самой
    кромки штанов под поясом (сзади там был подгиб в два слоя, его изнанка ушла)."""
    e, res = result
    assert len(res.patch_rows) >= 40
    sec0 = gl.section_rows(orig, 0)
    before, g = pos_edges(orig.P.astype('f8'), orig.tris[np.intersect1d(sec0, drawn_rows(orig))].astype('i8'))
    rows = np.setdiff1d(np.intersect1d(sec0, drawn_rows(e)), res.placed_rows)
    after, g2 = pos_edges(orig.P.astype('f8'), e.tris[rows].astype('i8'))
    assert np.array_equal(g, g2)
    rim = set(g[res.orphans].tolist())
    assert all(a in rim and b in rim for a, b in after - before)
    assert orig.P[res.orphans, 2].min() > 120.0


def seg_hits(p, q, A, B, C, eps=1e-6):
    """[n, m]: отрезок p→q пересекает внутренность треугольника ABC (Мёллер — Трумбор)."""
    d = (q - p)[:, None]
    e1, e2 = (B - A)[None], (C - A)[None]
    h = np.cross(d, e2)
    a = (e1 * h).sum(-1)
    ok = np.abs(a) > 1e-12
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = p[:, None] - A[None]
    u = f * (s * h).sum(-1)
    qv = np.cross(s, e1)
    v = f * (d * qv).sum(-1)
    t = f * (e2 * qv).sum(-1)
    return ok & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


def test_patch_does_not_pierce_apron(orig, result):
    e, res = result
    P = e.P.astype('f8')
    pt = e.tris[res.patch_rows].astype('i8')
    ap = e.tris[gb.apron_pieces(orig)].astype('i8')
    for tri, other in ((pt, ap), (ap, pt)):
        p = np.concatenate([P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]])
        q = np.concatenate([P[tri[:, 1]], P[tri[:, 2]], P[tri[:, 0]]])
        assert not seg_hits(p, q, P[other[:, 0]], P[other[:, 1]], P[other[:, 2]]).any()


def test_patch_verts_in_pants(orig, result):
    e, res = result
    pv = np.unique(e.tris[res.patch_rows])
    pants = np.setdiff1d(gl.section_verts(orig, 0), np.unique(orig.tris[gb.apron_pieces(orig)]))
    assert np.isin(pv, pants).all()
    for key in ('P', 'SK', 'PM'):
        assert np.array_equal(getattr(e, key)[pv], getattr(orig, key)[pv]), key
    # касательные пересчитаны только у сирот латки (test_orphan_frames)
    kept = np.setdiff1d(pv, res.orphans)
    assert np.array_equal(e.T[kept], orig.T[kept])
    assert (e.chunk_of(pv) == 0).all()
    bi, bw = unpack_bones(e.SK[pv])
    assert (bi[bw > 0] < len(e.mesh.chunks[0].bone_map)).all()
    # грани латки смотрят наружу, как штаны под ними
    t = e.tris[res.patch_rows].astype('i8')
    P = e.P.astype('f8')
    face = -np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    N = unpack_normals(e.T[t.ravel()]).astype('f8').reshape(-1, 3, 3).mean(1)
    assert ((face * N).sum(1) > 0).all()


def test_patch_uv(orig, result):
    """Развёртка латки: сироты (вершины только латки) отражены через нижнее кольцо в ткань штанов — латка не
    задевает бумагу и жгут, берёт ткань штанов или забранного и не тянет текстуру полосами."""
    e, res = result
    assert len(res.orphans) > 0
    sec0 = np.zeros(len(e.tris), bool)
    sec0[gl.section_rows(e, 0)] = True
    live = np.zeros(len(e.tris), bool)
    live[drawn_rows(e)] = True
    live[res.patch_rows] = False
    live[res.placed_rows] = False
    pants = mask_of(orig, np.where(live & sec0)[0], 2048)
    spent = mask_of(orig, res.spent_rows, 2048)
    U = e.UV[:, :2].astype('f8') * 2048
    xy = np.floor(U[res.orphans]).astype(int)
    assert pants[xy[:, 1], xy[:, 0]].mean() > 0.75      # почти все ушли из забранного в ткань штанов
    pm = mask_of(e, res.patch_rows, 2048)
    assert (pm & gb.paper_mask()).sum() == 0
    assert (pm & gb.rope_mask(orig)).sum() == 0
    assert (pm & ~dilate(pants | spent, 1)).sum() == 0
    P = e.P.astype('f8')
    t = e.tris[res.patch_rows].astype('i8')
    a3 = np.linalg.norm(np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]), axis=1) / 2
    du, dv = U[t[:, 1]] - U[t[:, 0]], U[t[:, 2]] - U[t[:, 0]]
    a2 = np.abs(du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]) / 2    # np.cross с 2D-векторами в numpy 2.5 — ошибка
    dens = np.sqrt(a2 / a3)           # точек атласа на см; у ткани штанов около 7
    assert dens.min() > 1.0 and np.median(dens) > 4.0


def test_stock_from_top(orig, result):
    e, res = result
    hid = gl.hidden(gl.BODY)
    taken = np.asarray(res.taken)
    assert hid[taken].all()
    assert len(taken) <= 60                                  # не весь запас (276)
    apron_v = np.unique(orig.tris[gb.apron_rows(orig)])
    assert not np.isin(taken, apron_v).any()
    # взяты самые высокие свободные вершины (мягкие — для полосок с несколькими костями)
    st = gb.belt_stock(orig)
    soft_lo = orig.mesh.chunks[0].base_vertex + orig.mesh.chunks[0].rigid
    soft = st.verts[st.verts >= soft_lo]
    assert orig.P[taken, 2].min() >= orig.P[soft[:len(res.placed_verts)], 2].min() - 0.5
    # все строки запаса, что ссылались на забранные вершины, — новые или вырожденные
    rows = np.where(np.isin(orig.tris, taken).any(1))[0]
    assert np.array_equal(rows, res.spent_rows)
    t = e.tris[rows]
    degenerate = (t[:, 0] == t[:, 1]) & (t[:, 1] == t[:, 2])
    assert (degenerate | np.isin(rows, res.placed_rows) | np.isin(rows, res.patch_rows)).all()
    assert not np.isin(e.tris[res.patch_rows], taken).any()


# --- сборка -----------------------------------------------------------------------------------------------------------

def test_package_ok(built_path):
    changed = gl.assert_package_ok(built_path, gl.ORIG)
    assert changed == {gl.BODY, 'Raiden_B_DIFF', 'Raiden_B_Norm'}


def test_build_matches_apply(result, built):
    e, res = result
    for key in ('P', 'T', 'SK', 'UV', 'PM', 'tris', 'adj'):
        assert np.array_equal(getattr(e, key), getattr(built, key)), key


def test_textures_change_only_under_paint(orig, parts, tex0, tex1):
    rope = gb.rope_mask(orig, 2048)
    assert (rope & ~mask_of(orig, np.concatenate([parts.band_rows, parts.knot_rows, parts.tail_rows]), 2048)).sum() == 0
    mask = gb.belt_mask(orig)
    assert (rope | gb.paper_mask(2048))[~mask].sum() == 0
    for name, size in (('Raiden_B_DIFF', 2048), ('Raiden_B_Norm', 4096)):
        a, b = arr(tex0[name]), arr(tex1[name])
        changed = (a != b).any(-1)
        c, paper = gb.rope_mask(orig, size), gb.paper_mask(size)
        allowed = gb.painted_mask(orig, size)
        # разгон — только в точки, которых не задевает ни один чужой треугольник (свой растр PIL шире краски жгута
        # на кольцо — его разгон заполняет), и не дальше BLEED_PX
        assert not (allowed & ~(c | paper) & others_covered(orig, parts, size)).any(), name
        assert not (allowed & ~dilate(c | paper, gb.BLEED_PX * size // 2048)).any(), name
        assert changed[c].mean() > 0.9, name
        assert changed[paper].mean() > 0.9, name
        assert (changed & ~blocks(allowed)).sum() == 0, name
        assert not (allowed & ~np.kron(mask, np.ones((size // 2048,) * 2, bool))).any(), name
    assert np.array_equal(arr(tex0['Raiden_B_Pmsk']), arr(tex1['Raiden_B_Pmsk']))


def test_bleed_fills_rope_edge(orig, tex0, tex1):
    """Разгон доходит до самого края жгута: каждая пустая точка вплотную к краске жгута закрашена, кроме ничьих —
    точек, соседних и с чужими треугольниками (их gl.bleed отдаёт чужим). В собранном пакете у края нет точек
    цвета основы."""
    for name, size in (('Raiden_B_DIFF', 2048), ('Raiden_B_Norm', 4096)):
        rope, foreign = gb.rope_mask(orig, size), gb._foreign(size)
        edge = dilate(rope, 1) & ~rope & ~foreign & ~dilate(foreign, 1)
        assert edge.sum() > 1000, name
        assert not (edge & ~gb.painted_mask(orig, size)).any(), name
        same = (arr(tex0[name]) == arr(tex1[name])).all(-1)
        assert not (edge & same).any(), (name, int((edge & same).sum()))


def test_rope_is_straw(orig, parts, tex0, tex1):
    d0, d1 = arr(tex0['Raiden_B_DIFF']).astype('f8'), arr(tex1['Raiden_B_DIFF']).astype('f8')
    band = mask_of(orig, parts.band_rows, 2048)
    hat = gb.straw_color(gl.read_textures(gl.ORIG, ['Raiden_B_DIFF'])['Raiden_B_DIFF'])
    rope = d1[band, :3]
    ratio = rope.mean(0) / hat[:3]
    assert (np.abs(ratio - 1) < 0.2).all(), ratio
    assert rope.mean(0)[0] > rope.mean(0)[2] + 10              # солома: жёлтая, не серая и не чёрная
    L = rope @ np.array([0.3, 0.59, 0.11])
    assert L.std() > 6                                          # витки видны
    assert d1[band, 3].std() > 20                               # затенение (A) в канавках
    assert np.abs(d0[band, :3].mean(0) - rope.mean(0)).max() > 25


def test_rope_coils_periodic(orig, parts, tex1):
    """Витки идут с шагом COIL_PITCH вдоль пояса: затенение повторяется через шаг и меняется через полшага."""
    d = arr(tex1['Raiden_B_DIFF']).astype('f8')[..., 3]
    s, h, inside = gb.band_coords(orig, parts, 2048)
    ys, xs = np.nonzero(inside)
    ph = (s[ys, xs] + gb.COIL_SLANT * h[ys, xs]) / gb.COIL_PITCH
    a = d[ys, xs]
    frac = ph % 1
    crest = a[np.abs(frac - 0.5) < 0.1].mean()
    groove = a[(frac < 0.08) | (frac > 0.92)].mean()
    assert crest - groove > 40


def test_rope_normal_relief(orig, parts, tex1):
    n = arr(tex1['Raiden_B_Norm']).astype('f8')
    band = mask_of(orig, parts.band_rows, 4096)
    xy = (n[band, :2] - 127.5) / 127.5
    assert np.linalg.norm(xy, axis=1).mean() > 0.15
    # знак как в родной карте: наклон нормали — минус градиент затенения (тёмное — впадина)
    ao = np.asarray(tex1['Raiden_B_DIFF'].resize((4096, 4096), Image.BILINEAR)).astype('f8')[..., 3]
    gx = np.zeros_like(ao)
    gx[:, 1:-1] = (ao[:, 2:] - ao[:, :-2]) / 2
    inner = band & np.roll(band, 2, 1) & np.roll(band, -2, 1)
    nx = (n[..., 0] - 127.5) / 127.5
    assert np.corrcoef(nx[inner], -gx[inner])[0, 1] > 0.3


def test_mask_file(orig, built_path):
    path = os.path.join(os.path.dirname(built_path), f'{gb.KEY}.png')
    assert os.path.exists(path)
    m = np.asarray(Image.open(path)) > 0
    assert np.array_equal(m, gb.belt_mask(orig))


def test_recolored_base(tmp_path_factory, built_path, built, orig, parts):
    d = tmp_path_factory.mktemp('belt_recolored')
    base = gl.recolored_base(str(d / 'base' / gl.CHAR))
    path = gb.build(str(d / 'out' / gl.CHAR), base)
    gl.assert_package_ok(path, base)
    e = gl.Edit.load(path, gl.BODY)
    for key in ('P', 'T', 'SK', 'UV', 'PM', 'tris', 'adj'):
        assert np.array_equal(getattr(e, key), getattr(built, key)), key
    t0, t1 = gl.read_textures(base), gl.read_textures(path)
    assert np.array_equal(arr(t1['Raiden_B_Norm']), arr(gl.read_textures(built_path)['Raiden_B_Norm']))
    ch = (arr(t0['Raiden_B_DIFF']) != arr(t1['Raiden_B_DIFF'])).any(-1)
    core = gb.rope_mask(orig, 2048) | gb.paper_mask(2048)
    assert ch[core].mean() > 0.9
    # солома берётся со шляпы самой основы
    hat = gb.straw_color(t0['Raiden_B_DIFF'])
    rope = arr(t1['Raiden_B_DIFF'])[mask_of(orig, parts.band_rows, 2048), :3].mean(0)
    assert (np.abs(rope / hat[:3] - 1) < 0.2).all()


def test_any_order_with_other_items(tmp_path_factory):
    d = tmp_path_factory.mktemp('belt_order')
    other = fake_other_item(gl.ORIG, str(d / 'other' / gl.CHAR))
    a = gb.build(str(d / 'a' / gl.CHAR), other)
    belt = gb.build(str(d / 'belt' / gl.CHAR), gl.ORIG)
    b = fake_other_item(belt, str(d / 'b' / gl.CHAR))
    gl.assert_package_ok(a, other)
    pa, pb = Package.load(a), Package.load(b)
    assert gl.changed_exports(pa, pb) <= {'Raiden_B_DIFF', 'Raiden_B_Norm'}
    ea, eb = gl.Edit.load(pa, gl.BODY), gl.Edit.load(pb, gl.BODY)
    assert all(np.array_equal(getattr(ea, k), getattr(eb, k)) for k in ('P', 'T', 'SK', 'UV', 'PM', 'tris', 'adj'))
    # уровни текстур байт в байт от 128 точек на сторону. На мелких уровнях краска обеих вещей попадает в общие
    # блоки BC7, и вторая запись усредняет уже сжатую краску первой (write_blocks, сжатие с потерями)
    for name in ('Raiden_B_DIFF', 'Raiden_B_Norm'):
        for mip in mkx_texture.read_texture(pa, name).mips:
            x = np.frombuffer(pa.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
            y = np.frombuffer(pb.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
            if mip.width >= 128:
                assert np.array_equal(x, y), (name, mip.width)
            else:
                assert (x != y).any(1).sum() <= 4, (name, mip.width)
                dx = (np.asarray(mkx_texture.decode_mip(pa, mip).convert('RGBA'), int)
                      - np.asarray(mkx_texture.decode_mip(pb, mip).convert('RGBA'), int))
                assert np.abs(dx).max() <= 32, (name, mip.width)


def test_twice_raises(tmp_path_factory, built_path):
    d = tmp_path_factory.mktemp('belt_twice')
    with pytest.raises(ValueError, match='пояс'):
        gb.build(str(d / gl.CHAR), built_path)


def test_stock_taken_raises(tmp_path_factory, orig):
    """Запас штанов под фартуком занят другой деталью — понятная ошибка, а не испорченный меш."""
    d = tmp_path_factory.mktemp('belt_stock')
    pkg = Package.load(gl.ORIG)
    e = gl.Edit.load(pkg, gl.BODY)
    st = gb.belt_stock(orig)
    k = len(st.verts) - 10
    pos = np.tile([0.0, 0.0, 120.0], (k, 1))
    gl.fill_stock(e, st, pos, np.tile([1.0, 0, 0], (k, 1)), np.zeros((0, 3)), np.zeros((k, 2)), bones='Spine')
    e.write()
    base = gl.save_package(pkg, str(d / 'base' / gl.CHAR))
    out = str(d / 'out' / gl.CHAR)
    with pytest.raises(ValueError, match='запас'):
        gb.build(out, base)
    assert not os.path.exists(out)
