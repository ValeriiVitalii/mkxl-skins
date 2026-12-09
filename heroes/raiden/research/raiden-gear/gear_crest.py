"""Гребень-молния на шляпе (ключ crest), по эскизу gear_sketch.s1_crest: плоская бронзовая молния с фаской
стоит спереди на конусе, у основания — круглый диск, лежащий на поверхности конуса.

Деталь ложится в верхнее кольцо каркаса шляпы (216 вершин, 256 треугольников), кольцо забирается целиком.
Краска — в точки атласа кольца, по «заплаткам»: у кольца восемь островов-полосок шириной 11–15 точек, на
каждую ложится своя часть гребня (грани, фаска, бока, диск) и красится своим цветом, поэтому узость полосок
не мылит рисунок. Диск развёрнут по радиусу вдоль полоски: кольцевая канавка выходит резкой.

Запуск: ../../../../.venv/bin/python gear_crest.py — собирает OUT из оригинала, рисует SHEET; с --metal — ещё
пробу запасного слоя METAL_OUT.
"""
import os
import sys

import numpy as np

import gear_hat as gh
import gear_lib as gl

KEY = 'crest'
OUT = os.path.join(gl.BUILD, 'items', KEY, gl.CHAR)
METAL_OUT = os.path.join(gl.BUILD, 'items', 'crest-metal', gl.CHAR)
SHEET = os.path.join(gl.IMG, 'set1_crest_build.jpg')
SKETCH_BOX = (1320, 95, 1650, 390)              # плитка «5 Гребень-молния» на img/set1_sheet.jpg

# молния: многоугольник s1_crest в точках эскиза (y вниз); «вправо на эскизе» — вправо для зрителя игры спереди,
# то есть к левой руке Рейдена (минус Y)
BOLT_SKETCH_PX = ((436, 30), (466, 30), (452, 60), (472, 60), (432, 112), (444, 72), (424, 72))
BOLT_HEIGHT = 9.0        # см, от острия до верхней кромки
BOLT_THICK = 0.6         # см
BOLT_CHAMFER = 0.15      # см: фаска 45° по обеим граням
BOLT_LEAN_DEG = 8.0      # верх молнии отклонён назад, к вершине конуса
BOLT_TIP_Y = 1.2         # см: остриё правее передней линии (к правой руке), середина молнии почти на линии
BOLT_SINK = 0.35         # см: остриё ниже верхней плоскости диска (у задней грани — глубже на скосе диска)
DISC_Z = 9.5             # см по высоте шляпы: центр диска на передней линии конуса
DISC_RADIUS = 1.8        # см
DISC_HEIGHT = 0.45       # см над касательной плоскостью конуса в центре
DISC_SINK = 0.12         # см: нижняя кромка диска утоплена в конус — щели не видно
DISC_SEGMENTS = 16

# цвета Diff (sRGB): «тёмная бронза» плана; эскиз — BRONZE в gear_sketch
FACE_LOW, FACE_HIGH = (108, 73, 31), (150, 106, 48)    # грани молнии: снизу темнее, к верху светлее
CHAMFER_RGB = (196, 150, 80)                           # фаска ловит свет
SIDE_RGB = (78, 52, 23)                                # бока молнии и диска
DISC_RGB = (138, 97, 43)
GROOVE_RGB = (52, 35, 15)                              # кольцевая канавка на диске, как на эскизе
DISC_RIM_RGB = (190, 145, 76)
GROOVE = (0.52, 0.66)                                  # канавка: доли радиуса
DISC_RIM = 0.88                                        # светлая кромка снаружи этой доли радиуса
NOISE = 5.0                                            # ± единиц: зерно металла
SEED = 5

# куда какая часть ложится: номер острова кольца (крупные первыми) и участок вдоль него
ISLAND_FACE, ISLAND_CHAMFER, ISLAND_DISC, ISLAND_SIDE = 0, 1, 2, 3
SIDE_SPAN_BOLT, SIDE_SPAN_DISC = (0.0, 0.48), (0.52, 1.0)


class Crest:
    """Гребень в осях шляпы. bolt, disc_top, disc_rim, disc_bottom — номера вершин детали; rest — остаток запаса
    после записи (placed_verts, placed_rows), есть после apply."""
    rest = None


def _polygon():
    px = np.array(BOLT_SKETCH_PX, 'f8')
    tip = px[np.argmax(px[:, 1])]
    s = BOLT_HEIGHT / np.ptp(px[:, 1])
    ab = np.stack([(px[:, 0] - tip[0]) * s, (tip[1] - px[:, 1]) * s], 1)
    area = 0.5 * np.sum(ab[:, 0] * np.roll(ab[:, 1], -1) - np.roll(ab[:, 0], -1) * ab[:, 1])
    return ab if area > 0 else ab[::-1]


def _inset(poly, d):
    """Многоугольник против часовой, сдвинутый внутрь на d (стыки — по пересечению сдвинутых рёбер)."""
    out = []
    n = len(poly)
    for i in range(n):
        p0, p1, p2 = poly[i - 1], poly[i], poly[(i + 1) % n]
        n1 = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / np.linalg.norm(p1 - p0)
        n2 = np.array([-(p2 - p1)[1], (p2 - p1)[0]]) / np.linalg.norm(p2 - p1)
        out.append(p1 + d * (n1 + n2) / (1 + n1 @ n2))
    return np.array(out)


def _ear_clip(poly):
    """Треугольники простого многоугольника против часовой."""
    idx = list(range(len(poly)))
    cross = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    out = []
    while len(idx) > 3:
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cross(poly[a], poly[b], poly[c]) <= 1e-12:
                continue
            tri = (poly[a], poly[b], poly[c])
            if any(cross(tri[0], tri[1], poly[j]) >= 0 and cross(tri[1], tri[2], poly[j]) >= 0 and
                   cross(tri[2], tri[0], poly[j]) >= 0 for j in idx if j not in (a, b, c)):
                continue
            out.append((a, b, c))
            idx.pop(k)
            break
        else:
            raise ValueError('многоугольник молнии не режется на треугольники')
    out.append(tuple(idx))
    return np.array(out)


def _orient(pos, tris, normal):
    """Обход треугольников наружу: векторное произведение рёбер — по normal (одна на все или по треугольнику)."""
    tris = np.array(tris, 'i8').reshape(-1, 3)
    p = np.asarray(pos, 'f8')
    f = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    flip = np.sum(f * np.broadcast_to(normal, f.shape), axis=1) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris


def _quads(a, b, along_step, quad_normals, n_edges):
    """Полоса из n_edges четырёхугольников (a[i], a[i+1], b[i+1], b[i]) — у каждого свои вершины;
    along — по порядку четырёхугольников вдоль участка острова, across — 0 у a, 1 у b."""
    pos, nrm, tris, along, across = [], [], [], [], []
    for i in range(n_edges):
        j = (i + 1) % len(a)
        q = [a[i], a[j], b[j], b[i]]
        k = len(pos)
        pos += q
        nrm += [quad_normals[i]] * 4
        lo, hi = i * along_step, (i + 0.85) * along_step
        along += [lo, hi, hi, lo]
        across += [0.0, 0.0, 1.0, 1.0]
        tris += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    pos = np.array(pos)
    return pos, np.array(nrm), _orient(pos, tris, np.repeat(np.array(quad_normals), 2, axis=0)), np.array(along), np.array(across)


def _unit(v):
    v = np.asarray(v, 'f8')
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def shape(orig):
    """Гребень в осях шляпы оригинала: куски с раскладкой по островам верхнего кольца."""
    sh = gh.Shell(orig)
    isl = gh.islands(orig, gh.frame(orig).top_ring)
    D, nd = sh.outer_front(DISC_Z)
    T = D + nd * DISC_HEIGHT
    e1 = np.array([0.0, 1.0, 0.0])
    e2 = np.cross(nd, e1)                       # вверх по склону

    lam = np.radians(BOLT_LEAN_DEG)
    right = np.array([0.0, -1.0, 0.0])          # вправо для зрителя спереди (UE3: левая рука — минус Y)
    up = np.array([-np.sin(lam), 0.0, np.cos(lam)])
    nb = np.array([np.cos(lam), 0.0, np.sin(lam)])
    tip3 = np.array([T[0], BOLT_TIP_Y, T[2] - BOLT_SINK])
    poly = _polygon()
    tip2 = poly[np.argmin(poly[:, 1])]
    inner = _inset(poly, BOLT_CHAMFER)
    to3 = lambda ab, off: tip3 + np.outer(ab[:, 0] - tip2[0], right) + np.outer(ab[:, 1] - tip2[1], up) + off * nb
    half, mid = BOLT_THICK / 2, BOLT_THICK / 2 - BOLT_CHAMFER
    n = len(poly)
    edge_out = []
    for i in range(n):
        d = poly[(i + 1) % n] - poly[i]
        o2 = np.array([d[1], -d[0]]) / np.linalg.norm(d)     # наружу у многоугольника против часовой
        edge_out.append(_unit(o2[0] * right + o2[1] * up))
    groups = []
    # грани: обе стороны — один участок острова; along — по высоте молнии, across — поперёк
    tri2 = _ear_clip(inner)
    lo, hi = inner.min(0), inner.max(0)
    for sign in (1, -1):
        p = to3(inner, sign * half)
        groups.append(gh.Group(p, np.tile(sign * nb, (n, 1)), _orient(p, tri2, sign * nb),
                               (inner[:, 1] - lo[1]) / (hi[1] - lo[1]), (inner[:, 0] - lo[0]) / (hi[0] - lo[0]),
                               ISLAND_FACE))
    # фаски: от кромки (±mid) к грани (±half), нормаль под 45° между гранью и боком
    for k, sign in enumerate((1, -1)):
        a, b = to3(poly, sign * mid), to3(inner, sign * half)
        qn = [_unit(eo + sign * nb) for eo in edge_out]
        pos, nrm, tris, along, across = _quads(a, b, 1.0 / n, qn, n)
        groups.append(gh.Group(pos, nrm, tris, (along + k) / 2, across, ISLAND_CHAMFER))
    # бока молнии
    pos, nrm, tris, along, across = _quads(to3(poly, mid), to3(poly, -mid), 1.0 / n, edge_out, n)
    groups.append(gh.Group(pos, nrm, tris, along, across, ISLAND_SIDE, SIDE_SPAN_BOLT))

    # диск: верх — веер (центр повторён в каждом треугольнике), развёрнут по радиусу вдоль острова
    m = DISC_SEGMENTS
    ang = np.linspace(0, 2 * np.pi, m + 1)
    radial = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
    rim = T + DISC_RADIUS * radial
    pos = np.concatenate([np.tile(T, (m, 1)), rim])
    tris = [(i, m + i, m + i + 1) for i in range(m)]
    mid_ang = (np.arange(m) + 0.5) / m
    groups.append(gh.Group(pos, np.tile(nd, (len(pos), 1)), _orient(pos, tris, nd),
                           np.r_[np.zeros(m), np.ones(m + 1)], np.r_[mid_ang, ang / (2 * np.pi)], ISLAND_DISC))
    # бок диска: от кромки верха вниз до поверхности конуса и ещё на DISC_SINK в неё
    bottom = []
    for p in rim:
        h = sh.first(p, -nd)
        if h is None:
            raise ValueError('под кромкой диска нет конуса')
        bottom.append(h[1] - nd * DISC_SINK)
    bottom = np.array(bottom)
    pos = np.concatenate([rim, bottom])
    tris = [(i, i + 1, m + 2 + i) for i in range(m)] + [(i, m + 2 + i, m + 1 + i) for i in range(m)]
    sn = np.concatenate([radial, radial])
    tn = np.concatenate([sn[[i for i in range(m)]] + sn[[i + 1 for i in range(m)]]] * 2)
    groups.append(gh.Group(pos, sn, _orient(pos, tris, tn), np.r_[ang, ang] / (2 * np.pi),
                           np.r_[np.zeros(m + 1), np.ones(m + 1)], ISLAND_SIDE, SIDE_SPAN_DISC))

    detail, starts = gh.assemble(groups, isl)
    c = Crest()
    c.detail, c.islands, c.groups = detail, isl, groups
    sizes = [len(g.pos) for g in groups]
    rng = lambda i: np.arange(starts[i], starts[i] + sizes[i])
    c.bolt = np.concatenate([rng(i) for i in range(5)])
    c.disc_top = rng(5)
    c.disc_rim = rng(5)[m:]
    c.disc_bottom = rng(6)[m + 1:]
    c.disc_center, c.disc_normal = T, nd
    c.bolt_normal, c.bolt_up = nb, up
    return c


def detail(orig):
    return shape(orig).detail


def apply(edit, orig):
    """Пишет гребень в верхнее кольцо каркаса шляпы edit (orig — шляпа оригинала)."""
    c = shape(orig)
    c.rest = gh.place(edit, orig, KEY, c.detail)
    return c


def _noise(n, seed):
    return np.random.default_rng(seed).uniform(-NOISE, NOISE, (n, 1))


def _paint(rgb, isl):
    """Краска в точки островов кольца; возвращает маску нарисованного."""
    painted = np.zeros(rgb.shape[:2], bool)
    lerp = lambda a, b, t: np.asarray(a, 'f8') + (np.asarray(b, 'f8') - np.asarray(a, 'f8')) * t[:, None]

    def put(i, colors):
        ys, xs = np.nonzero(isl[i].mask)
        rgb[ys, xs] = np.clip(colors + _noise(len(ys), SEED + i), 0, 255)
        painted[ys, xs] = True

    ys, xs, a, c = gh.island_texels(isl[ISLAND_FACE])
    put(ISLAND_FACE, lerp(FACE_LOW, FACE_HIGH, a))
    ys, xs, a, c = gh.island_texels(isl[ISLAND_CHAMFER])
    put(ISLAND_CHAMFER, np.tile(CHAMFER_RGB, (len(ys), 1)).astype('f8'))
    ys, xs, r, c = gh.island_texels(isl[ISLAND_DISC])
    col = np.tile(np.array(DISC_RGB, 'f8'), (len(ys), 1))
    col[(r >= GROOVE[0]) & (r < GROOVE[1])] = GROOVE_RGB
    col[r >= DISC_RIM] = DISC_RIM_RGB
    col[r < GROOVE[0]] = lerp(DISC_RIM_RGB, DISC_RGB, np.clip(r[r < GROOVE[0]] / GROOVE[0] * 1.6, 0, 1))
    put(ISLAND_DISC, col)
    ys, xs, a, c = gh.island_texels(isl[ISLAND_SIDE])
    put(ISLAND_SIDE, np.tile(SIDE_RGB, (len(ys), 1)).astype('f8'))
    return painted


def mask(orig):
    """Точки атласа гребня (острова кольца под краской и разгон краски) — как их пишет build."""
    isl = gh.islands(orig, gh.frame(orig).top_ring)
    painted = np.zeros((gh.ATLAS, gh.ATLAS), bool)
    for i in (ISLAND_FACE, ISLAND_CHAMFER, ISLAND_DISC, ISLAND_SIDE):
        painted |= isl[i].mask
    body = gl.Edit.load(gl.ORIG, gl.BODY)
    return gh.bleed(np.zeros((gh.ATLAS, gh.ATLAS, 1)), painted, ~gh.covered_mask(orig, body))


def build(out, base, metal=False):
    """Пакет base -> out того же размера с гребнем на шляпе. metal=True — проба: под гребнем Pmsk A = 255
    (запасной слой кожи шляпы: ALTERNATE_Metallic 0,9, ALTERNATE_Roughness 0,3; в игре не проверено)."""
    pkg, edit, orig, body = gh.load(base)
    c = apply(edit, orig)
    edit.write()
    m = gh.paint_textures(pkg, orig, body, lambda rgb: _paint(rgb, c.islands), metal_mask=metal)
    gh.save(pkg, out, base, KEY)
    gl.save_mask(KEY, m, os.path.dirname(os.path.abspath(out)))
    d = c.detail
    bolt = d.pos[c.bolt]
    print(f'гребень: вершин {len(d.pos)} из 216, треугольников {len(d.tris)} из 256; молния '
          f'{np.ptp((bolt - bolt.mean(0)) @ c.bolt_up):.1f} см, диск r {DISC_RADIUS} см на высоте шляпы {DISC_Z} см')
    print(f'краска: точек атласа {int(m.sum())}{", Pmsk A = 255 под гребнем" if metal else ""}')
    print(f'сохранено {out}')
    return out


def render_sheet(base, built, path=SHEET):
    views = [('спереди', dict(yaw=0.0)),
             ('спереди крупно', dict(yaw=0.0, center=(14, 0, 217), scale=26.0)),
             ('сбоку (слева)', dict(yaw=np.pi / 2)),
             ('3/4 спереди', dict(yaw=0.7, pitch=0.15)),
             ('сзади', dict(yaw=np.pi)),
             ('снизу спереди', dict(yaw=0.0, pitch=-0.45)),
             ('снизу (тело ниже 190 см убрано)', dict(yaw=0.0, pitch=-np.pi / 2, cut=190.0)),
             ('руки вверх', dict(yaw=0.5, center=(2, 0, 200), scale=7.0, pose=gl.POSES['arms_up']))]
    return gh.views_sheet(base, built, path, 'Гребень-молния (crest): до / после; кадры отражены — как в игре',
                          views, sketch_box=SKETCH_BOX, cols=4)


if __name__ == '__main__':
    built = build(OUT, gl.ORIG)
    print(f'лист: {render_sheet(gl.ORIG, built)}')
    if '--metal' in sys.argv:
        build(METAL_OUT, gl.ORIG, metal=True)
