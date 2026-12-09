"""Три бумажных талисмана-офуда на полях шляпы (ключ ofuda), по эскизу gear_sketch.s1_ofuda: белые полоски
с красными знаками висят из-под полей сзади справа: первый игрок стоит к камере правым боком, слева их закрыла бы
голова.

Деталь ложится в обе перемычки каркаса шляпы (88 + 100 вершин, 232 треугольника), они забираются целиком.
Каждая полоска — два слоя со встречными нормалями на расстоянии THICK: какая бы сторона ни рисовалась и как
бы игра ни отсекала изнанку, видна ближняя бумага. Краска — в два самых широких острова перемычек (29 и 32
точки атласа поперёк): лицевые слои в один, изнаночные в другой, полоски — подряд вдоль острова.

Запуск: ../../../../.venv/bin/python gear_ofuda.py — собирает OUT из оригинала и рисует SHEET.
"""
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

import gear_hat as gh
import gear_lib as gl

KEY = 'ofuda'
OUT = os.path.join(gl.BUILD, 'items', KEY, gl.CHAR)
SHEET = os.path.join(gl.IMG, 'set1_ofuda_build.jpg')
SKETCH_BOX = (1650, 95, 1980, 390)              # плитка «6 Талисманы офуда» на img/set1_sheet.jpg

# середина тройки: от «вперёд» (+X) к правой руке Рейдена (плюс Y) — сзади справа. Ближе к боку, чем 130°:
# с камеры первого игрока бумага повёрнута к ней под 50°, а не 65°, и знаки читаются
AZIMUTH_DEG = 118.0
SPACING = 4.2            # см по дуге между серединами полосок
RADIUS = 24.5            # см от оси шляпы до верхней кромки: под полями, на 2–3 см внутрь от их края
WIDTH = 2.0              # см
LENGTHS = (7.2, 9.0, 7.8)        # см, по эскизу 44 : 56 : 48
TWIST_DEG = (7.0, -4.0, 9.0)     # поворот каждой полоски вокруг вертикали: висят не строем
TILT_DEG = 4.0           # низ отходит наружу
CURL = 0.5               # см: низ бумаги загнут наружу (по квадрату от верха)
THICK = 0.08             # см между слоями
SINK = 0.3               # см: верхняя кромка заведена в поля
SEGMENTS = 5             # звеньев по длине
HOOD_GAP = 0.5           # см: наименьший зазор до капюшона и плеч в позах

PAPER_RGB = (170, 174, 173)      # белая ткань рубахи в атласе основы (медиана груди и живота)
INK_RGB = (150, 30, 28)          # красные знаки, как на эскизе
PAPER_NOISE = 4.0                # ± единиц: волокно бумаги
SEED = 6
# знак — ломаная «7» эскиза в см: (вправо для зрителя, вниз по полоске) от середины ширины и начала знака
MARK = ((-0.3, 0.0), (0.5, 0.3), (-0.1, 1.0))
MARK_WIDTH = 0.3                 # см
MARK_AT = (0.16, 0.40, 0.64)     # доли длины полоски: где начинается каждый знак
MARK_SS = 8                      # сверхвыборка при рисовании знаков

ISLAND_FRONT, ISLAND_BACK = 0, 1  # острова перемычек (крупные первыми): лицевые и изнаночные слои
GAP_PX = 4                        # точек атласа между участками полосок на острове


@dataclass
class Strip:
    front: np.ndarray     # номера вершин детали: лицевой слой (наружу от оси шляпы)
    back: np.ndarray      # изнанка
    rows: np.ndarray      # номер ряда по длине у вершин слоя (0 — верхняя кромка), одинаков для обоих слоёв
    length: float
    span: tuple           # участок острова вдоль, доли


class Ofuda:
    rest = None


def _split(isl, lengths):
    """Участки острова вдоль для полосок — пропорционально длине, с зазором GAP_PX точек."""
    u0, v0, u1, v1 = isl.inner
    total = (u1 - u0) if isl.long_u else (v1 - v0)
    gap = GAP_PX / total
    room = 1.0 - gap * (len(lengths) - 1)
    out, at = [], 0.0
    for L in lengths:
        w = room * L / sum(lengths)
        out.append((at, at + w))
        at += w + gap
    return out


def shape(orig):
    sh = gh.Shell(orig)
    isl = gh.islands(orig, np.concatenate(gh.frame(orig).bridges))
    spans_f, spans_b = _split(isl[ISLAND_FRONT], LENGTHS), _split(isl[ISLAND_BACK], LENGTHS)
    z = np.array([0.0, 0.0, 1.0])
    groups, strips, across_all = [], [], []
    base = 0
    n_rows = SEGMENTS + 1
    for i, (L, tw) in enumerate(zip(LENGTHS, TWIST_DEG)):
        th = np.radians(AZIMUTH_DEG) + (i - 1) * SPACING / RADIUS
        o = np.array([np.cos(th), np.sin(th), 0.0])
        t = np.array([-np.sin(th), np.cos(th), 0.0])
        psi, tau = np.radians(tw), np.radians(TILT_DEG)
        o, t = np.cos(psi) * o + np.sin(psi) * t, -np.sin(psi) * o + np.cos(psi) * t
        down = -np.cos(tau) * z + np.sin(tau) * o
        nflat = np.cos(tau) * o + np.sin(tau) * z
        s = np.linspace(0.0, L, n_rows)
        k = 2 * CURL * s / L ** 2
        nrm = nflat[None] - k[:, None] * down[None]
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        mid = s[:, None] * down + (CURL * (s / L) ** 2)[:, None] * nflat
        cols = np.array([-WIDTH / 2, WIDTH / 2])
        grid = mid[:, None, :] + cols[None, :, None] * t           # [ряд, столбец, 3] без высоты кромки
        # верхняя кромка — на SINK выше нижней поверхности полей под каждой вершиной кромки обоих слоёв
        anchor = np.array([RADIUS * np.cos(th), RADIUS * np.sin(th), 0.0])
        need = []
        for sign in (1, -1):
            for p in grid[0] + anchor + sign * nrm[0] * THICK / 2:
                under = sh.underside(np.arctan2(p[1], p[0]), np.hypot(p[0], p[1]))
                if not np.isfinite(under):
                    raise ValueError(f'над полоской {i} нет полей')
                need.append(under - p[2])
        anchor[2] = max(need) + SINK
        right = np.cross(nflat, z)
        right /= np.linalg.norm(right)
        layers = []
        for sign, island, spans in ((1, ISLAND_FRONT, spans_f), (-1, ISLAND_BACK, spans_b)):
            pos = (grid + anchor + sign * nrm[:, None, :] * THICK / 2).reshape(-1, 3)
            n = np.repeat(sign * nrm, 2, axis=0)
            # поперёк развёртки — вправо для зрителя, который смотрит на этот слой (UE3: право = n × Z)
            across = 0.5 + sign * np.tile(cols, n_rows) * (t @ right) / WIDTH
            along = np.repeat(s / L, 2)
            tris = []
            for r in range(SEGMENTS):
                a, b, c, d = 2 * r, 2 * r + 1, 2 * r + 3, 2 * r + 2
                tris += [(a, b, c), (a, c, d)]
            tris = np.array(tris)
            f = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
            flip = np.sum(f * n[tris[:, 0]], axis=1) < 0
            tris[flip] = tris[flip][:, [0, 2, 1]]
            groups.append(gh.Group(pos, n, tris, along, across, island, spans[i]))
            layers.append(np.arange(base, base + len(pos)))
            across_all.append(across)
            base += len(pos)
        strips.append(Strip(layers[0], layers[1], np.repeat(np.arange(n_rows), 2), L, (spans_f[i], spans_b[i])))
    detail, _ = gh.assemble(groups, isl)
    of = Ofuda()
    of.detail, of.islands, of.groups, of.strips = detail, isl, groups, strips
    of.across = np.concatenate(across_all)
    return of


def detail(orig):
    return shape(orig).detail


def apply(edit, orig):
    """Пишет талисманы в перемычки каркаса шляпы edit (orig — шляпа оригинала)."""
    of = shape(orig)
    of.rest = gh.place(edit, orig, KEY, of.detail)
    return of


def _marks(island, span, length):
    """Покрытие знаками 0..1 точек атласа участка span острова (по сверхвыборке): ys, xs, доля."""
    corners = island.to_uv(np.array([0.0, 1.0]), np.array([0.0, 1.0]), span) * gh.ATLAS
    x0, y0 = np.floor(corners.min(0)).astype(int) - 1
    x1, y1 = np.ceil(corners.max(0)).astype(int) + 1
    W, H = (x1 - x0) * MARK_SS, (y1 - y0) * MARK_SS
    img = Image.new('L', (W, H), 0)
    draw = ImageDraw.Draw(img)
    for at in MARK_AT:
        cm = np.array([(c, at * length + s) for c, s in MARK])            # (вправо от середины, вниз), см
        for poly in gh.stroke_polygons(cm, MARK_WIDTH):
            poly = np.asarray(poly)
            uv = island.to_uv(poly[:, 1] / length, 0.5 + poly[:, 0] / WIDTH, span) * gh.ATLAS
            draw.polygon([((x - x0) * MARK_SS, (y - y0) * MARK_SS) for x, y in uv], fill=255)
    cov = np.asarray(img, 'f8').reshape(y1 - y0, MARK_SS, x1 - x0, MARK_SS).mean((1, 3)) / 255
    ys, xs = np.nonzero(cov > 0)
    return ys + y0, xs + x0, cov[ys, xs]


def _paint(rgb, of):
    painted = np.zeros(rgb.shape[:2], bool)
    rng = np.random.default_rng(SEED)
    for k in (ISLAND_FRONT, ISLAND_BACK):
        ys, xs = np.nonzero(of.islands[k].mask)
        rgb[ys, xs] = np.asarray(PAPER_RGB, 'f8') + rng.uniform(-PAPER_NOISE, PAPER_NOISE, (len(ys), 1))
        painted[ys, xs] = True
    for s in of.strips:
        for k, span in zip((ISLAND_FRONT, ISLAND_BACK), s.span):
            ys, xs, cov = _marks(of.islands[k], span, s.length)
            ok = of.islands[k].mask[ys, xs]
            ys, xs, cov = ys[ok], xs[ok], cov[ok, None]
            rgb[ys, xs] = rgb[ys, xs] * (1 - cov) + np.asarray(INK_RGB, 'f8') * cov
    return painted


def mask(orig):
    """Точки атласа талисманов (острова под краской и разгон краски) — как их пишет build."""
    isl = gh.islands(orig, np.concatenate(gh.frame(orig).bridges))
    painted = isl[ISLAND_FRONT].mask | isl[ISLAND_BACK].mask
    body = gl.Edit.load(gl.ORIG, gl.BODY)
    return gh.bleed(np.zeros((gh.ATLAS, gh.ATLAS, 1)), painted, ~gh.covered_mask(orig, body))


def build(out, base):
    """Пакет base -> out того же размера с талисманами на шляпе."""
    pkg, edit, orig, body = gh.load(base)
    of = apply(edit, orig)
    edit.write()
    m = gh.paint_textures(pkg, orig, body, lambda rgb: _paint(rgb, of))
    gh.save(pkg, out, base, KEY)
    gl.save_mask(KEY, m, os.path.dirname(os.path.abspath(out)))
    d = of.detail
    print(f'талисманы: вершин {len(d.pos)} из 188, треугольников {len(d.tris)} из 232; полоски '
          f'{WIDTH:g} × {", ".join(f"{x:g}" for x in LENGTHS)} см')
    for i, s in enumerate(of.strips):
        n = [int(gl.texel_mask(d.uv0, d.tris[np.isin(d.tris, layer).all(1)], gh.ATLAS).sum()) for layer in (s.front, s.back)]
        print(f'  полоска {i}: точек атласа {n[0]} лицо, {n[1]} изнанка')
    print(f'краска: точек атласа {int(m.sum())}; сохранено {out}')
    return out


def render_sheet(base, built, path=SHEET):
    back_right = -3 * np.pi / 4
    views = [('как с камеры первого игрока', gh.P1_VIEW),
             ('сзади справа крупно', dict(yaw=back_right, center=(-14, 14, 200), scale=24.0)),
             ('сзади справа', dict(yaw=back_right)),
             ('сбоку (справа)', dict(yaw=-np.pi / 2)),
             ('сзади', dict(yaw=np.pi)),
             ('спереди', dict(yaw=0.0)),
             ('снизу (тело ниже 190 см убрано)', dict(yaw=0.0, pitch=-np.pi / 2, cut=190.0)),
             ('руки вверх, сзади справа', dict(yaw=back_right, center=(-2, 0, 200), scale=7.0, pose=gl.POSES['arms_up'])),
             ('руки вниз, сбоку', dict(yaw=-np.pi / 2, center=(-2, 0, 190), scale=7.0, pose=gl.POSES['arms_down']))]
    return gh.views_sheet(base, built, path, 'Талисманы офуда (ofuda): до / после; кадры отражены — как в игре',
                          views, sketch_box=SKETCH_BOX, cols=4)


if __name__ == '__main__':
    built = build(OUT, gl.ORIG)
    print(f'лист: {render_sheet(gl.ORIG, built)}')
