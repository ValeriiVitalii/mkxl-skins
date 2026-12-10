"""Три бумажных талисмана-офуда на полях шляпы (ключ ofuda), по эскизу gear_sketch.s1_ofuda: белые полоски
с красными знаками висят из-под полей сзади справа: первый игрок стоит к камере правым боком, слева их закрыла бы
голова.

Деталь ложится в обе перемычки каркаса шляпы (88 + 100 вершин, 232 треугольника), они забираются целиком.
Каждая полоска — два слоя со встречными нормалями на расстоянии THICK: какая бы сторона ни рисовалась и как
бы игра ни отсекала изнанку, видна ближняя бумага. Краска — в два самых широких острова перемычек (29 и 32
точки атласа поперёк): лицевые слои в один, изнаночные в другой, полоски — подряд вдоль острова.

Талисманы опалены (решение пользователя 10.12, вместе с опалённой шляпой gear_scorch): низ каждой полоски обуглен
по рваной границе с подпалиной выше, средняя сгорела короче — с рваным концом геометрией (зубцы), на бумаге две
подпалины. Уголь и подпалина — цвета шляпы (gear_scorch.BURNT_RGB, SINGE_RGB).

Форма и краска — функции с параметрами (радиус, длины, опалены или нет, острова и их атлас): ими же собраны белые
талисманы на шляпе Повелителя бурь (gear_ofuda3).

Запуск: ../../../../.venv/bin/python gear_ofuda.py — собирает OUT из оригинала и рисует SHEET.
"""
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

import gear_hat as gh
import gear_lib as gl
import gear_scorch as gs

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
WHOLE_LENGTHS = (7.2, 9.0, 7.8)  # см, по эскизу 44 : 56 : 48 — несгоревшие
LENGTHS = (7.2, 6.3, 7.8)        # см: средняя сгорела — до самого длинного зубца
SHORT = 1                        # полоска со сгоревшим концом
# зубцы сгоревшего конца: (поперёк, доля ширины от края c = −WIDTH/2; насколько короче LENGTHS, см)
TEETH = ((0.0, 0.2), (0.22, 0.75), (0.47, 0.0), (0.7, 0.6), (1.0, 0.3))
TOOTH_ROOT = 0.4                 # см: ряд, от которого растут зубцы, — на столько выше самого короткого зубца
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

# обугленный низ: тёмная полоса от края, см (у полосок разная), рваная граница ± CHAR_JAG, выше — подпалина
CHAR_DEPTH = (0.85, 1.2, 1.0)
CHAR_JAG = 0.2                   # см
CHAR_SOFT = 0.08                 # см: полуширина перехода угля в подпалину
SINGE_BAND = 1.1                 # см: подпалина выше угля, сходит на нет
SINGE_SHARE = 0.85               # подпалина не закрывает бумагу полностью
# подпалины на бумаге: (полоска; см от верха; см поперёк от середины, как Strip.c; радиус, см). Первая — на втором
# знаке (с обеих сторон бумаги): знак под ней темнеет
SPOTS = ((0, 3.5, 0.05, 0.6), (2, 4.5, -0.25, 0.42))
SPOT_CORE = 0.4                 # доля радиуса: уголь в середине подпалины
SPOT_JAG = 0.3                   # доля радиуса: рваный край

ISLAND_FRONT, ISLAND_BACK = 0, 1  # острова перемычек (крупные первыми): лицевые и изнаночные слои
GAP_PX = 4                        # точек атласа между участками полосок на острове


@dataclass
class Strip:
    front: np.ndarray     # номера вершин детали: лицевой слой (наружу от оси шляпы)
    back: np.ndarray      # изнанка
    rows: np.ndarray      # номер ряда по длине у вершин слоя (0 — верхняя кромка), одинаков для обоих слоёв
    length: float         # см: до самой нижней точки
    span: tuple           # участок острова вдоль, доли
    s: np.ndarray         # см от верхней кромки у вершин слоя
    c: np.ndarray         # см поперёк от середины по касательной полоски, у вершин слоя; одно место бумаги — одно c
                          # с обеих сторон
    edge: tuple           # нижний край: (c, s) — точки ломаной слева направо
    cdir: tuple           # across = 0.5 + cdir · c / WIDTH у лица и изнанки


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


def outline(i, lengths=LENGTHS, short=SHORT):
    """Ряды вершин полоски i сверху вниз: [(s, c)] — см от верхней кромки и поперёк от середины (c растёт по
    касательной t полоски). У сгоревшей полоски (short; None — сгоревшей нет) последние два ряда — корень зубцов
    и их концы."""
    L = lengths[i]
    side = np.array([-WIDTH / 2, WIDTH / 2])
    if i != short:
        return [(np.full(2, s), side) for s in np.linspace(0.0, L, SEGMENTS + 1)]
    frac, cut = np.array(TEETH).T
    tips = L - cut
    root = tips.min() - TOOTH_ROOT
    c = -WIDTH / 2 + WIDTH * frac
    rows = [(np.full(2, s), side) for s in np.linspace(0.0, root, SEGMENTS)[:-1]]
    return rows + [(np.full(len(c), root), c), (tips, c)]


def _zip_rows(up, lo):
    """Треугольники между соседними рядами (номера в общем списке; ряды — (номера, s, c), слева направо):
    очередной диагональю берётся более короткая."""
    (iu, su, cu), (il, sl, cl) = up, lo
    i = j = 0
    out = []
    while i < len(iu) - 1 or j < len(il) - 1:
        if i == len(iu) - 1:
            low = True
        elif j == len(il) - 1:
            low = False
        else:
            low = np.hypot(cl[j + 1] - cu[i], sl[j + 1] - su[i]) <= np.hypot(cu[i + 1] - cl[j], su[i + 1] - sl[j])
        if low:
            out.append((iu[i], il[j], il[j + 1]))
            j += 1
        else:
            out.append((iu[i], il[j], iu[i + 1]))
            i += 1
    return out


def shape(orig, isl=None, lengths=LENGTHS, short=SHORT, radius=RADIUS):
    """Полоски на шляпе orig: верхняя кромка на radius см от оси шляпы, длины lengths, сгоревшая — short. isl —
    острова под краску лицевых и изнаночных слоёв (номера ISLAND_FRONT, ISLAND_BACK); по умолчанию — острова
    перемычек каркаса на атласе 2048."""
    sh = gh.Shell(orig)
    if isl is None:
        isl = gh.islands(orig, np.concatenate(gh.frame(orig).bridges))
    spans_f, spans_b = _split(isl[ISLAND_FRONT], lengths), _split(isl[ISLAND_BACK], lengths)
    z = np.array([0.0, 0.0, 1.0])
    groups, strips, across_all = [], [], []
    base = 0
    for i, (L, tw) in enumerate(zip(lengths, TWIST_DEG)):
        th = np.radians(AZIMUTH_DEG) + (i - 1) * SPACING / radius
        o = np.array([np.cos(th), np.sin(th), 0.0])
        t = np.array([-np.sin(th), np.cos(th), 0.0])
        psi, tau = np.radians(tw), np.radians(TILT_DEG)
        o, t = np.cos(psi) * o + np.sin(psi) * t, -np.sin(psi) * o + np.cos(psi) * t
        down = -np.cos(tau) * z + np.sin(tau) * o
        nflat = np.cos(tau) * o + np.sin(tau) * z
        rows = outline(i, lengths, short)
        s = np.concatenate([r[0] for r in rows])
        cs = np.concatenate([r[1] for r in rows])
        row_of = np.concatenate([np.full(len(r[0]), k) for k, r in enumerate(rows)])
        k = 2 * CURL * s / L ** 2
        nrm = nflat[None] - k[:, None] * down[None]
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        # без высоты кромки
        grid = s[:, None] * down + (CURL * (s / L) ** 2)[:, None] * nflat + cs[:, None] * t
        # верхняя кромка — на SINK выше нижней поверхности полей под каждой вершиной кромки обоих слоёв
        anchor = np.array([radius * np.cos(th), radius * np.sin(th), 0.0])
        top = row_of == 0
        need = []
        for sign in (1, -1):
            for p in grid[top] + anchor + sign * nrm[top] * THICK / 2:
                under = sh.underside(np.arctan2(p[1], p[0]), np.hypot(p[0], p[1]))
                if not np.isfinite(under):
                    raise ValueError(f'над полоской {i} нет полей')
                need.append(under - p[2])
        anchor[2] = max(need) + SINK
        right = np.cross(nflat, z)
        right /= np.linalg.norm(right)
        starts = np.cumsum([0] + [len(r[0]) for r in rows])
        ring = [(np.arange(starts[k], starts[k + 1]), r[0], r[1]) for k, r in enumerate(rows)]
        tris0 = np.array([t3 for a, b in zip(ring, ring[1:]) for t3 in _zip_rows(a, b)])
        layers, cdir = [], []
        for sign, island, spans in ((1, ISLAND_FRONT, spans_f), (-1, ISLAND_BACK, spans_b)):
            pos = grid + anchor + sign * nrm * THICK / 2
            n = sign * nrm
            # поперёк развёртки — вправо для зрителя, который смотрит на этот слой (UE3: право = n × Z)
            cdir.append(float(sign * (t @ right)))
            across = 0.5 + cdir[-1] * cs / WIDTH
            along = s / L
            tris = tris0.copy()
            f = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
            flip = np.sum(f * n[tris[:, 0]], axis=1) < 0
            tris[flip] = tris[flip][:, [0, 2, 1]]
            groups.append(gh.Group(pos, n, tris, along, across, island, spans[i]))
            layers.append(np.arange(base, base + len(pos)))
            across_all.append(across)
            base += len(pos)
        strips.append(Strip(layers[0], layers[1], row_of, L, (spans_f[i], spans_b[i]), s, cs,
                            (rows[-1][1], rows[-1][0]), tuple(cdir)))
    detail, _ = gh.assemble(groups, isl)
    of = Ofuda()
    of.detail, of.islands, of.groups, of.strips = detail, isl, groups, strips
    of.across = np.concatenate(across_all)
    return of


def detail(orig, **kw):
    return shape(orig, **kw).detail


def apply(edit, orig, key=KEY, **kw):
    """Пишет талисманы в перемычки каркаса шляпы edit (orig — шляпа оригинала) из запаса key; kw — как у shape."""
    of = shape(orig, **kw)
    of.rest = gh.place(edit, orig, key, of.detail)
    return of


def _marks(island, span, length):
    """Покрытие знаками 0..1 точек атласа участка span острова (по сверхвыборке): ys, xs, доля."""
    corners = island.to_uv(np.array([0.0, 1.0]), np.array([0.0, 1.0]), span) * island.atlas
    x0, y0 = np.floor(corners.min(0)).astype(int) - 1
    x1, y1 = np.ceil(corners.max(0)).astype(int) + 1
    W, H = (x1 - x0) * MARK_SS, (y1 - y0) * MARK_SS
    img = Image.new('L', (W, H), 0)
    draw = ImageDraw.Draw(img)
    for at in MARK_AT:
        cm = np.array([(c, at * length + s) for c, s in MARK])            # (вправо от середины, вниз), см
        for poly in gh.stroke_polygons(cm, MARK_WIDTH):
            poly = np.asarray(poly)
            uv = island.to_uv(poly[:, 1] / length, 0.5 + poly[:, 0] / WIDTH, span) * island.atlas
            draw.polygon([((x - x0) * MARK_SS, (y - y0) * MARK_SS) for x, y in uv], fill=255)
    cov = np.asarray(img, 'f8').reshape(y1 - y0, MARK_SS, x1 - x0, MARK_SS).mean((1, 3)) / 255
    ys, xs = np.nonzero(cov > 0)
    return ys + y0, xs + x0, cov[ys, xs]


def _wavy(c, ft, seed):
    """Плавный шум ±1 поперёк полоски: c, см от середины; ft узлов на две ширины."""
    return gs.noise((np.asarray(c, 'f8') / WIDTH + 0.5) * np.pi, np.zeros(np.shape(c)), ft, 1, seed)


def scorch(i, strip, s, c):
    """Доли угля и подпалины в точках бумаги полоски i: s — см от верха, c — см поперёк, как Strip.c."""
    ec, es = strip.edge
    dist = np.interp(c, ec, es) - s                       # см выше нижнего края
    seed = SEED * 10 + i
    depth = CHAR_DEPTH[i] + CHAR_JAG * (0.65 * _wavy(c, 16, seed) + 0.35 * _wavy(c, 40, seed + 1))
    burnt = 1 - gs.smooth(depth - CHAR_SOFT, depth + CHAR_SOFT, dist)
    singe = 1 - gs.smooth(depth, depth + SINGE_BAND * (1 + 0.3 * _wavy(c, 10, seed + 2)), dist)
    for k, (j, s0, c0, rad) in enumerate(SPOTS):
        if j != i:
            continue
        d = np.hypot(s - s0, c - c0)
        ang = np.arctan2(s - s0, c - c0)
        rr = rad * (1 + SPOT_JAG * gs.noise(ang, np.zeros_like(ang), 7, 1, seed + 3 + k))
        core = rr * SPOT_CORE
        burnt = np.maximum(burnt, 1 - gs.smooth(core - 0.05, core + 0.05, d))
        singe = np.maximum(singe, 1 - gs.smooth(core, rr, d))
    return burnt, singe


def _strip_texels(island, span, length, cdir):
    """Точки острова на участке span и половине зазоров вокруг: ys, xs, s и c (см)."""
    u0, v0, u1, v1 = island.inner
    room = ((u1 - u0) if island.long_u else (v1 - v0)) * (span[1] - span[0])
    g = GAP_PX / 2 / room
    ys, xs = np.nonzero(island.mask)
    a, b = island.local(xs + 0.5, ys + 0.5, span)
    ok = (a >= -g) & (a <= 1 + g)
    # ниже края (в зазоре) — уголь: иначе фильтр текстуры подмешает к обгоревшему краю светлую кайму
    return ys[ok], xs[ok], a[ok] * length, (np.clip(b[ok], 0, 1) - 0.5) * WIDTH / cdir


def paint(rgb, of, scorched=True):
    """Бумага с красными знаками в точках островов of (float RGB атласа островов), при scorched — уголь и
    подпалины поверх. Возвращает маску закрашенного (точки островов)."""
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
    if not scorched:
        return painted
    # уголь и подпалины — поверх знаков: знаки под ними темнеют
    for i, s in enumerate(of.strips):
        for k, span, cdir in zip((ISLAND_FRONT, ISLAND_BACK), s.span, s.cdir):
            ys, xs, ss, cc = _strip_texels(of.islands[k], span, s.length, cdir)
            burnt, singe = scorch(i, s, ss, cc)
            shade = 0.8 + 0.25 * gs.noise(cc / WIDTH * np.pi, ss / s.length, 30, 12, SEED * 10 + 9)
            col = rgb[ys, xs]
            col += (np.asarray(gs.SINGE_RGB, 'f8') - col) * (singe * SINGE_SHARE)[:, None]
            col += (np.asarray(gs.BURNT_RGB, 'f8') * shade[:, None] - col) * burnt[:, None]
            rgb[ys, xs] = col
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
    m = gh.paint_textures(pkg, orig, body, lambda rgb: paint(rgb, of))
    gh.save(pkg, out, base, KEY)
    gl.save_mask(KEY, m, os.path.dirname(os.path.abspath(out)))
    d = of.detail
    print(f'талисманы: вершин {len(d.pos)} из 188, треугольников {len(d.tris)} из 232; полоски '
          f'{WIDTH:g} × {", ".join(f"{x:g}" for x in LENGTHS)} см (средняя сгорела: зубцы '
          f'{LENGTHS[SHORT] - max(t for _, t in TEETH):g}–{LENGTHS[SHORT]:g} см)')
    for i, s in enumerate(of.strips):
        n = [int(gl.texel_mask(d.uv0, d.tris[np.isin(d.tris, layer).all(1)], gh.ATLAS).sum()) for layer in (s.front, s.back)]
        print(f'  полоска {i}: точек атласа {n[0]} лицо, {n[1]} изнанка')
    print(f'краска: точек атласа {int(m.sum())}; сохранено {out}')
    return out


def render_sheet(base, built, path=SHEET):
    views = [('как с камеры первого игрока', gh.P1_VIEW),
             ('сзади справа крупно', dict(yaw=gh.BACK_RIGHT, center=(-14, 14, 200), scale=24.0)),
             ('сзади справа', dict(yaw=gh.BACK_RIGHT)),
             ('сбоку (справа)', dict(yaw=-np.pi / 2)),
             ('сзади', dict(yaw=np.pi)),
             ('спереди', dict(yaw=0.0)),
             ('снизу (тело ниже 190 см убрано)', dict(yaw=0.0, pitch=-np.pi / 2, cut=190.0)),
             ('сгиб и наклон головы, сзади справа', dict(yaw=gh.BACK_RIGHT, center=(-4, 4, 194), scale=8.0,
                                                         pose=gh.TILT_POSE)),
             ('руки вверх, сзади справа', dict(yaw=gh.BACK_RIGHT, center=(-2, 0, 200), scale=7.0,
                                               pose=gl.POSES['arms_up'])),
             ('руки вниз, сбоку', dict(yaw=-np.pi / 2, center=(-2, 0, 190), scale=7.0, pose=gl.POSES['arms_down']))]
    return gh.views_sheet(base, built, path, 'Опалённые талисманы офуда (ofuda): до / после; кадры отражены — как в игре',
                          views, sketch_box=SKETCH_BOX, cols=4)


if __name__ == '__main__':
    built = build(OUT, gl.ORIG)
    print(f'лист: {render_sheet(gl.ORIG, built)}')
