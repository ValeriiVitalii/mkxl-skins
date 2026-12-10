"""Шляпа, опалённая молниями (ключ scorch), по одобренному эскизу hat_mock.scorch (img/set1_hat_options.jpg,
третья строка): обугленные края полей с рваной границей, закопчённая вершина, четыре следа молний от вершины вниз
с ветками и три нарисованные прорехи у края. Краска — только Raiden_B_DIFF: Norm и Pmsk не меняются, рельеф
плетения соломы под копотью остаётся. Лепка (решение пользователя 10.12): у прорех и самых обгоревших мест край
полей проседает и выщерблен — меняется контур шляпы, который виден с камеры боя, где копоть почти не читается.

Краска кладётся по 3D-положению точки атласа на конусе шляпы (оси шляпы, см, как в gear_hat): рисунок задан
вокруг вершины конуса долей радиуса t (0 — вершина, 1 — край полей) и азимутом. Красятся только точки под
видимыми треугольниками оболочки (конус с полями), каркас под шляпой — нет: его куски забирают другие вещи.

Лепка двигает только вершины оболочки (вместе с обручем и перевязками края — они в том же куске) гладким полем
сдвигов от положения: вершины-двойники на швах развёртки едут вместе, развёртка не меняется, и краска идёт за
вершинами. Сектор талисманов неподвижен, поэтому вещи собираются в любом порядке.

Запуск: ../../../../.venv/bin/python gear_scorch.py — собирает OUT из оригинала и рисует SHEET.
"""
import functools
import os
import struct
from dataclasses import dataclass

import numpy as np
from PIL import Image

import gear_hat as gh
import gear_lib as gl
from mkx_package import Package
from render import unpack_normals
from slots import _pack

KEY = 'scorch'
OUT = os.path.join(gl.BUILD, 'items', KEY, gl.CHAR)
SHEET = os.path.join(gl.IMG, 'set1_scorch_build.jpg')
MOCK = os.path.join(gl.IMG, 'set1_hat_options.jpg')
# кадры эскиза «Вариант 2: опалённая» (третья строка листа: кадр 600 × 820, плашки 46, заголовок 60), точки
MOCK_CELLS = (('Эскиз: сзади справа', (1800, 1838, 2400, 2658)), ('Эскиз: сверху', (2400, 1838, 3000, 2658)))

SEED = 7                 # зерно эскиза: тот же рисунок молний
CONTACT = 0.02           # точка атласа — у треугольника, если центр не дальше этой доли барицентрики за краем

# доли радиуса t и ширина в см; noise(частота по кругу, частота по t, зерно) — плавный шум ±1, как в эскизе
EDGE = (0.78, 0.97)      # обугленный край полей: начало и полная сила
EDGE_JAG = 0.08          # ± доли радиуса: рваная граница края
CROWN = (0.06, 0.24)     # закопчённая вершина: полная сила до первой доли, сходит к второй
CROWN_JAG = 0.06
CROWN_POWER = 0.95
BOLT_AZIMUTHS = (0.5, 2.0, 3.3, 4.9)     # рад, от «вперёд» (+X) к правой руке (+Y)
BOLT_AZIMUTH_JITTER = 0.2                # рад
BOLT_START = 0.1                         # доля радиуса
BOLT_END = (0.82, 0.97)                  # доля радиуса: конец ствола — случайно в этих пределах
BOLT_STEP = 0.025                        # доля радиуса между узлами
BOLT_JITTER, BRANCH_JITTER = 0.11, 0.16  # рад: излом ствола и веток
BRANCHES = 2                             # веток на ствол
BRANCH_TURN = 0.25                       # рад: ветка отходит в сторону
BRANCH_LENGTH = (0.12, 0.25)             # доли радиуса
BOLT_CORE = (0.25, 0.75)                 # см от оси следа: сплошь чёрное, сходит на нет
BOLT_HALO = (0.5, 3.0)                   # см: опалённая полоса вокруг следа
HALO_POWER = 0.62
# прорехи: (азимут, рад; доля радиуса центра; радиус, см). Все — вне азимутов талисманов (gear_ofuda.AZIMUTH_DEG
# ± 15°): под полями у талисманов дыры нет
HOLES = ((2.55, 0.86, 1.7), (4.35, 0.9, 1.2), (0.95, 0.93, 0.9))
HOLE_JAG = 0.35          # доля радиуса прорехи: рваный край
HOLE_RIM = 1.1           # см: обугленная кайма вокруг прорехи

SINGE_RGB = (64, 47, 27)       # подпалина
BURNT_RGB = (26, 19, 13)       # уголь
HOLE_RGB = (8, 6, 5)           # прореха: сквозь неё темно
SINGE_SHARE = 0.9              # подпалина не закрывает солому полностью
# точку с меньшими долями краска не трогает, чтобы маска вещи была точно её краской: подпалина близка к соломе
# основы (63, 56, 33), и при 0,1 сдвиг цвета меньше единицы — после BC7 такие точки не меняются вовсе
PAINT_MIN = 0.1
CHARRED_MIN = 0.5              # «обуглено»: доля угля или прорехи в цвете точки не меньше этой

# Лепка края. Азимут — градусы от «вперёд» (+X) к правой руке (+Y), как HOLES. Сзади (150–210°) края не трогать: там
# перевязки — самые низкие точки шляпы, на них лежит низ коробки Bounds
# просадки: (азимут; глубина у края, см; полуширина по азимуту, град) — у прорех и где обугленный край заходит
# глубже всего (минимумы EDGE[0] + EDGE_JAG · шум: 66°, 278°, 344°)
SAGS = ((58.0, 1.3, 24.0), (250.0, 0.9, 16.0), (280.0, 1.2, 18.0), (344.0, 1.5, 22.0))
SAG_RADII = (15.0, 25.0)       # см от оси шляпы: просадка растёт от нуля до полной (к центру затухает)
# выщербины: (азимут; глубина, см; полуширина по дуге края назад и вперёд по азимуту, см). Две — у прорех HOLES
# 4,35 и 0,95 рад (249°, 54°), две — где край обуглен глубже всего. Вершины кромки стоят столбцами через 4–8°
# (3,7 см), и середина выщербины — на ближайшем столбце: между столбцами она недобрала бы глубины
BITES = ((250.1, 1.8, 4.0, 5.0), (58.0, 1.5, 3.5, 4.5), (282.3, 2.2, 4.5, 3.5), (340.8, 1.3, 3.0, 4.0))
BITE_RADII = (20.0, 26.5)      # см: втягивание растёт от нуля до полной; шире глубины в 1,5 раза — грани не выворачиваются
RIM_R = 26.5                   # см: радиус, по которому меряется дуга выщербины
OFUDA_KEEP_DEG = 23.0          # ± к gear_ofuda.AZIMUTH_DEG: здесь край не двигается (полоски 106–130° и запас)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


@dataclass
class Field:
    """Точки атласа под видимой оболочкой шляпы: ys, xs, положение pos (см, оси шляпы) и z нормали nz.
    contested — точки, на которые легли треугольники верха и низа (nz обоих знаков); apex, rmax — вершина конуса
    и радиус полей; filled — сколько точек задеты треугольником краем, без центра, и взяли положение соседа."""
    ys: np.ndarray
    xs: np.ndarray
    pos: np.ndarray
    nz: np.ndarray
    contested: np.ndarray
    apex: np.ndarray
    rmax: float
    filled: int

    @property
    def mask(self):
        m = np.zeros((gh.ATLAS, gh.ATLAS), bool)
        m[self.ys, self.xs] = True
        return m


def shell_rows(orig):
    hid = gl.hidden_rows(gl.HAT)
    shell = gh.frame(orig).shell
    return shell[~hid[shell]]


@functools.lru_cache(maxsize=1)
def field():
    """Поле положений по оригиналу (вещи меняют только каркас шляпы, оболочка у всех одна)."""
    orig = gl.Edit.load(Package.load(gl.ORIG), gl.HAT)
    rows = shell_rows(orig)
    P = orig.P.astype('f8')
    nzv = unpack_normals(orig.T)[:, 2].astype('f8')
    tris = orig.tris[rows].astype('i8')
    S = gh.ATLAS
    pos = np.full((S, S, 3), np.nan)
    nz = np.full((S, S), -np.inf)
    up, down = np.zeros((S, S), bool), np.zeros((S, S), bool)
    uv = orig.UV[:, :2].astype('f8') * S
    for t in tris:
        p = uv[t]
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 1, S)
        xs, ys = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        a, b, c = p
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-9:
            continue
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
        w2 = 1 - w0 - w1
        ins = (w0 >= -CONTACT) & (w1 >= -CONTACT) & (w2 >= -CONTACT)
        if not ins.any():
            continue
        W = np.stack([w0[ins], w1[ins], w2[ins]], 1)
        yy, xx = ys[ins].astype(int), xs[ins].astype(int)
        n = (W * nzv[t]).sum(1)
        up[yy, xx] |= n > 0
        down[yy, xx] |= n <= 0
        # общая точка развёртки достаётся треугольнику с нормалью выше: верх полей важнее низа
        win = n > nz[yy, xx]
        yy, xx = yy[win], xx[win]
        pos[yy, xx] = np.einsum('nk,kj->nj', W[win], P[t])
        nz[yy, xx] = n[win]
    mask = gl.texel_mask(orig.UV[:, :2], tris, S)
    have = ~np.isnan(pos[..., 0])
    # точки, которые треугольник задевает только краем: положение соседа с центром на треугольнике
    todo = mask & ~have
    filled = int(todo.sum())
    while todo.any():
        ys, xs = np.nonzero(todo)
        got = np.zeros(len(ys), bool)
        for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            yy, xx = np.clip(ys + dy, 0, S - 1), np.clip(xs + dx, 0, S - 1)
            ok = ~got & have[yy, xx]
            pos[ys[ok], xs[ok]] = pos[yy[ok], xx[ok]]
            nz[ys[ok], xs[ok]] = nz[yy[ok], xx[ok]]
            got |= ok
        if not got.any():
            raise ValueError(f'шляпа: {len(ys)} точек атласа без соседей на треугольниках')
        have[ys[got], xs[got]] = True
        todo = mask & ~have
    keep = mask & have
    vis = P[np.unique(tris)]
    apex = vis[np.argmax(vis[:, 2])]
    rmax = float(np.percentile(np.hypot(vis[:, 0] - apex[0], vis[:, 1] - apex[1]), 99.7))
    ys, xs = np.nonzero(keep)
    return Field(ys, xs, pos[ys, xs], nz[ys, xs], (up & down & keep)[ys, xs], apex, rmax, filled)


def noise(theta, t, ft, fr, seed):
    """Плавный шум ±1 по азимуту theta (ft узлов по кругу) и доле радиуса t (fr узлов)."""
    g = np.random.default_rng(seed).uniform(-1, 1, (fr + 2, ft))
    u = (theta % (2 * np.pi)) / (2 * np.pi) * ft
    v = np.clip(t, 0, 1) * fr
    i0, j0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = smooth(0, 1, u - i0), smooth(0, 1, v - j0)
    i1 = (i0 + 1) % ft
    i0 %= ft
    a = g[j0, i0] * (1 - fu) + g[j0, i1] * fu
    b = g[j0 + 1, i0] * (1 - fu) + g[j0 + 1, i1] * fu
    return a * (1 - fv) + b * fv


def seg_dist(px, py, segs, chunk=16):
    out = np.full(px.shape, np.inf)
    for k in range(0, len(segs), chunk):
        s = segs[k:k + chunk]
        ax, ay, bx, by = (s[:, i][None] for i in range(4))
        dx, dy = bx - ax, by - ay
        h = np.clip(((px[:, None] - ax) * dx + (py[:, None] - ay) * dy) / np.maximum(dx * dx + dy * dy, 1e-9), 0, 1)
        out = np.minimum(out, np.hypot(px[:, None] - ax - h * dx, py[:, None] - ay - h * dy).min(1))
    return out


def _bolt(rng, theta0, t0, t1, rmax, apex, jitter):
    pts, th = [], theta0
    for t in np.arange(t0, t1 + 1e-9, BOLT_STEP):
        pts.append((apex[0] + t * rmax * np.cos(th), apex[1] + t * rmax * np.sin(th), t, th))
        th += rng.normal(0, jitter) / max(t, 0.25) * 0.35
    return pts


def bolts(apex, rmax):
    """Следы молний: [(ствол или ветка, [(x, y, t, азимут)])]. Порядок вызовов зерна — как в эскизе."""
    rng = np.random.default_rng(SEED)
    out = []
    for th0 in BOLT_AZIMUTHS:
        p = _bolt(rng, th0 + rng.normal(0, BOLT_AZIMUTH_JITTER), BOLT_START, rng.uniform(*BOLT_END), rmax, apex,
                  BOLT_JITTER)
        out.append(('ствол', p))
        for _ in range(BRANCHES):
            k = rng.integers(3, len(p) - 6)
            q = _bolt(rng, p[k][3] + rng.choice([-1, 1]) * BRANCH_TURN, p[k][2],
                      min(p[k][2] + rng.uniform(*BRANCH_LENGTH), BOLT_END[1]), rmax, apex, BRANCH_JITTER)
            out.append(('ветка', q))
    return out


@dataclass
class Pattern:
    """Доли на точках поля: singe — подпалины, burnt — угля, hole — прорехи."""
    singe: np.ndarray
    burnt: np.ndarray
    hole: np.ndarray
    shade: np.ndarray        # множитель цвета угля

    @property
    def painted(self):
        return (self.singe > PAINT_MIN) | (self.hole > PAINT_MIN)

    @property
    def charred(self):
        return (self.burnt >= CHARRED_MIN) | (self.hole >= CHARRED_MIN)


def pattern(fld):
    x, y = fld.pos[:, 0], fld.pos[:, 1]
    apex, rmax = fld.apex, fld.rmax
    t = np.hypot(x - apex[0], y - apex[1]) / rmax
    th = np.arctan2(y - apex[1], x - apex[0])
    B = smooth(EDGE[0] + EDGE_JAG * noise(th, t, 22, 3, 1), EDGE[1], t) * (0.9 + 0.1 * noise(th, t, 60, 6, 2))
    B = np.maximum(B, CROWN_POWER * (1 - smooth(CROWN[0], CROWN[1] + CROWN_JAG * noise(th, t, 9, 2, 3), t)))
    segs = np.array([(a[0], a[1], b[0], b[1]) for _, p in bolts(apex, rmax) for a, b in zip(p, p[1:])])
    d = seg_dist(x, y, segs)
    core = 1 - smooth(*BOLT_CORE, d + 0.2 * noise(th, t, 70, 8, 9))
    halo = 1 - smooth(*BOLT_HALO, d)
    # следы — только сверху: снизу полей молния не била
    B = np.maximum(B, np.where(fld.nz > 0, np.maximum(core, halo * HALO_POWER), 0))
    hole = np.zeros(len(x))
    for th0, t0, rad in HOLES:
        cx, cy = apex[0] + t0 * rmax * np.cos(th0), apex[1] + t0 * rmax * np.sin(th0)
        ang = np.arctan2(y - cy, x - cx)
        rr = rad * (1 + HOLE_JAG * noise(ang, np.zeros_like(ang), 7, 1, int(th0 * 10)))
        dd = np.hypot(x - cx, y - cy)
        hole = np.maximum(hole, 1 - smooth(rr - 0.15, rr + 0.1, dd))
        B = np.maximum(B, 1 - smooth(rr, rr + HOLE_RIM, dd))
    return Pattern(smooth(0, 0.45, B) * SINGE_SHARE, smooth(0.35, 0.9, B), hole,
                   0.8 + 0.25 * noise(th, t, 80, 10, 5))


def paint(rgb, fld, pat):
    """Копоть поверх rgb (float, атлас целиком) на точках поля; возвращает маску нарисованного."""
    sel = pat.painted
    ys, xs = fld.ys[sel], fld.xs[sel]
    col = rgb[ys, xs]
    col = col + (np.asarray(SINGE_RGB, 'f8') - col) * pat.singe[sel, None]
    burnt = np.asarray(BURNT_RGB, 'f8') * pat.shade[sel, None]
    col = col + (burnt - col) * pat.burnt[sel, None]
    col = col + (np.asarray(HOLE_RGB, 'f8') - col) * pat.hole[sel, None]
    rgb[ys, xs] = col
    m = np.zeros(rgb.shape[:2], bool)
    m[ys, xs] = True
    return m


def charred_share(fld=None, pat=None):
    """Доля обугленного (уголь или прореха) среди точек атласа под видимой оболочкой шляпы."""
    fld = fld or field()
    pat = pat or pattern(fld)
    return float(pat.charred.mean())


def mask(orig, body):
    """Точки атласа вещи: краска и её разгон в пустое место — как их пишет build."""
    fld = field()
    painted = np.zeros((gh.ATLAS, gh.ATLAS), bool)
    sel = pattern(fld).painted
    painted[fld.ys[sel], fld.xs[sel]] = True
    return gl.bleed(np.zeros((gh.ATLAS, gh.ATLAS, 1)), painted, gh.covered_mask(orig, body), gh.BLEED_PX)


@functools.lru_cache(maxsize=1)
def footprint():
    """Маска вещи по оригиналу (2048²). Вещи, которые берут цвет соломы с конуса шляпы основы (наплечники, наручи,
    поножи, пояс), обходят её: иначе на основе с опалённой шляпой солома темнее и вещи зависят от порядка слоёв.
    На оригинале медиана соломы без неё та же, (63, 57, 33)."""
    return mask(gl.Edit.load(gl.ORIG, gl.HAT), gl.Edit.load(gl.ORIG, gl.BODY))


def write_diff(pkg, orig, body):
    """Копоть в Raiden_B_DIFF пакета. Своя запись, а не gh.paint_textures: та делает Norm под краской плоским, а
    плетению соломы под копотью рельеф нужен. Разгон — gl.bleed: делит щель с чужими островами посередине.
    Возвращает маску вещи."""
    fld = field()
    diff = np.asarray(gl.read_textures(pkg, ['Raiden_B_DIFF'])['Raiden_B_DIFF']).astype('f8')
    rgb = diff[..., :3].copy()
    painted = paint(rgb, fld, pattern(fld))
    full = gl.bleed(rgb, painted, gh.covered_mask(orig, body), gh.BLEED_PX)
    out = diff.copy()
    out[..., :3] = rgb
    # альфа под краской — из оригинала, как в gh.paint_textures: BC7 сжимает её вместе с цветом
    out[full, 3] = gh._orig_diff_alpha()[full]
    gl.write_textures(pkg, {'Raiden_B_DIFF': Image.fromarray(np.clip(np.round(out), 0, 255).astype('u1'))})
    return full


def _bump(x):
    """Колокол 1 в нуле, 0 при |x| ≥ 1, гладкий."""
    return np.where(np.abs(x) < 1, 0.5 * (1 + np.cos(np.pi * np.clip(x, -1, 1))), 0.0)


def _wrap_deg(a):
    return (np.asarray(a, 'f8') + 180.0) % 360.0 - 180.0


def sag_depth(az_deg):
    """Просадка края (см) на азимуте, без затухания к центру."""
    return sum(d * _bump(_wrap_deg(az_deg - c) / hw) for c, d, hw in SAGS)


def bite_depth(az_deg):
    """Втягивание края (см) на азимуте, без затухания к центру."""
    out = 0.0
    for c, d, back, fwd in BITES:
        arc = np.radians(_wrap_deg(az_deg - c)) * RIM_R
        out = out + d * _bump(arc / np.where(arc < 0, back, fwd))
    return out


def warp(p):
    """Положения p (n × 3, см, оси шляпы) после лепки края: вниз на просадку, к оси на втягивание."""
    p = np.asarray(p, 'f8')
    r = np.hypot(p[:, 0], p[:, 1])
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    sag = sag_depth(az) * smooth(*SAG_RADII, r)
    bite = bite_depth(az) * smooth(*BITE_RADII, r)
    k = (r - bite) / np.maximum(r, 1e-9)
    return np.stack([p[:, 0] * k, p[:, 1] * k, p[:, 2] - sag], 1)


def keep_sector():
    """(от, до), градусы: сектор талисманов, где край неподвижен."""
    import gear_ofuda as go          # здесь, а не наверху: талисманы берут цвета угля из этого модуля
    return go.AZIMUTH_DEG - OFUDA_KEEP_DEG, go.AZIMUTH_DEG + OFUDA_KEEP_DEG


def shell_verts(orig):
    return np.unique(orig.tris[gh.frame(orig).shell])


def mesh_bounds(edit):
    """Коробка свойства Bounds меша: (низ, верх), см."""
    tag = next(s for s in edit.mesh.tags if s.name == 'Bounds')
    o = np.array(struct.unpack_from('<3f', edit.pkg.data, tag.value), 'f8')
    ext = np.array(struct.unpack_from('<3f', edit.pkg.data, tag.value + 12), 'f8')
    return o - ext, o + ext


def _rotations(a, b):
    """Повороты, переводящие единичные векторы a в b (по кратчайшей дуге), n × 3 × 3."""
    v = np.cross(a, b)
    c = np.sum(a * b, axis=1)
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    K -= np.transpose(K, (0, 2, 1))
    return np.eye(3)[None] + K + K @ K / (1 + c)[:, None, None]


def _faces(P, tris):
    P = P.astype('f8')
    # в буфере обход обратный: нормаль грани по обходу смотрит внутрь
    return -np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])


def _turn_frames(edit, orig, verts):
    """Поворачивает нормали и касательные вершин verts так же, как повернулись их грани: сумма граней (по площади)
    до и после лепки. Грани — группы сглаживания вершины: её собственные и двойников в той же точке с той же
    нормалью. Так жёсткие рёбра обруча и перевязок остаются жёсткими (у всех 358 общих точек оболочки нормали
    разные), а двойники шва с одной нормалью получают один поворот. Знак бинормали (байт 7) не меняется: лепка
    ориентацию граней сохраняет."""
    tris = orig.tris[gh.frame(orig).shell].astype('i8')
    f0, f1 = _faces(orig.P, tris), _faces(edit.P, tris)
    ok = np.linalg.norm(f0, axis=1) > 1e-9
    tris, f0, f1 = tris[ok], f0[ok], f1[ok]
    g = gl._position_groups(orig.P)
    N = unpack_normals(orig.T).astype('f8')
    src, dst = [], []
    for vtx in verts:
        same = np.where((g == g[vtx]) & (orig.T[:, 4:7] == orig.T[vtx, 4:7]).all(1))[0]
        sel = np.isin(tris, same).any(1)
        a, b = f0[sel].sum(0), f1[sel].sum(0)
        src.append(a / np.linalg.norm(a))
        dst.append(b / np.linalg.norm(b))
    src, dst = np.array(src), np.array(dst)
    turn = np.sum(src * dst, axis=1) < 1 - 1e-12
    verts, R = np.asarray(verts)[turn], _rotations(src[turn], dst[turn])
    T = orig.T[verts].copy()
    n = np.einsum('nij,nj->ni', R, N[verts])
    t = np.einsum('nij,nj->ni', R, (T[:, 0:3].astype('f8') - 127.5) / 127.5)
    t -= n * np.sum(t * n, axis=1, keepdims=True)
    T[:, 0:3], T[:, 4:7] = _pack(t / np.linalg.norm(t, axis=1, keepdims=True)), _pack(n)
    edit.T[verts] = T


def sculpt(edit, orig):
    """Лепка края в edit (orig — шляпа оригинала): положения вершин оболочки и их нормали с касательными, у
    сдвинутых и у соседей по граням. Не gl.recompute_frames: тот считает нормаль по всем граням вокруг точки и
    сгладил бы жёсткие рёбра обруча и перевязок. Возвращает номера сдвинутых вершин; при ValueError edit
    не меняется."""
    v = shell_verts(orig)
    if not np.array_equal(edit.P[v], orig.P[v]) or not np.array_equal(edit.T[v], orig.T[v]):
        raise ValueError('шляпа уже опалена: оболочка не как у оригинала')
    p0 = orig.P[v].astype('f8')
    p1 = warp(p0)
    sel = np.abs(p1 - p0).max(1) > 0
    moved, new = v[sel], p1[sel].astype('f4')
    shell = orig.tris[gh.frame(orig).shell]
    touched = np.unique(shell[np.isin(shell, moved).any(1)])
    az = np.degrees(np.arctan2(orig.P[touched, 1], orig.P[touched, 0]))
    lo, hi = keep_sector()
    if ((az > lo) & (az < hi)).any():
        raise ValueError('лепка края задевает сектор талисманов')
    blo, bhi = mesh_bounds(orig)
    if (new < blo).any() or (new > bhi).any():
        raise ValueError('лепка края выводит вершины за коробку Bounds шляпы')
    edit.P[moved] = new
    _turn_frames(edit, orig, touched)
    return moved


def build(out, base):
    """Пакет base -> out того же размера с опалённой шляпой: лепка края и краска."""
    pkg, edit, orig, body = gh.load(base)
    moved = sculpt(edit, orig)
    edit.write()
    m = write_diff(pkg, orig, body)
    gh.save(pkg, out, base, KEY)
    gl.save_mask(KEY, m, os.path.dirname(os.path.abspath(out)))
    fld = field()
    d = np.linalg.norm(edit.P[moved].astype('f8') - orig.P[moved].astype('f8'), axis=1)
    print(f'опалённая шляпа: точек атласа под оболочкой {len(fld.ys)}, обуглено {charred_share():.1%}; '
          f'краска с разгоном {int(m.sum())}; край: сдвинуто вершин {len(moved)}, до {d.max():.2f} см; сохранено {out}')
    return out


def _mock_cell(box, size=(560, 560)):
    img = Image.open(MOCK).convert('RGB').crop(box)
    img.thumbnail(size, Image.LANCZOS)
    cell = Image.new('RGB', size, (24, 26, 32))
    cell.paste(img, ((size[0] - img.width) // 2, (size[1] - img.height) // 2))
    return cell


def render_sheet(base, built, path=SHEET):
    p1 = dict(yaw=gh.P1_VIEW['yaw'], pitch=gh.P1_VIEW['pitch'])
    views = [('камера первого игрока', gh.P1_VIEW),
             ('камера первого игрока, ближе', dict(p1, center=(0, 0, 203), scale=11.0)),
             ('спереди: контур полей', dict(yaw=0.0, center=(2, 0, 205), scale=10.0)),
             ('3/4 спереди', dict(yaw=0.75, center=(2, 0, 207), scale=10.0)),
             ('сзади справа', dict(yaw=-3 * np.pi / 4, center=(-6, 6, 200), scale=11.0)),
             ('сгиб и наклон головы, сзади справа', dict(yaw=-3 * np.pi / 4, center=(-4, 4, 194), scale=8.0,
                                                         pose=gh.TILT_POSE)),
             ('сверху', dict(yaw=0.4, pitch=0.75, center=(2, 0, 210), scale=10.0)),
             ('снизу (тело ниже 190 см убрано)', dict(yaw=0.0, pitch=-np.pi / 2, cut=190.0))]
    a, b = gl.Model(base), gl.Model(built)
    cells = []
    for label, kw in views:
        cells += [(gh.hat_shot(a, **kw), f'До: {label}'), (gh.hat_shot(b, **kw), f'После: {label}')]
    cells += [(_mock_cell(box), label) for label, box in MOCK_CELLS]
    return gl.sheet(cells, 4, path, 'Шляпа, опалённая молниями (scorch): копоть, покоробленный и выщербленный край; '
                                    'до / после; кадры отражены — как в игре')


if __name__ == '__main__':
    built = build(OUT, gl.ORIG)
    print(f'лист: {render_sheet(gl.ORIG, built)}')
