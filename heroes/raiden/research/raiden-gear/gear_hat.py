"""Общее для вещей на шляпе Raiden_B_Hat_sk (гребень crest, талисманы ofuda): каркас и запас вершин, лучи
против оболочки, острова развёртки забранных кусков и раскладка детали по ним, краска, кадры для листов.

Шляпа — один жёсткий чанк на кости Scale; вершины лежат в пространстве сокета Hat_Attach, оси которого в позе
привязки совпадают с мировыми: X — вперёд, Y — вправо (левая сторона Рейдена — минус Y), Z — вверх, см.

Каркас под конусом — пять кусков: три кольца вокруг головы и две перемычки над ней. Вещи забирают верхнее
кольцо и обе перемычки целиком: гребень — кольцо, талисманы — перемычки. Закреплено за каждой вещью, а не
«что свободно первым»: тогда обе вещи в любом порядке ложатся в одни и те же вершины и точки атласа, а пакет
выходит байт в байт; брать кусок целиком нужно, чтобы под шляпой не оставалось обрывков каркаса.
"""
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

import gear_lib as gl
from mkx_package import Package
from render import Canvas

HAT_BONE = 'Scale'
ATLAS = 2048                       # Raiden_B_DIFF и Raiden_B_Pmsk; Raiden_B_Norm вдвое больше
ATLAS_SECTIONS = (0, 1, 2, 3, 4)   # секции тела на атласе Raiden_B_DIFF (5 — свой атлас глаз и рта, 6, 7 — прозрачные)
FLAT_NORMAL = (128, 128, 255)      # плоская нормаль в Raiden_B_Norm: у бумаги и бронзы нет рельефа соломы
MARGIN_PX = 1.5                    # отступ развёртки детали от края острова, точек атласа 2048
BLEED_PX = 4                       # краска разгоняется на столько точек в пустое место атласа: мелкие уровни
                                   # текстуры не подмешивают к узким полоскам тёмные щели между островами
STOCKS = {'crest': ('top_ring',), 'ofuda': ('bridges',), 'ofuda3': ('bridges',)}   # ofuda3 — шляпа Повелителя бурь
SKETCH = os.path.join(gl.IMG, 'set1_sheet.jpg')


# --- каркас и запас ---

@dataclass
class Frame:
    shell: np.ndarray     # строки конуса с полями
    rings: list           # строки колец, снизу вверх
    bridges: list         # строки перемычек, крупная первой
    top_ring: np.ndarray  # = rings[-1]


def frame(orig):
    """Куски шляпы по строению: самый крупный — оболочка; кольца обходят ось шляпы со всех сторон, у перемычек
    одна из горизонтальных сторон коробки узкая (меньше 3 см)."""
    parts = gl.components(orig, gl.section_rows(orig, 0))
    shell, rest = parts[0], parts[1:]
    rings, bridges = [], []
    for rows in rest:
        P = orig.P[np.unique(orig.tris[rows])]
        (bridges if min(np.ptp(P[:, 0]), np.ptp(P[:, 1])) < 3.0 else rings).append(rows)
    if len(rings) != 3 or len(bridges) != 2:
        raise ValueError(f'каркас шляпы не узнан: колец {len(rings)}, перемычек {len(bridges)}')
    rings.sort(key=lambda r: orig.P[np.unique(orig.tris[r]), 2].mean())
    return Frame(shell, rings, bridges, rings[-1])


def stock_of(orig, key):
    """Запас вещи key по оригиналу: вершины её кусков каркаса по порядку."""
    f = frame(orig)
    rows = []
    for name in STOCKS[key]:
        part = getattr(f, name)
        rows += part if isinstance(part, list) else [part]
    verts = np.concatenate([np.unique(orig.tris[r]) for r in rows])
    return gl.Stock.of(orig, verts)


@dataclass
class Detail:
    """Деталь до записи: pos, nrm — k × 3 (см, оси шляпы), tris — обход наружу, uv0, uv1 — k × 2."""
    pos: np.ndarray
    nrm: np.ndarray
    tris: np.ndarray
    uv0: np.ndarray
    uv1: np.ndarray


def place(edit, orig, key, detail):
    """Пишет деталь в куски каркаса вещи key и забирает их целиком; возвращает остаток запаса fill_stock
    (placed_verts, placed_rows — где деталь). Кусок занят хоть частично или деталь не влезает — ValueError,
    edit не меняется."""
    st = stock_of(orig, key)
    left = gl.stock_left(edit, orig, st)
    if len(left.verts) != len(st.verts) or len(left.tri_rows) != len(st.tri_rows):
        raise ValueError(f'{key}: запас каркаса шляпы уже занят ({len(left.verts)} из {len(st.verts)} вершин '
                         f'свободно) — вещь уже стоит в основе')
    k = len(detail.pos)
    pad = max(len(left.verts) - k, 0)
    # fill_stock берёт столько вершин, сколько их у детали, а остальной кусок оставил бы на месте обрывком.
    # Лишние вершины — копии первой вершины детали (та же точка, тот же номер точки, ни в одном треугольнике);
    # строки сверх детали fill_stock сам делает вырожденными
    rep = lambda a: np.concatenate([a, np.repeat(a[:1], pad, axis=0)])
    rest = gl.fill_stock(edit, left, rep(detail.pos), rep(detail.nrm), detail.tris, rep(detail.uv0),
                         rep(detail.uv1), HAT_BONE)
    rest.placed_verts = rest.placed_verts[:k]
    return rest


# --- лучи против оболочки ---

class Shell:
    """Оболочка шляпы (конус с полями) оригинала для лучей: попадания (t, точка, наружная нормаль грани)."""

    def __init__(self, orig):
        t = orig.tris[frame(orig).shell].astype('i8')
        self.T = orig.P.astype('f8')[t]
        e1, e2 = self.T[:, 1] - self.T[:, 0], self.T[:, 2] - self.T[:, 0]
        n = -np.cross(e1, e2)               # в буфере обход обратный
        self.N = n / np.linalg.norm(n, axis=1, keepdims=True)

    def hits(self, o, d):
        o, d = np.asarray(o, 'f8'), np.asarray(d, 'f8')
        a = self.T[:, 0]
        e1, e2 = self.T[:, 1] - a, self.T[:, 2] - a
        p = np.cross(d, e2)
        det = np.einsum('ij,ij->i', e1, p)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = o - a
        u = np.einsum('ij,ij->i', s, p) * inv
        q = np.cross(s, e1)
        v = (q @ d) * inv
        t = np.einsum('ij,ij->i', e2, q) * inv
        m = np.where(ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-9))[0]
        m = m[np.argsort(t[m])]
        return [(float(t[i]), o + t[i] * d, self.N[i]) for i in m]

    def first(self, o, d):
        h = self.hits(o, d)
        return h[0] if h else None

    def outer_front(self, z):
        """Точка и нормаль наружной поверхности конуса на передней линии (y = 0) на высоте z."""
        h = self.first((80.0, 0.0, z), (-1.0, 0.0, 0.0))
        if h is None or h[2][0] <= 0:
            raise ValueError(f'на высоте {z} см спереди нет конуса')
        n = h[2].copy()
        n[1] = 0.0                           # грани чуть повёрнуты; деталь по центру ставится симметрично
        return h[1], n / np.linalg.norm(n)

    def underside(self, azimuth, r):
        """Высота нижней поверхности полей над точкой (azimuth — от +X к +Y, рад; r, см); нет полей — +inf."""
        h = self.first((r * np.cos(azimuth), r * np.sin(azimuth), -60.0), (0.0, 0.0, 1.0))
        return h[1][2] if h else np.inf

    def top(self, azimuth, r):
        """Высота верхней поверхности полей; нет полей — -inf."""
        h = self.first((r * np.cos(azimuth), r * np.sin(azimuth), 60.0), (0.0, 0.0, -1.0))
        return h[1][2] if h else -np.inf


# --- острова развёртки и раскладка ---

class Island:
    """Связный по развёртке кусок строк rows. rect — коробка его вершин в точках атласа atlas (u0, v0, u1, v1),
    inner — она же с отступом MARGIN_PX. «Вдоль» — длинная сторона коробки, «поперёк» — короткая."""

    def __init__(self, edit, rows, atlas=ATLAS):
        self.atlas = atlas
        self.rows = np.asarray(rows, 'i8')
        v = np.unique(edit.tris[self.rows])
        uv = edit.UV[v, :2].astype('f8') * atlas
        lo, hi = uv.min(0), uv.max(0)
        self.rect = (lo[0], lo[1], hi[0], hi[1])
        self.size = tuple(hi - lo)
        self.long_u = self.size[0] >= self.size[1]
        self.mask = gl.texel_mask(edit.UV[:, :2], edit.tris[self.rows], atlas)
        self.texels = int(self.mask.sum())
        self.inner = self._inside((lo[0] + MARGIN_PX, lo[1] + MARGIN_PX, hi[0] - MARGIN_PX, hi[1] - MARGIN_PX))
        # вторая развёртка острова — аффинная от первой (проверено тестом): новые точки ложатся в тот же участок
        X = np.c_[edit.UV[v, :2].astype('f8'), np.ones(len(v))]
        self._A = np.linalg.lstsq(X, edit.UV[v, 2:].astype('f8'), rcond=None)[0]

    def _inside(self, rect):
        """Сужает прямоугольник, пока все задетые им точки не окажутся в острове: у концов перемычек острова
        скошены, и угол коробки выходит на чужие или пустые точки."""
        r = list(rect)
        for _ in range(64):
            x0, y0 = int(np.floor(r[0])), int(np.floor(r[1]))
            x1, y1 = int(np.ceil(r[2])), int(np.ceil(r[3]))
            bad = ~self.mask[y0:y1, x0:x1]
            if not bad.any():
                return tuple(r)
            # сдвигается сторона, у которой в крайнем ряду больше всего чужих точек на точку длины: скошенный
            # конец перемычки обрезается по длине, а не сужает всю полоску поперёк
            share = [bad[:, 0].mean(), bad[0].mean(), bad[:, -1].mean(), bad[-1].mean()]
            side = int(np.argmax(share))
            r[side] += 1.0 if side < 2 else -1.0
            if r[2] - r[0] < 4 or r[3] - r[1] < 4:
                break
        raise ValueError(f'в острове {self.rect} не нашлось прямоугольника под развёртку')

    def uv1(self, uv0):
        uv0 = np.asarray(uv0, 'f8')
        return np.c_[uv0, np.ones(len(uv0))] @ self._A

    def _axes(self, span):
        u0, v0, u1, v1 = self.inner
        (a0, a1), (c0, c1) = ((u0, u1), (v0, v1)) if self.long_u else ((v0, v1), (u0, u1))
        return a0 + (a1 - a0) * span[0], a0 + (a1 - a0) * span[1], c0, c1

    def to_uv(self, along, across, span):
        """Доли along, across ∈ [0, 1] на участке span = (от, до) длинной стороны -> развёртка 0..1."""
        a0, a1, c0, c1 = self._axes(span)
        a = a0 + (a1 - a0) * np.asarray(along, 'f8')
        c = c0 + (c1 - c0) * np.asarray(across, 'f8')
        x, y = (a, c) if self.long_u else (c, a)
        return np.stack([x, y], -1) / self.atlas

    def local(self, x, y, span):
        """Обратное to_uv для точек атласа (x, y в точках атласа): доли along, across (без обрезки)."""
        a0, a1, c0, c1 = self._axes(span)
        a, c = (x, y) if self.long_u else (y, x)
        return (np.asarray(a, 'f8') - a0) / (a1 - a0), (np.asarray(c, 'f8') - c0) / (c1 - c0)


class RectIsland(Island):
    """Прямоугольник rect (u0, v0, u1, v1, точки атласа atlas) в пустом месте атласа — участок под краску детали,
    у которой своих островов нет или они слишком узкие. Вторая развёртка равна первой (как у оболочки шляпы
    Повелителя бурь)."""

    def __init__(self, rect, atlas):
        self.atlas = atlas
        self.rows = np.zeros(0, 'i8')
        self.rect = self.inner = tuple(float(x) for x in rect)
        self.size = (self.rect[2] - self.rect[0], self.rect[3] - self.rect[1])
        self.long_u = self.size[0] >= self.size[1]
        m = np.zeros((atlas, atlas), bool)
        m[int(np.floor(rect[1])):int(np.ceil(rect[3])), int(np.floor(rect[0])):int(np.ceil(rect[2]))] = True
        self.mask = m
        self.texels = int(m.sum())
        self._A = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])


def _uv_groups(edit, rows):
    t = edit.tris[rows].astype('i8')
    _, inv = np.unique(np.round(edit.UV[t.ravel(), :2].astype('f8'), 6), axis=0, return_inverse=True)
    g = inv.reshape(t.shape)
    parent = np.arange(g.max() + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in g.tolist():
        for x in (b, c):
            ra, rx = find(a), find(x)
            if ra != rx:
                parent[rx] = ra
    lab = np.array([find(a) for a in g[:, 0].tolist()])
    return [np.asarray(rows)[lab == k] for k in np.unique(lab)]


def islands(edit, rows, atlas=ATLAS):
    """Острова развёртки строк rows, крупные (по точкам атласа) первыми."""
    out = [Island(edit, r, atlas) for r in _uv_groups(edit, np.asarray(rows, 'i8'))]
    out.sort(key=lambda i: (-i.texels, i.rect[0], i.rect[1]))
    return out


@dataclass
class Group:
    """Кусок детали с одной раскладкой: along, across — доли 0..1 на участке span острова island."""
    pos: np.ndarray
    nrm: np.ndarray
    tris: np.ndarray
    along: np.ndarray
    across: np.ndarray
    island: int
    span: tuple = (0.0, 1.0)


def assemble(groups, isl):
    """Одна деталь из кусков: развёртка — по островам isl, вторая развёртка — аффинная острова.
    Возвращает Detail и начало каждого куска в общей нумерации."""
    pos, nrm, tris, uv0, uv1, starts = [], [], [], [], [], []
    b = 0
    for g in groups:
        island = isl[g.island]
        uv = island.to_uv(g.along, g.across, g.span)
        n = np.asarray(g.nrm, 'f8')
        pos.append(np.asarray(g.pos, 'f8'))
        nrm.append(n / np.linalg.norm(n, axis=1, keepdims=True))
        tris.append(np.asarray(g.tris, 'i8') + b)
        uv0.append(uv)
        uv1.append(island.uv1(uv))
        starts.append(b)
        b += len(g.pos)
    cat = np.concatenate
    return Detail(cat(pos), cat(nrm), cat(tris), cat(uv0), cat(uv1)), starts


# --- краска ---

def dilate(mask, r):
    """Расширение на r точек (квадрат 3 × 3 за шаг)."""
    m = np.asarray(mask, bool).copy()
    for _ in range(int(r)):
        g = m.copy()
        g[1:] |= m[:-1]
        g[:-1] |= m[1:]
        g[:, 1:] |= g[:, :-1].copy()
        g[:, :-1] |= g[:, 1:].copy()
        m = g
    return m


def covered_mask(orig, body, exclude_rows=()):
    """Точки атласа под треугольниками оригинала: шляпа (кроме exclude_rows) и секции тела на Raiden_B_DIFF."""
    keep = np.setdiff1d(np.arange(len(orig.tris)), np.asarray(exclude_rows, 'i8'))
    m = gl.texel_mask(orig.UV[:, :2], orig.tris[keep], ATLAS)
    for i in ATLAS_SECTIONS:
        m |= gl.texel_mask(body.UV[:, :2], body.tris[gl.section_rows(body, i)], ATLAS)
    return m


def island_texels(island):
    """Точки острова (ys, xs) и их доли along, across на всём острове (span 0..1), обрезанные в [0, 1]."""
    ys, xs = np.nonzero(island.mask)
    a, c = island.local(xs + 0.5, ys + 0.5, (0.0, 1.0))
    return ys, xs, np.clip(a, 0, 1), np.clip(c, 0, 1)


def bleed(a, painted, empty, r=BLEED_PX):
    """Разгоняет краску наружу на r точек по пустому месту атласа (как druza_paint._bleed): новая точка —
    среднее закрашенных соседей. Возвращает маску закрашенного вместе с разгоном."""
    filled = painted.copy()
    S = a.shape[0]
    for _ in range(r):
        grow = dilate(filled, 1) & empty & ~filled
        ys, xs = np.nonzero(grow)
        acc, cnt = np.zeros((len(ys), a.shape[2])), np.zeros(len(ys))
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            yy, xx = np.clip(ys + dy, 0, S - 1), np.clip(xs + dx, 0, S - 1)
            ok = filled[yy, xx]
            acc[ok] += a[yy[ok], xx[ok]]
            cnt[ok] += 1
        keep = cnt > 0
        a[ys[keep], xs[keep]] = acc[keep] / cnt[keep, None]
        filled[ys[keep], xs[keep]] = True
    return filled


_ORIG_ALPHA = []


def _orig_diff_alpha():
    if not _ORIG_ALPHA:
        _ORIG_ALPHA.append(np.asarray(gl.read_textures(gl.ORIG, ['Raiden_B_DIFF'])['Raiden_B_DIFF'])[..., 3].copy())
    return _ORIG_ALPHA[0]


def paint_textures(pkg, orig, body, diff_fn, metal_mask=False):
    """Краска вещи: diff_fn(rgb) рисует в float-массив RGB атласа 2048 и возвращает маску нарисованного
    (только точки своих островов). Краска разгоняется в пустое место; Norm под ней — плоский; Pmsk не
    меняется, а при metal_mask=True под ней канал A = 255 (запасной слой материала). Возвращает маску вещи."""
    tex = gl.read_textures(pkg)
    diff = np.asarray(tex['Raiden_B_DIFF']).astype('f8')
    rgb = diff[..., :3].copy()
    painted = diff_fn(rgb)
    empty = ~covered_mask(orig, body)
    full = bleed(rgb, painted, empty)
    out = diff.copy()
    out[..., :3] = rgb
    # альфа DIFF под краской — из оригинала, а не из основы: BC7 сжимает альфу вместе с цветом, и сдвиг
    # альфы перекодированной основы на единицу сдвигал бы краску на десяток
    out[full, 3] = _orig_diff_alpha()[full]
    images = {'Raiden_B_DIFF': Image.fromarray(np.clip(np.round(out), 0, 255).astype('u1'), 'RGBA')}
    norm = np.asarray(tex['Raiden_B_Norm']).copy()
    big = np.kron(full, np.ones((2, 2), bool))
    norm[big, :3] = FLAT_NORMAL
    images['Raiden_B_Norm'] = Image.fromarray(norm, 'RGBA')
    if metal_mask:
        pm = np.asarray(tex['Raiden_B_Pmsk']).copy()
        pm[full, 3] = 255
        images['Raiden_B_Pmsk'] = Image.fromarray(pm, 'RGBA')
    gl.write_textures(pkg, images)
    return full


def stroke_polygons(points, width, joints=12):
    """Многоугольники толстой ломаной (в любых единицах): прямоугольник на отрезок и круг на каждый узел."""
    pts = np.asarray(points, 'f8')
    h = width / 2
    out = []
    for p, q in zip(pts[:-1], pts[1:]):
        d = q - p
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d) * h
        out.append([p + n, q + n, q - n, p - n])
    ang = np.linspace(0, 2 * np.pi, joints, endpoint=False)
    for p in pts:
        out.append(p + h * np.stack([np.cos(ang), np.sin(ang)], 1))
    return out


# --- кадры ---

BACK_RIGHT = -3 * np.pi / 4      # рад: вид сзади справа
# Камера первого игрока: он стоит слева и смотрит вправо по экрану, к камере — правым боком (плюс Y) и чуть
# грудью; камера на уровне груди, голова и шляпа видны немного снизу. Кадр — от груди до верха шляпы
P1_VIEW = dict(yaw=-1.15, pitch=-0.12, center=(0, 0, 190), scale=7.0)
# сгиб рук и ног (POSES['bend']) с наклоном головы набок и вперёд: шляпа и талисманы в движении. Оси — позы привязки
TILT_POSE = dict(gl.POSES['bend'], Neck=((1.0, 0.0, 0.0), 20.0), Head=((0.0, 1.0, 0.0), 15.0))


def hat_shot(model, yaw, pitch=0.0, center=(2, 0, 207), scale=11.0, pose=None, cut=None, size=(560, 560), ss=2,
             mirror=True):
    """Кадр головы и шляпы. cut — тело ниже этой высоты (см) не рисуется: снизу иначе шляпу закрывают ноги.
    mirror: наш рендер считает оси правыми, а UE3 — левые (Y — вправо, левые кости на минус Y), поэтому без
    отражения кадр — зеркало того, что видно в игре; с отражением молния и знаки читаются как на эскизе."""
    P, N, HP, HN = model.posed(pose)
    with np.errstate(all='ignore'):
        c = Canvas(size[0] * ss, size[1] * ss, center, scale * ss, yaw=yaw, pitch=pitch)
        P, N, UV = P.astype('f4'), N.astype('f4'), model.UV.astype('f4')
        for sec in model.mesh.sections:
            name = model.mats[sec.material]
            if any(k in name for k in gl.SKIP_MATERIALS):
                continue
            rows = model.tris[sec.base_index // 3:sec.base_index // 3 + sec.triangles]
            if cut is not None:
                rows = rows[(P[rows][:, :, 2] > cut).all(1)]
            c.draw(P, N, rows, UV, model.eyes if 'Eyes' in name else model.tex)
        c.draw(HP.astype('f4'), HN.astype('f4'), model.htris, model.HUV.astype('f4'), model.htex)
    img = c.image().resize(size, Image.LANCZOS)
    return ImageOps.mirror(img) if mirror else img


def sketch_cell(box, size=(560, 560)):
    """Плитка эскиза img/set1_sheet.jpg (box — в точках эскиза) в размер кадра."""
    img = Image.open(SKETCH).convert('RGB').crop(box)
    img.thumbnail(size, Image.LANCZOS)
    cell = Image.new('RGB', size, (24, 26, 32))
    cell.paste(img, ((size[0] - img.width) // 2, (size[1] - img.height) // 2))
    return cell


def views_sheet(base, built, path, title, views, sketch_box=None, cols=4):
    """Лист «до / после»: views — [(подпись, аргументы hat_shot)]; до и после идут парами по строкам. base, built —
    пакеты или готовые gl.Model."""
    a, b = (m if isinstance(m, gl.Model) else gl.Model(m) for m in (base, built))
    cells = []
    for label, kw in views:
        cells += [(hat_shot(a, **kw), f'До: {label}'), (hat_shot(b, **kw), f'После: {label}')]
    if sketch_box is not None:
        cells.append((sketch_cell(sketch_box), 'Эскиз'))
    return gl.sheet(cells, cols, path, title)


# --- проверки формы ---

def surface_points(P, rows, tris, k):
    """Точки на треугольниках tris[rows] (P — положения): сетка k × k в барицентрических долях."""
    t = np.asarray(P, 'f8')[np.asarray(tris)[np.asarray(rows)].astype('i8')]
    w = [(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]
    out = [t[:, 0] * (1 - a - b) + t[:, 1] * a + t[:, 2] * b for a, b in w]
    return np.concatenate(out)


def min_distance(points, tri, chunk=64):
    """Наименьшее расстояние от каждой точки до набора треугольников tri [m, 3, 3] (Эриксон, «ближайшая точка»)."""
    pts = np.asarray(points, 'f8')
    A, B, C = (np.asarray(tri, 'f8')[:, i] for i in range(3))
    AB, AC = B - A, C - A
    out = np.empty(len(pts))
    for s in range(0, len(pts), chunk):
        p = pts[s:s + chunk, None, :]
        AP = p - A
        d1, d2 = (AB * AP).sum(-1), (AC * AP).sum(-1)
        BP = p - B
        d3, d4 = (AB * BP).sum(-1), (AC * BP).sum(-1)
        CP = p - C
        d5, d6 = (AB * CP).sum(-1), (AC * CP).sum(-1)
        va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        den = np.where(np.abs(va + vb + vc) > 1e-18, va + vb + vc, 1e-18)
        v, w = vb / den, vc / den
        Q = A + AB * v[..., None] + AC * w[..., None]
        # области вершин и рёбер
        sel = lambda m, q: np.where(m[..., None], q, Q)
        e_ab = np.clip(d1 / np.where(np.abs(d1 - d3) > 1e-18, d1 - d3, 1e-18), 0, 1)
        e_ac = np.clip(d2 / np.where(np.abs(d2 - d6) > 1e-18, d2 - d6, 1e-18), 0, 1)
        e_bc = np.clip((d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-18, (d4 - d3) + (d5 - d6), 1e-18), 0, 1)
        Q = sel((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + AB * e_ab[..., None])
        Q = sel((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + AC * e_ac[..., None])
        Q = sel((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), B + (C - B) * e_bc[..., None])
        Q = sel((d1 <= 0) & (d2 <= 0), np.broadcast_to(A, Q.shape))
        Q = sel((d3 >= 0) & (d4 <= d3), np.broadcast_to(B, Q.shape))
        Q = sel((d6 >= 0) & (d5 <= d6), np.broadcast_to(C, Q.shape))
        out[s:s + chunk] = np.linalg.norm(p - Q, axis=-1).min(1)
    return out


def save(pkg, out, base, key):
    """Сохраняет пакет и проверяет его против основы: меняться могли только шляпа и три текстуры."""
    gl.save_package(pkg, out)
    try:
        gl.assert_package_ok(out, base, allowed=(gl.HAT,) + gl.TEXTURES)
    except AssertionError:
        os.remove(out)
        raise
    return out


def load(base):
    pkg = Package.load(base)
    return pkg, gl.Edit.load(pkg, gl.HAT), gl.Edit.load(Package.load(gl.ORIG), gl.HAT), gl.Edit.load(gl.ORIG, gl.BODY)
