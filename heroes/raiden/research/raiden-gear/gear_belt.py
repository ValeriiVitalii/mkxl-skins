"""Пояс-жгут и бумажные молнии «сидэ» (ключ belt) на турнирном Рейдене — по эскизу gear_sketch.s1_belt.

Жгут. Обхват пояса на талии (секция 3, полоса развёртки куска пояса) раздувается в валик: середина уходит наружу
на ROPE_RAISE см, губы сварены с рубахой и фартуком и стоят на месте; к узлу валик сходит на нет — узел и концы
сварены с обхватом и не двигаются, жгут под узлом выглядит перетянутым. Витки соломы — в Diff (цвет — медиана
конуса шляпы основы, затенение витков в A) и в Norm. Узел и концы красятся соломой вдоль волокон (TAILS).

Сидэ. Две двусторонние зигзаг-полоски по четыре звена — в свободных вершинах штанов под фартуком (секция 0, самые
высокие, у пояса), лежат поверх фартука спереди, верх уходит под жгут. Кромки звеньев — на строках вершин фартука,
веса — как у фартука между двумя вершинами строки, поэтому сидэ качаются вместе с ним. Бумага — своё место атласа
под забранными треугольниками штанов (paper_layout): чуть светлее и холоднее ткани, серо-голубая кромка, тень под
сгибами. Забранные вершины — верх штанов под фартуком; дыру закрывает латка из тех же строк: забранные вершины
стянуты к соседним оставшимся, развёртка вершин только латки отражена в ткань штанов (_collapse, _reflect_orphans).

Всё ищется по строению оригинала (backup/): куски, острова развёртки, кости, скрытые вершины. Основа может быть
перекрашенной или нести другие вещи: геометрия, развёртка и маска от неё не зависят, цвет соломы берётся со шляпы
самой основы.

Запуск: ../../../../.venv/bin/python gear_belt.py  ->  build/items/belt/CHAR_Raiden_B.xxx, build/items/belt/belt.png,
img/set1_belt_build.jpg
"""
import copy
import functools
import os
from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image

import gear_lib as gl
import gear_scorch
from druza_mesh import dilate, raster
from mkx_package import Package
from render import unpack_bones, unpack_normals
from slots import tangent_frames

KEY = 'belt'
OUT = os.path.join(gl.BUILD, 'items', KEY, gl.CHAR)
SHEET = os.path.join(gl.IMG, f'set1_{KEY}_build.jpg')
SKETCH = os.path.join(gl.IMG, 'set1_sheet.jpg')

BELT_SECTION, APRON_SECTION = 3, 0
ATLAS_SECTIONS = (0, 1, 2, 3, 4)      # секции 5–7 (глаза, рот, ресницы) берут свои текстуры
TAIL_BONES = 'TassleJoint'            # кости качания концов пояса: C_LeftTassleJoint0/1
APRON_BONES = ('DragJoint', 'BragJoint')    # кости качания фартука спереди и сзади

# --- валик ---
ROPE_RAISE = 1.45     # см: сдвиг середины обхвата наружу (план: +1–1,5 см к радиусу)
ROPE_ROUND = 0.6      # профиль поперёк обхвата sin(π t)^ROPE_ROUND: меньше — полнее валик у кромок
KNOT_FADE = 6.0       # см: на таком расстоянии от вершин узла и концов валик сходит на нет
LIP_TOL = 0.001       # губы обхвата — крайние строки полосы развёртки по v (шаг строк ≥ 0,0028)
MIN_SHIFT = 0.02      # см: меньший сдвиг не делается, чтобы не трогать вершины на волосок

# --- витки соломы (по эскизу rope(): эллипсы наклонены на 0,95 рад, шаг 0,23 толщины жгута) ---
COIL_PITCH = 2.4      # см вдоль пояса между витками
COIL_SLANT = 0.73     # см сдвига витка вдоль пояса на 1 см поперёк (наклон 54°)
FIBERS = 6            # соломин на виток
BUNDLE_W = 1.3        # см: ширина пучка соломы на узле и концах (волокна вдоль высоты тела)
STRAND_DEPTH = 0.30   # см: высота витка над канавкой в карте нормалей
FIBER_DEPTH = 0.025   # см: рельеф соломин
GROOVE_DARK = 0.42    # яркость канавки между витками относительно гребня (STRAW_CORE / STRAW эскиза)
STRAND_VAR, FIBER_VAR = 0.10, 0.12    # разброс яркости витков и соломин
AO_CREST, AO_GROOVE = 0.95, 0.42      # затенение (A в Diff): гребень витка и канавка
AO_LIP = 0.65         # затенение у губ, где жгут уходит к рубахе и фартуку
BLEED_PX = 8          # на атлас 2048: краска разгоняется в пустое место атласа (для уровней текстуры), уступая
                      # точкам, которые ближе к чужим треугольникам (gl.bleed)
NOISE_SEED = 11
TAILS = 'straw'       # концы пояса: 'straw' — соломой, как узел; 'cloth' — родная чёрная ткань

# --- сидэ (по эскизу shide(): звено w × h со сдвигом 0,9 w) ---
SHIDE_Y = 6.5         # см по дуге фартука от середины тела до середины внешних звеньев (как на эскизе)
SHIDE_W = 3.0         # см: ширина полоски
SHIDE_LINKS = 4
SHIDE_SHIFT = 0.9 * SHIDE_W     # см: сдвиг звена вбок; первое звено — к середине тела
SHIDE_TUCK = 1.3      # см: верх полоски выше кромки фартука — под жгутом
GAP_FRONT, GAP_BACK = 0.5, 0.4  # см от фартука вдоль его нормали: лицевая и оборотная стороны бумаги
# бумага — своё место атласа под забранными треугольниками штанов: полоска развёрнута в прямоугольник SHIDE_W ×
# длина (звено-параллелограмм ложится на прямоугольник аффинно, кромки и сгибы рисуются там, где они на меше)
PAPER_D_MAX, PAPER_D_MIN, PAPER_D_STEP = 8.0, 2.0, 0.25   # точек атласа 2048 на см вдоль полоски: самая крупная, что влезла
PAPER_ASPECT = 2.0    # поперёк полоски точек на см вдольше во столько раз: кромки, по которым читается зигзаг, чётче
PAPER_PAD = 2         # точек краски кромочным цветом за краем полоски: фильтрация на краю развёртки
PAPER_LIGHT = 1.08    # бумага светлее ткани фартука основы во столько раз
PAPER_COOL = (-4.0, 0.0, 6.0)   # и холоднее: сдвиг RGB
PAPER_FACET = (1.0, 0.96)       # грани зигзага через одну чуть темнее, как штриховка эскиза
EDGE_PX = 1.5         # серо-голубая кромка, точек
EDGE_TINT = (0.72, 0.78, 0.90)
FOLD_SHADOW = 0.9     # см: тень под сгибом зигзага сходит на нет
FOLD_DARK = 0.70      # яркость у самого сгиба
PAPER_AO, FOLD_AO = 245, 170    # затенение в A: бумага и сгиб
APRON_REACH = 12.0    # см от середины тела: строки фартука под сидэ (у кромки верхняя строка гуще остальных)
ROW_GAP = 1.5         # см по высоте между строками вершин фартука (внутри строки разброс до 0,5)
ORPHAN_INSET = 2      # точек атласа: сирота латки не ближе этого к краю ткани штанов
RING_DROP = 2.0       # см: вершина латки ниже сироты на столько — уже нижнее кольцо, через него отражается развёртка

# --- лист ---
LIFT = 60.0           # градусов: фартук поднят костями качания, как при ударе ногой
SHEET_POSES = {
    name: {f'C_{s}DragJoint0': ((0.0, 1.0, 0.0), -ang) for s in ('Center', 'Left', 'Right')}
    for name, ang in (('apron_30', 30.0), ('apron_45', 45.0), ('apron_up', LIFT))
}
CLOSE = ((0.0, 0.0, 120.0), 11.0)       # центр кадра (см) и точек на см: пояс крупно
FULL = ((0.0, 0.0, 118.0), 2.85)
UNDER = ((2.0, 0.0, 112.0), 9.0)
SIDE_UNDER = ((4.0, 0.0, 119.0), 9.0)
SKETCH_TILE = (996, 100, 1326, 395)     # предмет 4 на листе эскиза


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


@functools.lru_cache(maxsize=None)
def _orig_edit(mesh=gl.BODY):
    return gl.Edit.load(gl.ORIG, mesh)


def _weights(edit, verts):
    """[len(verts), число костей скелета]: веса вершин по номерам костей скелета (из карт костей их чанков)."""
    verts = np.asarray(verts, 'i8')
    bi, bw = unpack_bones(edit.SK[verts])
    W = np.zeros((len(verts), len(edit.names)))
    ch = edit.chunk_of(verts)
    for c in np.unique(ch):
        sel = np.where(ch == c)[0]
        bmap = np.array(edit.mesh.chunks[c].bone_map)
        for k in range(4):
            np.add.at(W, (sel, bmap[np.minimum(bi[sel, k], len(bmap) - 1)]), bw[sel, k])
    return W


def _bones(edit, pattern):
    return [i for i, n in enumerate(edit.names) if any(p in n for p in np.atleast_1d(pattern))]


def _islands(edit, rows):
    """Острова развёртки: треугольники rows, связанные общими вершинами (шов развёртки их разрывает).
    Список массивов строк, крупные (по числу вершин) первыми."""
    rows = np.asarray(rows, 'i8')
    t = edit.tris[rows].astype('i8')
    verts, inv = np.unique(t, return_inverse=True)
    inv = inv.reshape(t.shape)
    parent = np.arange(len(verts))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in inv.tolist():
        ra = find(a)
        for x in (b, c):
            rx = find(x)
            if rx != ra:
                parent[rx] = ra
    label = np.array([find(a) for a in inv[:, 0].tolist()])
    out = [rows[label == lab] for lab in np.unique(label)]
    out.sort(key=lambda r: (-len(np.unique(edit.tris[r])), int(r[0])))
    return out


# --- строение пояса и фартука ---------------------------------------------------------------------------------------

@dataclass
class Parts:
    band_rows: np.ndarray     # обхват на талии: полоса развёртки
    knot_rows: np.ndarray     # узел (обёртка поверх обхвата сбоку)
    tail_rows: np.ndarray     # свисающие концы (на костях C_*TassleJoint*)
    band: np.ndarray
    knot: np.ndarray
    tails: np.ndarray


def belt_parts(edit):
    """Пояс — кусок секции 3 с концами на костях качания *TassleJoint*; обхват — его самый крупный остров
    развёртки, концы — острова с весами на этих костях, узел — остальное."""
    tail_bones = _bones(edit, TAIL_BONES)
    belt = None
    for piece in gl.components(edit, gl.section_rows(edit, BELT_SECTION)):
        if _weights(edit, np.unique(edit.tris[piece]))[:, tail_bones].sum() > 0:
            belt = piece
            break
    if belt is None:
        raise ValueError('в секции 3 нет пояса с концами на костях *TassleJoint*')
    islands = _islands(edit, belt)
    band = islands[0]
    tails, knot = [], []
    for r in islands[1:]:
        (tails if _weights(edit, np.unique(edit.tris[r]))[:, tail_bones].sum() > 0 else knot).append(r)
    if not tails or not knot:
        raise ValueError('у пояса не нашлись узел и концы')
    tail_rows, knot_rows = np.concatenate(tails), np.concatenate(knot)
    uniq = lambda r: np.unique(edit.tris[r]).astype('i8')
    return Parts(band, knot_rows, tail_rows, uniq(band), uniq(knot_rows), uniq(tail_rows))


def apron_rows(edit):
    """Фартук — кусок секции 0 с наибольшей долей веса на костях качания C_*DragJoint* и C_*BragJoint*."""
    bones = _bones(edit, APRON_BONES)
    best, share = None, 0.0
    for piece in gl.components(edit, gl.section_rows(edit, APRON_SECTION)):
        W = _weights(edit, np.unique(edit.tris[piece]))
        s = W[:, bones].sum() / len(W)
        if s > share:
            best, share = piece, s
    if best is None:
        raise ValueError('в секции 0 нет фартука на костях качания')
    return best


# --- валик ----------------------------------------------------------------------------------------------------------

def _hops(tris, verts, start):
    """Число рёбер от вершин start до каждой из verts по треугольникам tris."""
    nb = {v: set() for v in verts.tolist()}
    for a, b, c in tris.tolist():
        nb[a] |= {b, c}
        nb[b] |= {a, c}
        nb[c] |= {a, b}
    d = {int(s): 0 for s in start}
    q = deque(d)
    while q:
        x = q.popleft()
        for y in nb[x]:
            if y not in d:
                d[y] = d[x] + 1
                q.append(y)
    return np.array([d.get(v, 0) for v in verts.tolist()], 'f8')


def rope_shift(edit, parts):
    """Сдвиг вершин обхвата в валик: (вершины, сдвиг [n, 3], см). Поперёк обхвата — профиль sin(π t)^ROPE_ROUND,
    t — доля шагов по рёбрам от верхней губы к нижней (губы — крайние строки развёртки, они сварены с рубахой и
    фартуком и стоят). Направление — горизонтальная часть родной нормали. К узлу и концам сдвиг сходит на нет:
    их вершины сварены с серединой обхвата."""
    bv = parts.band
    t = edit.tris[parts.band_rows].astype('i8')
    v = edit.UV[bv, 1]
    top = _hops(t, bv, bv[v <= v.min() + LIP_TOL])
    bottom = _hops(t, bv, bv[v >= v.max() - LIP_TOL])
    profile = np.sin(np.pi * top / np.maximum(top + bottom, 1)) ** ROPE_ROUND
    P = edit.P.astype('f8')
    knot = P[np.concatenate([parts.knot, parts.tails])]
    dist = np.linalg.norm(P[bv, None] - knot[None], axis=-1).min(1)
    size = ROPE_RAISE * profile * _smooth(dist / KNOT_FADE)
    size[size < MIN_SHIFT] = 0
    N = unpack_normals(edit.T[bv]).astype('f8')
    N[:, 2] = 0
    return bv, _unit(N) * size[:, None]


# --- сидэ -----------------------------------------------------------------------------------------------------------

@dataclass
class Shide:
    pos: np.ndarray       # [k, 3] см
    nrm: np.ndarray       # [k, 3]
    tris: np.ndarray      # [q, 3] обход наружу
    uv0: np.ndarray       # [k, 2] развёртка бумаги (paper в атласе); до выбора места — заглушка
    paper: np.ndarray     # [k, 2] (поперёк, вдоль) полоски, см
    uv1: np.ndarray       # [k, 2] вторая развёртка — как у фартука под вершиной
    bones: np.ndarray     # [k, 4] номера костей скелета
    weights: np.ndarray   # [k, 4]
    strip: np.ndarray     # [k] номер полоски
    front: np.ndarray     # [k] лицевая сторона (от фартука) или оборотная

    def weight_matrix(self, n_bones):
        W = np.zeros((len(self.pos), n_bones))
        for k in range(self.bones.shape[1]):
            np.add.at(W, (np.arange(len(W)), self.bones[:, k]), self.weights[:, k])
        return W


def _apron_front(orig):
    """Треугольники передней половины фартука (лицом вперёд, x > 0)."""
    P = orig.P.astype('f8')
    tris = orig.tris[apron_rows(orig)].astype('i8')
    face = -np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    return tris[(face[:, 0] > 0) & (P[tris].mean(1)[:, 0] > 0)]


def apron_lines(orig, count=SHIDE_LINKS + 1):
    """count верхних строк вершин передней половины фартука у середины тела (|y| < APRON_REACH); в строке — по y.
    Соседи в строке соединены ребром фартука, иначе ValueError (у подола строки сдвоены, туда сидэ не достают)."""
    P = orig.P.astype('f8')
    tris = _apron_front(orig)
    v = np.unique(tris)
    v = v[np.abs(P[v, 1]) < APRON_REACH]
    v = v[np.argsort(-P[v, 2], kind='stable')]
    lines = [r[np.argsort(P[r, 1])] for r in np.split(v, np.where(np.diff(P[v, 2]) < -ROW_GAP)[0] + 1)][:count]
    if len(lines) < count:
        raise ValueError(f'у фартука {len(lines)} строк вершин, на сидэ нужно {count}')
    edges = {tuple(sorted(e)) for t in tris.tolist() for e in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))}
    for r in lines:
        if any(tuple(sorted((int(x), int(y)))) not in edges for x, y in zip(r[:-1], r[1:])):
            raise ValueError('передняя половина фартука — не сетка строк: сидэ не к чему привязать')
    return lines


def _on_line(P, line, s):
    """Точка строки фартука на дуге s см от вершины у середины тела (знак — как у y): (вершина a, вершина b, доля t
    от a к b). По дуге, а не по y: фартук выгнут, и ширина полоски поперёк него должна быть SHIDE_W."""
    seg = np.linalg.norm(np.diff(P[line], axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    arc -= arc[np.argmin(np.abs(P[line, 1]))]
    i = int(np.clip(np.searchsorted(arc, s) - 1, 0, len(line) - 2))
    return int(line[i]), int(line[i + 1]), float((s - arc[i]) / seg[i])


def _layout():
    """Середины звеньев на дуге строки фартука от середины тела, см: [полоска, кромка звена]; первое звено — к
    середине тела."""
    out = np.zeros((2, SHIDE_LINKS + 1))
    for k, side in enumerate((-1, 1)):
        for j in range(SHIDE_LINKS + 1):
            out[k, j] = side * SHIDE_Y - side * SHIDE_SHIFT * (j % 2)
    return out


@functools.lru_cache(maxsize=None)
def _foreign(size, tails=TAILS):
    """Точки атласа под треугольниками оригинала, кроме строк жгута: тело (секции 0–4) и шляпа. Это то, чему разгон
    жгута уступает (gl.bleed). Объединение двух растеризаций: другие вещи красят точки по gl.texel_mask, а растр PIL
    шире, и разгон не должен заходить ни в одну из них. Строк жгута здесь нет: их растр PIL шире краски жгута на
    кольцо точек, и, будь оно «чужим», разгон упёрся бы в собственный остров и оставил у края цвет основы."""
    e, h = _orig_edit(gl.BODY), _orig_edit(gl.HAT)
    rows = np.concatenate([gl.section_rows(e, i) for i in ATLAS_SECTIONS])
    rows = np.setdiff1d(rows, _rope_rows(e, tails))
    return (raster(e.UV[e.tris[rows], :2], size) | raster(h.UV[h.tris, :2], size)
            | _mask(e, rows, size) | _mask(h, np.arange(len(h.tris)), size))


def _bleed_covered(orig, size, tails=TAILS):
    """«Под треугольниками» для разгона жгута: чужое и сама краска жгута (она закрашена, gl.bleed её не трогает)."""
    return _foreign(size, tails) | rope_mask(orig, size, tails)


def _mask(edit, rows, size):
    uv = edit.UV[edit.tris[np.asarray(rows, 'i8')], :2].reshape(-1, 2)
    return gl.texel_mask(uv, np.arange(len(uv)).reshape(-1, 3), size)


def _pool(m, f):
    h, w = m.shape
    return m.reshape(h // f, f, w // f, f).any((1, 3))


def _ring(b):
    """Блоки и кольцо соседних блоков вокруг них."""
    p = np.pad(b, 1)
    out = np.zeros_like(b)
    for dy in range(3):
        for dx in range(3):
            out |= p[dy:dy + b.shape[0], dx:dx + b.shape[1]]
    return out


def _integral(m):
    return np.pad(np.asarray(m, 'i8'), ((1, 0), (1, 0))).cumsum(0).cumsum(1)


def _box_sum(c, y0, x0, y1, x1):
    return c[y1, x1] - c[y0, x1] - c[y1, x0] + c[y0, x0]


@functools.lru_cache(maxsize=None)
def apron_own(size):
    """Точки атласа фартука оригинала, которые не делит ни другой треугольник тела, ни шляпа (цвет ткани)."""
    e, h = _orig_edit(gl.BODY), _orig_edit(gl.HAT)
    apron = apron_rows(e)
    rows = np.setdiff1d(np.concatenate([gl.section_rows(e, i) for i in ATLAS_SECTIONS]), apron)
    return _mask(e, apron, size) & ~_mask(e, rows, size) & ~_mask(h, np.arange(len(h.tris)), size)


def apron_pieces(edit):
    """Строки всех кусков на костях качания фартука (сам фартук в секции 0 и подкладка в секции 3)."""
    bones = _bones(edit, APRON_BONES)
    out = []
    for sec in range(len(edit.mesh.sections)):
        for piece in gl.components(edit, gl.section_rows(edit, sec)):
            if _weights(edit, np.unique(edit.tris[piece]))[:, bones].sum(1).mean() > 0.5:
                out.append(piece)
    return np.sort(np.concatenate(out))


def shide_layout(orig):
    """Две полоски сидэ на фартуке оригинала: положения, нормали, треугольники, развёртки, кости и веса.
    Кромки звеньев лежат на строках вершин фартука, верхняя — на SHIDE_TUCK выше его кромки (под жгутом). Между
    строками фартук гнётся костями качания (верх — на Spine, ниже — на C_*DragJoint*), и точка внутри треугольника
    с усреднёнными весами ушла бы сквозь него; на ребре строки веса соседних вершин почти одинаковы."""
    P = orig.P.astype('f8')
    N = unpack_normals(orig.T).astype('f8')
    W = _weights(orig, np.arange(len(P)))
    lines = apron_lines(orig)
    mids = _layout()
    edge = []           # [полоска][кромка][левый/правый] -> (точка, нормаль, веса, вторая развёртка)
    for k in range(2):
        rows = []
        for j in range(SHIDE_LINKS + 1):
            pair = []
            for y in (mids[k, j] - SHIDE_W / 2, mids[k, j] + SHIDE_W / 2):
                a, b, t = _on_line(P, lines[j], y)
                tw = min(max(t, 0.0), 1.0)
                q = P[a] * (1 - t) + P[b] * t
                if j == 0:
                    q = q + np.array([0.0, 0.0, SHIDE_TUCK])
                pair.append((q, _unit(N[a] * (1 - tw) + N[b] * tw), W[a] * (1 - tw) + W[b] * tw,
                             orig.UV[a, 2:4] * (1 - tw) + orig.UV[b, 2:4] * tw))
            rows.append(pair)
        edge.append(rows)
    # бумага: v — см вдоль полоски сверху (по внешней кромке), u — поперёк, от внешней кромки; полоски зеркальны
    along = np.array([[np.linalg.norm(edge[k][j][0][0] - edge[k][j - 1][0][0]) if j else 0.0
                       for j in range(SHIDE_LINKS + 1)] for k in range(2)]).cumsum(1)
    pos, nrm, paper, uv1, wts, strip, front, tri = [], [], [], [], [], [], [], []
    for k in range(2):
        for is_front, gap in ((True, GAP_FRONT), (False, GAP_BACK)):
            base = len(pos)
            for j in range(SHIDE_LINKS + 1):
                for e, (q, n, w, u1) in enumerate(edge[k][j]):
                    pos.append(q + n * gap)
                    nrm.append(n if is_front else -n)
                    paper.append((SHIDE_W * (e if k == 0 else 1 - e), along[k, j]))
                    uv1.append(u1)
                    wts.append(w)
                    strip.append(k)
                    front.append(is_front)
            for j in range(SHIDE_LINKS):
                l0, r0, l1, r1 = (base + 2 * j, base + 2 * j + 1, base + 2 * j + 2, base + 2 * j + 3)
                tri += [(l0, l1, r0), (r0, l1, r1)]
    pos, nrm, tri = np.array(pos), np.array(nrm), np.array(tri, 'i8')
    # обход наружу: векторное произведение рёбер — по нормали своей стороны
    cross = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    flip = (cross * nrm[tri[:, 0]]).sum(1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    W = np.array(wts)
    bones = np.argsort(-W, axis=1, kind='stable')[:, :4]
    weights = np.take_along_axis(W, bones, 1)
    weights /= weights.sum(1, keepdims=True)
    paper = np.array(paper)
    return Shide(pos, nrm, tri, paper / 2048, paper, np.array(uv1), bones, weights, np.array(strip), np.array(front))


def belt_stock(orig):
    """Запас под сидэ: свободные вершины штанов под фартуком (секция 0 без самого фартука), самые высокие первыми —
    дыра от забранных вершин ляжет под самый пояс, куда фартук открывает меньше всего."""
    v = gl.section_verts(orig, APRON_SECTION)
    v = v[gl.hidden(gl.BODY)[v] & ~np.isin(v, orig.tris[apron_rows(orig)])]
    v = v[np.argsort(-orig.P[v, 2], kind='stable')]
    return gl.Stock.of(orig, v)


# --- сборка меша ----------------------------------------------------------------------------------------------------

@dataclass
class Belt:
    parts: Parts
    shift_verts: np.ndarray   # вершины обхвата
    shift: np.ndarray         # [n, 3] их сдвиг, см
    moved: np.ndarray         # вершины обхвата, которые сдвинулись
    shide: Shide
    stock: object             # свободный запас основы, в который легли сидэ
    rest: object              # что от него осталось (placed_verts, placed_rows — где сидэ)
    taken: np.ndarray         # все забранные вершины запаса (сидэ и схлопнутые)
    spent_rows: np.ndarray    # строки, что ссылались на забранные вершины (сидэ, латка, вырожденные)
    patch_rows: np.ndarray    # латка дыры
    orphans: np.ndarray       # вершины только латки: развёртка — как у соседки по латке

    @property
    def placed_verts(self):
        return self.rest.placed_verts

    @property
    def placed_rows(self):
        return self.rest.placed_rows


def _collapse(orig, used, rows):
    """Латка: строки rows оригинала (ссылались на забранные вершины used), где каждая забранная вершина стянута к
    ближайшей по рёбрам оставшейся (при равенстве — ближайшей в пространстве). Рёбра меша не пересекают швов
    развёртки, так что стянутые треугольники лежат на одном острове развёртки. Обход — как у строк оригинала.
    -> треугольники [q, 3] без вырожденных и повторов."""
    P = orig.P.astype('f8')
    T = orig.tris[rows].astype('i8')
    nb = {}
    for a, b, c in T.tolist():
        for x, y in ((a, b), (b, c), (c, a)):
            nb.setdefault(x, set()).add(y)
            nb.setdefault(y, set()).add(x)
    pending = set(used.tolist()) & set(nb)
    target = {v: v for v in nb if v not in pending}
    while pending:
        step = {}
        for y in sorted(pending):
            near = [target[x] for x in nb[y] if x in target]
            if near:
                step[y] = min(near, key=lambda t: (float(np.linalg.norm(P[y] - P[t])), t))
        if not step:
            raise ValueError('забранные вершины не связаны с оставшимися: дыру под фартуком нечем залатать')
        target.update(step)
        pending -= set(step)
    M = np.vectorize(target.get)(T)
    M = M[(M[:, 0] != M[:, 1]) & (M[:, 1] != M[:, 2]) & (M[:, 0] != M[:, 2])]
    # сзади у кромки штанов двойной слой (подгиб): его изнанка стягивается на те же вершины, что и лицо, и
    # смотрит внутрь — остаётся только лицо
    face = -np.cross(P[M[:, 1]] - P[M[:, 0]], P[M[:, 2]] - P[M[:, 0]])
    N = unpack_normals(orig.T[M.ravel()]).astype('f8').reshape(-1, 3, 3).sum(1)
    M = M[(face * N).sum(1) > 0]
    _, first = np.unique(np.sort(M, axis=1), axis=0, return_index=True)
    return M[np.sort(first)]


def _reflect_orphans(orig, patch, orphans):
    """Развёртка [k, 2] для сирот латки (вершин, которые рисует только латка: бывшая кромка штанов под поясом).
    С родной развёрткой латка легла бы на всё место забранных в атласе (бумаге негде лечь), стянутая к соседке —
    вытянула бы ткань полосами. Поэтому родная точка сироты отражается через прямую нижнего кольца в атласе (две
    ближайшие его вершины): латка берёт зеркало ткани штанов под кольцом с той же плотностью."""
    P = orig.P.astype('f8')
    U = orig.UV[:, 0:2].astype('f8')
    orph = set(orphans.tolist())
    nb = {}
    for a, b, c in patch.tolist():
        for x, y in ((a, b), (b, c), (c, a)):
            nb.setdefault(x, set()).add(y)
            nb.setdefault(y, set()).add(x)
    ring = sorted(v for v in nb if v not in orph)
    out = []
    for v in orphans.tolist():
        low = [w for w in nb[v] if w not in orph and P[w, 2] < P[v, 2] - RING_DROP] or \
              [w for w in nb[v] if w not in orph]
        a = min(low, key=lambda w: (float(np.linalg.norm(U[w] - U[v])), w))
        cand = [w for w in ring if w != a and P[w, 2] < P[v, 2] - RING_DROP and np.linalg.norm(U[w] - U[a]) > 1e-4]
        if not cand:
            out.append(U[a])
            continue
        b = min(cand, key=lambda w: (float(np.linalg.norm(U[w] - U[a])), w))
        d = _unit(U[b] - U[a])
        foot = U[a] + ((U[v] - U[a]) @ d) * d
        out.append(2 * foot - U[v])
    return np.array(out).reshape(-1, 2)


def _own_adjacency(t):
    """Соседство «открытый край» (как у новых треугольников gear_lib.fill_stock)."""
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    return np.stack([a, b, c, a, b, b, c, c, a, a, b, c], 1).astype('u2')


def _build(edit, orig, sh, uv0):
    """Валик, сидэ sh с развёрткой uv0 и латка дыры в edit. ValueError до любой записи, если пояс в основе уже изменён
    или запас под сидэ занят."""
    parts = belt_parts(orig)
    bv = parts.band
    if any(not np.array_equal(getattr(edit, k)[bv], getattr(orig, k)[bv]) for k in ('P', 'T', 'SK', 'UV', 'PM')):
        raise ValueError('пояс в основе уже изменён (валик уже собран или пояс занят другой вещью)')
    verts, shift = rope_shift(orig, parts)
    free = gl.stock_left(edit, orig, belt_stock(orig))
    P0 = edit.P.copy()
    rest = gl.fill_stock(edit, free, sh.pos, sh.nrm, sh.tris, uv0, sh.uv1,
                         bones=[list(b) for b in sh.bones], weights=sh.weights)
    taken = np.setdiff1d(free.verts, rest.verts)
    spent = np.where(np.isin(orig.tris, taken).any(1))[0]
    dead = np.setdiff1d(spent, rest.placed_rows)
    # латка — в вырожденные строки забранных: так дыра закрывается без лишних вершин запаса
    patch = _collapse(orig, taken, spent)
    if len(patch) > len(dead):
        raise ValueError(f'латке нужно {len(patch)} строк, свободно {len(dead)}')
    prow = dead[:len(patch)]
    edit.tris[prow] = patch.astype(edit.tris.dtype)
    edit.adj[prow] = _own_adjacency(patch)
    t = edit.tris
    live = ~((t[:, 0] == t[:, 1]) & (t[:, 1] == t[:, 2]))
    live[prow] = False
    pv = np.unique(patch)
    orphans = pv[~np.isin(pv, t[live])]
    uv = _reflect_orphans(orig, patch, orphans)
    # у шва посередине спереди отражение выходит за остров развёртки на пару точек: такие сироты — на ближайшую
    # точку ткани штанов или забранного
    live[rest.placed_rows] = False
    sec0 = np.zeros(len(t), bool)
    sec0[gl.section_rows(orig, 0)] = True
    cloth = _mask(orig, np.where(live & sec0)[0], 2048) | _mask(orig, spent, 2048)
    inner = ~dilate(~cloth, ORPHAN_INSET)
    xy = np.clip(np.floor(uv * 2048).astype(int), 0, 2047)
    out = ~inner[xy[:, 1], xy[:, 0]]
    if out.any():
        pts = np.argwhere(inner)[:, ::-1] + 0.5
        for i in np.where(out)[0]:
            uv[i] = pts[np.argmin(((pts - uv[i] * 2048) ** 2).sum(1))] / 2048
    edit.UV[orphans, 0:2] = uv.astype('<f2').astype(edit.UV.dtype)     # буфер развёрток — 16-битные числа
    moved = verts[np.linalg.norm(shift, axis=1) > 0]
    edit.P[verts] = (P0[verts].astype('f8') + shift).astype('f4')
    gl.recompute_frames(edit, moved)
    _orphan_tangents(edit, orphans)
    return Belt(parts, verts, shift, moved, sh, free, rest, taken, spent, prow, orphans)


def _orphan_tangents(edit, orphans):
    """Касательные и знак бинормали сирот латки — под их новую (отражённую) развёртку, иначе карта нормалей на латке
    читается в чужом базисе. Нормали остаются прежними: по форме стянутой латки (gl.recompute_frames) часть граней
    получила бы нормаль внутрь."""
    t = edit.tris[np.isin(edit.tris, orphans).any(1)].astype('i8')
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    fr = tangent_frames(edit.P, edit.UV[:, :2], t, unpack_normals(edit.T))
    edit.T[orphans, 0:3] = fr[orphans, 0:3]
    edit.T[orphans, 7] = fr[orphans, 7]


@dataclass(frozen=True)
class Paper:
    """Место бумаги в атласе 2048: левый верхний угол полоски (x0, y0), d точек на см вдоль полоски и
    d · PAPER_ASPECT поперёк; lying — длина полоски вдоль столбцов атласа (x), иначе вдоль строк (y). folds — сгибы
    зигзага, см от верха полоски."""
    x0: int
    y0: int
    d: float
    lying: bool
    width: float
    length: float
    folds: tuple

    def px(self, u, v):
        """(x, y) в точках атласа 2048 для (поперёк, вдоль) полоски, см."""
        a, b = np.asarray(u, 'f8') * self.du, np.asarray(v, 'f8') * self.d
        return (self.x0 + b, self.y0 + a) if self.lying else (self.x0 + a, self.y0 + b)

    @property
    def du(self):
        return self.d * PAPER_ASPECT

    def uv(self, u, v):
        x, y = self.px(u, v)
        return np.stack([x, y], -1) / 2048

    def rect(self, pad=PAPER_PAD):
        """(x0, y0, x1, y1) закрашиваемых точек атласа 2048: полоска и pad точек вокруг."""
        w, h = int(np.ceil(self.width * self.du)), int(np.ceil(self.length * self.d))
        if self.lying:
            w, h = h, w
        return self.x0 - pad, self.y0 - pad, self.x0 + w + pad, self.y0 + h + pad


@functools.lru_cache(maxsize=None)
def visible_mask(size=2048):
    """Точки атласа под видимыми треугольниками тела (секции 0–4) и шляпы — по gl.hidden."""
    e, h = _orig_edit(gl.BODY), _orig_edit(gl.HAT)
    hb, hh = gl.hidden(gl.BODY), gl.hidden(gl.HAT)
    rows = np.concatenate([gl.section_rows(e, i) for i in ATLAS_SECTIONS])
    return _mask(e, rows[(~hb[e.tris[rows]]).any(1)], size) | _mask(h, np.where((~hh[h.tris]).any(1))[0], size)


@functools.lru_cache(maxsize=None)
def paper_layout():
    """Место бумаги в атласе по оригиналу: целиком под забранными треугольниками штанов; блок BC7 с краской и кольцо
    блоков вокруг не задевает ни один рисуемый треугольник тела (с латкой, без сидэ) или шляпы. Из мест с
    наибольшей плотностью берётся самое далёкое от видимых треугольников: краска дольше не смешивается с ними
    на уровнях текстуры."""
    orig, hat = _orig_edit(gl.BODY), _orig_edit(gl.HAT)
    sh = shide_layout(orig)
    e = gl.Edit.load(gl.ORIG, gl.BODY)
    res = _build(e, orig, sh, sh.uv0)
    rows = np.concatenate([gl.section_rows(e, i) for i in ATLAS_SECTIONS])
    t = e.tris[rows]
    rows = np.setdiff1d(rows[~((t[:, 0] == t[:, 1]) & (t[:, 1] == t[:, 2]))], res.placed_rows)
    drawn = _mask(e, rows, 2048) | _mask(hat, np.arange(len(hat.tris)), 2048)
    free = _integral(_mask(orig, res.spent_rows, 2048) & ~drawn)
    dirty = _integral(_ring(_pool(drawn, 4)))
    vis = _integral(visible_mask(2048))
    length = float(sh.paper[:, 1].max())
    folds = tuple(float(v) for v in np.unique(np.round(sh.paper[sh.strip == 0, 1], 6))[1:-1])
    for d in np.arange(PAPER_D_MAX, PAPER_D_MIN - 1e-9, -PAPER_D_STEP):
        best = None
        for lying in (True, False):
            pp = Paper(0, 0, float(d), lying, SHIDE_W, length, folds)
            _, _, w, h = pp.rect(0)
            w, h = w + 2 * PAPER_PAD, h + 2 * PAPER_PAD
            full = free[h:, w:] - free[:-h, w:] - free[h:, :-w] + free[:-h, :-w] == w * h
            for y, x in np.argwhere(full).tolist():
                if _box_sum(dirty, y // 4, x // 4, (y + h - 1) // 4 + 1, (x + w - 1) // 4 + 1):
                    continue
                lo, hi = 0, 512          # зазор до видимых: наибольший r, при котором рамка + r пуста
                while lo < hi:
                    r = (lo + hi + 1) // 2
                    if _box_sum(vis, max(y - r, 0), max(x - r, 0), min(y + h + r, 2048), min(x + w + r, 2048)):
                        hi = r - 1
                    else:
                        lo = r
                key = (lo, -y, -x)
                if best is None or key > best[0]:
                    best = (key, Paper(x + PAPER_PAD, y + PAPER_PAD, float(d), lying, SHIDE_W, length, folds))
        if best is not None:
            return best[1]
    raise ValueError('под забранными треугольниками штанов нет места под бумагу сидэ')


def paper_mask(size=2048):
    """Точки атласа size × size, которые красит бумага сидэ."""
    x0, y0, x1, y1 = paper_layout().rect()
    m = np.zeros((2048, 2048), bool)
    m[y0:y1, x0:x1] = True
    f = size // 2048
    return np.kron(m, np.ones((f, f), bool)) if f > 1 else m


def apply(edit, orig=None):
    """Валик, сидэ и латка в меше edit (Raiden_B основы); orig — тот же меш оригинала, по нему ищется всё строение.
    Ошибка ValueError до любой записи в edit, если пояс в основе уже изменён или запас под сидэ занят."""
    orig = _orig_edit(gl.BODY) if orig is None else orig
    sh = shide_layout(orig)
    pp = paper_layout()
    return _build(edit, orig, sh, pp.uv(sh.paper[:, 0], sh.paper[:, 1]))


# --- краска ---------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _noise_table(seed, n=4096):
    return np.random.default_rng(seed).random(n)


def _noise1(x, seed):
    """Гладкий шум 0..1 по x (период 4096)."""
    t = _noise_table(seed)
    i = np.floor(x).astype('i8')
    f = _smooth(x - i)
    return t[i % len(t)] * (1 - f) + t[(i + 1) % len(t)] * f


def _straw(phase, along, seed):
    """Солома, уложенная полосами: phase — номер полосы (дробная часть — поперёк неё), along — см вдоль полосы.
    -> (высота, см; яркость; затенение 0..1)."""
    k = np.floor(phase)
    x = phase - k
    lot = _noise_table(seed + 1)[k.astype('i8') % 4096]
    bump = np.sin(np.pi * x)
    fib = 0.5 + 0.5 * np.sin(2 * np.pi * (x * FIBERS + 0.6 * _noise1(along / 1.7 + 37 * lot, seed + 2) + lot))
    height = STRAND_DEPTH * bump ** 0.6 + FIBER_DEPTH * fib
    shade = ((GROOVE_DARK + (1 - GROOVE_DARK) * bump ** 0.5) * (1 + STRAND_VAR * (lot - 0.5) * 2)
             * (1 + FIBER_VAR * (fib - 0.5)))
    ao = AO_GROOVE + (AO_CREST - AO_GROOVE) * bump ** 0.4
    return height, shade, ao


def _band_scale(orig, parts):
    """См на единицу развёртки обхвата вдоль u и вдоль v (по рёбрам полосы оригинала)."""
    t = orig.tris[parts.band_rows].astype('i8')
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    d3 = np.linalg.norm(orig.P[e[:, 0]].astype('f8') - orig.P[e[:, 1]], axis=1)
    du = np.abs(orig.UV[e[:, 0], 0] - orig.UV[e[:, 1], 0]).astype('f8')
    dv = np.abs(orig.UV[e[:, 0], 1] - orig.UV[e[:, 1], 1]).astype('f8')
    hor, ver = dv * 2048 < 1, du * 2048 < 1
    return float(np.median(d3[hor] / du[hor])), float(np.median(d3[ver] / dv[ver]))


def band_coords(orig, parts, size):
    """Для атласа size × size: s — см вдоль обхвата, h — см поперёк от верхней губы, inside — точки обхвата."""
    cu, cv = _band_scale(orig, parts)
    uv = orig.UV[parts.band, :2]
    x = (np.arange(size) + 0.5) / size
    s = np.broadcast_to((x - uv[:, 0].min()) * cu, (size, size))
    h = np.broadcast_to(((x - uv[:, 1].min()) * cv)[:, None], (size, size))
    return s, h, _mask(orig, parts.band_rows, size)


def _fields(orig, parts, tails):
    """Острова краски: (строки, поле (u, v) -> (высота, яркость, затенение), см на единицу u, см на единицу v)."""
    cu, cv = _band_scale(orig, parts)
    uv = orig.UV[parts.band, :2]
    u0, v0 = float(uv[:, 0].min()), float(uv[:, 1].min())
    span = float(np.ptp(uv[:, 1])) * cv

    def rope(u, v):
        s, h = (u - u0) * cu, (v - v0) * cv
        height, shade, ao = _straw((s + COIL_SLANT * h) / COIL_PITCH, h, NOISE_SEED)
        lip = np.sin(np.pi * np.clip(h / span, 0, 1)) ** 0.5
        return height, shade, ao * (AO_LIP + (1 - AO_LIP) * lip)

    out = [(parts.band_rows, rope, cu, cv)]
    islands = _islands(orig, parts.knot_rows)
    if tails == 'straw':
        islands += _islands(orig, parts.tail_rows)
    for n, rows in enumerate(islands):
        out.append((rows,) + _bundle(orig, rows, NOISE_SEED + 10 * (n + 1)))
    return out


def _bundle(orig, rows, seed):
    """Солома пучками вдоль высоты тела на острове rows: направление «вниз» в развёртке — по наклону z от (u, v)."""
    v = np.unique(orig.tris[rows])
    uv = orig.UV[v, :2].astype('f8')
    P = orig.P[v].astype('f8')
    A = np.c_[uv, np.ones(len(v))]
    grad = np.linalg.lstsq(A, P[:, 2], rcond=None)[0][:2]
    down = -_unit(grad)
    across = np.array([-down[1], down[0]])
    t = orig.tris[rows].astype('i8')
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    d3 = np.linalg.norm(orig.P[e[:, 0]].astype('f8') - orig.P[e[:, 1]], axis=1)
    d2 = np.linalg.norm(orig.UV[e[:, 0], :2].astype('f8') - orig.UV[e[:, 1], :2], axis=1)
    ok = d2 > 1e-6
    c = float(np.median(d3[ok] / d2[ok]))
    o = uv.min(0)

    def field(u, vv):
        d = np.stack([u - o[0], vv - o[1]], -1) * c
        q = d[..., 0] * across[0] + d[..., 1] * across[1]
        r = d[..., 0] * down[0] + d[..., 1] * down[1]
        return _straw(q / BUNDLE_W + 0.15 * np.sin(r / 3.0), r, seed)

    return field, c, c


def straw_mask(size=2048):
    """Точки атласа конуса шляпы (самый крупный кусок шляпы), которые не делит ни другой кусок шляпы, ни тело:
    гребень и талисманы красят только забранные куски каркаса, а точки опалённой шляпы исключены, так что цвет
    соломы от вещей на шляпе не зависит."""
    return _straw_mask(size)


@functools.lru_cache(maxsize=None)
def _straw_mask(size):
    e, h = _orig_edit(gl.BODY), _orig_edit(gl.HAT)
    pieces = gl.components(h, np.arange(len(h.tris)))
    other = np.concatenate(pieces[1:])
    rows = np.concatenate([gl.section_rows(e, i) for i in ATLAS_SECTIONS])
    m = _mask(h, pieces[0], size) & ~_mask(h, other, size) & ~_mask(e, rows, size)
    fp = gear_scorch.footprint()
    fp = gl.pool_mask(fp, size) if size <= 2048 else np.kron(fp, np.ones((size // 2048,) * 2, bool))
    return m & ~fp


def straw_color(diff):
    """Медиана RGBA конуса шляпы в картинке Raiden_B_DIFF (основы)."""
    a = np.asarray(diff.convert('RGBA')).astype('f8')
    return np.median(a[straw_mask(a.shape[0])], axis=0)


def _rope_rows(orig, tails=TAILS):
    parts = belt_parts(orig)
    return np.concatenate([parts.band_rows, parts.knot_rows] + ([parts.tail_rows] if tails == 'straw' else []))


def rope_mask(orig, size=2048, tails=TAILS):
    """Точки атласа жгута: обхват, узел и, если соломой, концы."""
    return _mask(orig, _rope_rows(orig, tails), size)


def painted_mask(orig, size, tails=TAILS):
    """Точки атласа size × size, которые пишет paint: жгут с разгоном в пустое место и бумага сидэ. Где ляжет
    разгон, от цвета не зависит, поэтому он считается на пустой картинке."""
    rope = rope_mask(orig, size, tails)
    filled = gl.bleed(np.zeros((size, size, 1)), rope, _bleed_covered(orig, size, tails), BLEED_PX * size // 2048)
    return filled | paper_mask(size)


def belt_mask(orig, tails=TAILS):
    """Маска вещи на атласе 2048: точки, которые пишет paint в Diff (2048) и Norm (4096, точка маски — если задета
    хоть одна из 2 × 2 под ней)."""
    return painted_mask(orig, 2048, tails) | gl.pool_mask(painted_mask(orig, 4096, tails), 2048)


def cloth_color(diff):
    """Медиана RGBA ткани фартука (его собственных точек) в картинке Raiden_B_DIFF основы."""
    a = np.asarray(diff.convert('RGBA')).astype('f8')
    return np.median(a[apron_own(a.shape[0])], axis=0)


def _paint_paper(a, name, pp, cloth):
    """Бумага сидэ в картинке a (RGBA, f8): чуть светлее и холоднее ткани cloth, серо-голубая кромка, грани
    зигзага через одну темнее, тень под сгибами; в Norm — ровная нормаль."""
    size = a.shape[0]
    f = size // 2048
    x0, y0, x1, y1 = pp.rect()
    ys, xs = np.mgrid[y0 * f:y1 * f, x0 * f:x1 * f]
    X, Y = (xs + 0.5) / f, (ys + 0.5) / f
    along, across = (X - pp.x0, Y - pp.y0) if pp.lying else (Y - pp.y0, X - pp.x0)
    u, v = across / pp.du, along / pp.d
    if name == 'Raiden_B_Norm':
        a[ys, xs, :3] = (128.0, 128.0, 255.0)
        return
    base = np.clip(np.asarray(cloth[:3], 'f8') * PAPER_LIGHT + np.array(PAPER_COOL), 0, 255)
    folds = np.array(pp.folds)
    shade = np.array(PAPER_FACET)[np.searchsorted(folds, v) % 2]
    ao = np.full(v.shape, float(PAPER_AO))
    for fold in folds:
        dv = v - fold
        m = (dv >= 0) & (dv < FOLD_SHADOW)
        k = (1 - dv[m] / FOLD_SHADOW) ** 2
        shade[m] *= 1 - (1 - FOLD_DARK) * k
        ao[m] = PAPER_AO - (PAPER_AO - FOLD_AO) * k
    # до кромки в точках своего направления; за краем полоски (поля краски) — тоже кромка
    edge = np.minimum(np.minimum(u, pp.width - u) * pp.du, np.minimum(v, pp.length - v) * pp.d) * f < EDGE_PX * f
    rgb = base[None, None] * shade[..., None]
    rgb[edge] *= np.array(EDGE_TINT)
    a[ys, xs, :3] = rgb
    a[ys, xs, 3] = ao


def paint(images, orig, parts, straw, cloth, tails=TAILS):
    """images: {'Raiden_B_DIFF': ..., 'Raiden_B_Norm': ...} — верхние уровни основы -> новые картинки.
    Diff: солома цвета straw (RGBA), витки — яркостью и затенением в A; Norm: рельеф витков и соломин,
    наклон нормали — минус градиент высоты по точкам атласа (так у родной карты: проверено по затенению A).
    Бумага сидэ — в своём месте атласа (paper_layout), цвет — от ткани фартука cloth."""
    pp = paper_layout()
    out = {}
    fields = _fields(orig, parts, tails)
    for name, img in images.items():
        size = img.size[0]
        a = np.asarray(img.convert('RGBA')).astype('f8').copy()
        painted = np.zeros((size, size), bool)
        for rows, field, cu, cv in fields:
            m = _mask(orig, rows, size)
            ys, xs = np.nonzero(m)
            u, v = (xs + 0.5) / size, (ys + 0.5) / size
            if name == 'Raiden_B_DIFF':
                _, shade, ao = field(u, v)
                a[ys, xs, :3] = np.asarray(straw[:3])[None] * (shade / shade.mean())[:, None]
                a[ys, xs, 3] = 255 * ao
            elif name == 'Raiden_B_Norm':
                du = dv = 0.5 / size
                gx = (field(u + du, v)[0] - field(u - du, v)[0]) / (2 * du * cu)
                gy = (field(u, v + dv)[0] - field(u, v - dv)[0]) / (2 * dv * cv)
                n = _unit(np.stack([-gx, -gy, np.ones_like(gx)], 1))
                a[ys, xs, :3] = np.round(n * 127.5 + 127.5)
            else:
                raise ValueError(f'{name}: краска пояса только в Raiden_B_DIFF и Raiden_B_Norm')
            painted |= m
        gl.bleed(a, painted, _bleed_covered(orig, size, tails), BLEED_PX * size // 2048)
        _paint_paper(a, name, pp, cloth)
        out[name] = Image.fromarray(np.clip(np.round(a), 0, 255).astype('u1'))
    return out


# --- пакет и лист ---------------------------------------------------------------------------------------------------

def build(out, base):
    """Пакет base -> out того же размера: валик и сидэ в меше Raiden_B, краска пояса в Raiden_B_DIFF и _Norm."""
    pkg = Package.load(base)
    orig = _orig_edit(gl.BODY)
    edit = gl.Edit.load(pkg, gl.BODY)
    res = apply(edit, orig)
    edit.write()
    src = gl.read_textures(pkg, ('Raiden_B_DIFF', 'Raiden_B_Norm'))
    images = paint(src, orig, res.parts, straw_color(src['Raiden_B_DIFF']), cloth_color(src['Raiden_B_DIFF']))
    blocks = gl.write_textures(pkg, images)
    gl.save_package(pkg, out)
    gl.assert_package_ok(out, base)
    mask = gl.save_mask(KEY, belt_mask(orig), os.path.dirname(os.path.abspath(out)))
    sz = np.linalg.norm(res.shift[np.isin(res.shift_verts, res.moved)], axis=1)
    print(f'валик: сдвинуто вершин обхвата {len(res.moved)} из {len(res.parts.band)}, '
          f'сдвиг {sz.min():.2f}–{sz.max():.2f} см')
    print(f'сидэ: вершин {len(res.placed_verts)}, треугольников {len(res.placed_rows)}; забрано из запаса '
          f'{len(res.taken)} вершин (z {orig.P[res.taken, 2].min():.1f}–{orig.P[res.taken, 2].max():.1f} см), '
          f'латка {len(res.patch_rows)} треугольников (вершин только латки {len(res.orphans)}), вырождено строк '
          f'{len(res.spent_rows) - len(res.placed_rows) - len(res.patch_rows)}; свободно в запасе '
          f'{len(gl.stock_left(edit, orig, belt_stock(orig)).verts)} вершин')
    pp = paper_layout()
    print(f'бумага: атлас {pp.rect()}, {pp.d:.2f} точки/см вдоль и {pp.du:.2f} поперёк, '
          f'{"длина по x" if pp.lying else "длина по y"}')
    print(f'краска: блоков BC7 {blocks}; маска {mask}')
    print(f'сохранено {out}: {os.path.getsize(out)} байт')
    return out


def _sketch_cell(size):
    img = Image.open(SKETCH).convert('RGB').crop(SKETCH_TILE)
    w, h = img.size
    k = min(size[0] / w, size[1] / h)
    img = img.resize((int(w * k), int(h * k)), Image.LANCZOS)
    cell = Image.new('RGB', size, (24, 26, 32))
    cell.paste(img, ((size[0] - img.size[0]) // 2, (size[1] - img.size[1]) // 2))
    return cell


def _culled(model, pose, yaw, pitch):
    """Модель без граней, повёрнутых от камеры (рендер листа рисует обе стороны, а ткань в игре односторонняя:
    у фартука для изнанки есть отдельная подкладка). Камера — как в render.Canvas."""
    P = model.posed(pose)[0]
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    rot = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    t = model.tris
    face = -np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    m = copy.copy(model)
    m.tris = t.copy()
    with np.errstate(all='ignore'):
        m.tris[(face @ rot.T)[:, 0] <= 0] = 0
    return m


def render_sheet(base, built, path=SHEET, title='Набор 1: пояс-жгут и сидэ (из собранного пакета)', size=(560, 560)):
    a, b = gl.Model(base), gl.Model(built)
    shots = [
        ('спереди', dict(yaw=0.0, center=CLOSE[0], scale=CLOSE[1])),
        ('3/4', dict(yaw=0.75, center=CLOSE[0], scale=CLOSE[1])),
        ('сбоку, узел', dict(yaw=np.pi / 2, center=CLOSE[0], scale=CLOSE[1])),
        ('сзади', dict(yaw=np.pi, center=CLOSE[0], scale=CLOSE[1])),
        ('руки вниз', dict(yaw=0.4, center=FULL[0], scale=FULL[1] * 1.6, pose=gl.POSES['arms_down'])),
    ]
    # под фартук: задние грани отсечены — ткань в игре односторонняя, а рендер листа рисует обе стороны
    under = [
        ('снизу-спереди, колени (knees)', dict(yaw=0.35, center=UNDER[0], scale=UNDER[1], pitch=-0.75,
                                               pose=gl.POSES['knees'])),
    ]
    for name in ('apron_30', 'apron_45', 'apron_up'):
        pose = SHEET_POSES[name]
        ang = -next(iter(pose.values()))[1]
        under.append((f'снизу-спереди, фартук поднят на {ang:.0f}°',
                      dict(yaw=0.35, center=UNDER[0], scale=UNDER[1], pitch=-0.75, pose=pose)))
    under.append((f'сбоку-снизу, фартук поднят на {LIFT:.0f}°', dict(yaw=1.2, center=SIDE_UNDER[0],
                                                                     scale=SIDE_UNDER[1], pitch=-0.6,
                                                                     pose=SHEET_POSES['apron_up'])))
    cells = [(_sketch_cell(size), 'эскиз: предмет 4'), (b.shot(0.0, *FULL, size=size), 'после, целиком')]
    for label, kw in shots:
        cells += [(a.shot(size=size, **kw), f'до: {label}'), (b.shot(size=size, **kw), f'после: {label}')]
    for label, kw in under:
        cut = dict(pose=kw.get('pose'), yaw=kw['yaw'], pitch=kw['pitch'])
        cells += [(_culled(a, **cut).shot(size=size, **kw), f'до: {label}'),
                  (_culled(b, **cut).shot(size=size, **kw), f'после: {label}')]
    return gl.sheet(cells, 4, path, title)


if __name__ == '__main__':
    built = build(OUT, gl.ORIG)
    print(f'лист: {render_sheet(gl.ORIG, built)}')
