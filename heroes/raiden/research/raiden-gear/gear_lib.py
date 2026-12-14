"""Общий код «Набора 1» Рейдена (турнирный костюм, CHAR_Raiden_B.xxx).

Меш тела и шляпы по имени, запас свободных вершин под новые детали, краска по блокам BC7, маски атласа,
проверки пакета, рендер с позой и упаковка тестового пункта меню переключателя. Всё правится внутри
объектов пакета: размер файла, сводка и таблицы не меняются (plans/set1-plan.md, «Общие ограничения»).

Модули из heroes/tremor/research/real-skin и tools/ берутся как есть, их файлы здесь не правятся.

Запуск: ../../../../.venv/bin/python gear_lib.py  ->  img/lib_check.jpg (оригинал спереди, сбоку, сзади и в позах)
"""
import functools
import hashlib
import json
import os
import shutil
import struct
import sys
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', 'tools'))
REAL_SKIN = os.path.abspath(os.path.join(HERE, '..', '..', '..', 'tremor', 'research', 'real-skin'))
for _path in (ROOT, REAL_SKIN):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import mkx_texture  # noqa: E402
import skinpatch  # noqa: E402
from build_set1_belt import write_blocks  # noqa: E402
from build_transplant import pack_skin  # noqa: E402
from donor import quat_mul, quat_rot, world_bones  # noqa: E402
from mkx_material import _tag_list  # noqa: E402
from mkx_package import EXPORT_COUNT_OFF, EXPORT_ENTRY, EXPORT_OFFSET_OFF, Package  # noqa: E402
from mkx_skelmesh import mesh_skeleton, read_mesh, read_streams  # noqa: E402
from render import Canvas, unpack_bones, unpack_normals  # noqa: E402
from slots import tangent_frames  # noqa: E402

ORIG = os.path.join(ROOT, 'backup', 'CHAR_Raiden_B.xxx')
CHAR = 'CHAR_Raiden_B.xxx'
# второй пакет набора: шляпа третьей вариации (Повелитель бурь) лежит не в костюме, а в общих ассетах Рейдена
SCRIPT_ORIG = os.path.join(ROOT, 'backup', 'Char_Raiden_B_ScriptAssets.xxx')
SCRIPT = 'Char_Raiden_B_ScriptAssets.xxx'
# третий пакет: экран выбора бойца надевает на превью третьей вариации свою копию той же шляпы
UI_ORIG = os.path.join(ROOT, 'backup', 'UI_PS_RAIDEN_SCRIPTASSETS.xxx')
UI = 'UI_PS_RAIDEN_SCRIPTASSETS.xxx'
BODY = 'Raiden_B'
HAT = 'Raiden_B_Hat_sk'
BUILD = os.path.join(HERE, 'build')
CACHE = os.path.join(BUILD, 'cache')
MASKS = os.path.join(BUILD, 'masks')
IMG = os.path.join(HERE, 'img')
TEXTURES = ('Raiden_B_DIFF', 'Raiden_B_Norm', 'Raiden_B_Pmsk')
ALLOWED = (BODY, HAT) + TEXTURES          # объекты, которые вещам набора разрешено менять
EYES_TEXTURE = 'Raiden_B_EyesMouth_Diff'
HAT_SOCKET = 'Hat_Attach'

# Пункт меню: отдельный набор, чтобы тестовые вещи не смешивались с расцветками соседней сессии
# (switcher/win/ui.cpp: строки набора — его skin.json с тем же "set", подпись строки — "palette_title").
HERO_ID, HERO_TITLE = 'Raiden', 'Рейден'
SET_ID, SET_TITLE = 'raiden-gear-set1-tests', 'Набор 1 — тест вещей'

# Видимость с 44 ракурсов (как в разведке): кадр 300 × 300 см вокруг точки на высоте 110 см
VIS_SIZE = 900                  # точек
VIS_SCALE = 3.0                 # точек на см
VIS_CENTER = (0.0, 0.0, 110.0)  # см
VIS_DEPTH = 0.6                 # см: вершина видна, если она не глубже ближайшей поверхности на столько
VIS_VERSION = 1

RECOLOR_VERSION = 1
RECOLOR_GAIN = (0.85, 1.0, 1.15)   # после перестановки каналов R, G, B <- B, R, G: сдвигаются и серые

POS_DECIMALS = 3          # см: вершины, совпадающие до 0,001 см, считаются одной точкой (швы развёртки)
NEW_POS_DECIMALS = 4      # то же для новых деталей, как в slots.fill_slot

SKIP_MATERIALS = ('EyeFilm', 'EyeLashes', 'HairTransparent')    # прозрачные слои не рисуются

# Углы в градусах. Знак «по умолчанию»: Arm — плюс опускает руку, минус поднимает; ForeArm — плюс сгибает
# локоть; UpLeg — плюс выносит бедро вперёд; Leg — плюс сгибает колено (голень назад)
POSES = {
    'arms_down': {'LeftArm': 55, 'RightArm': 55},
    'arms_up': {'LeftArm': -90, 'RightArm': -90},
    'elbows': {'LeftForeArm': 100, 'RightForeArm': 100},
    'knees': {'LeftUpLeg': 45, 'RightUpLeg': 45, 'LeftLeg': 100, 'RightLeg': 100},
    'bend': {'LeftArm': 45, 'RightArm': 45, 'LeftForeArm': 100, 'RightForeArm': 100,
             'LeftUpLeg': 45, 'RightUpLeg': 45, 'LeftLeg': 100, 'RightLeg': 100},
}


def _read(path):
    with open(path, 'rb') as f:
        return f.read()


def _package(pkg):
    return pkg if isinstance(pkg, Package) else Package.load(os.fspath(pkg))


def _orig_package(orig=ORIG):
    return _load_orig(os.path.abspath(orig))


# ключ кэша — полный путь: иначе вызовы () и (ORIG,) держали бы в памяти две копии пакета
@functools.lru_cache(maxsize=None)
def _load_orig(path):
    return Package.load(path)


@functools.lru_cache(maxsize=None)
def _orig_sha():
    return hashlib.sha256(_read(ORIG)).hexdigest()


def save_package(pkg, out, orig=ORIG):
    """Пакет того же размера, что оригинал orig: игра сверяет размер файла с X64TOC.txt."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    pkg.save(out, target_size=os.path.getsize(orig))
    return out


# --- меш ---

class Edit:
    """Изменяемые копии буферов одного меша; mesh и streams — состояние на момент загрузки.

    UV — n × 4 (первая развёртка в 0:2, вторая в 2:4). adj — n_tris × 12: сам треугольник, три пары
    «главного» ребра (рёбра 0-1, 1-2, 2-0) и три «главных» угла — вершины в тех же точках, по ним видеокарта
    сглаживает модель. Раскладка проверяется в load, а не предполагается."""

    def __init__(self, pkg, mesh, streams, names):
        self.pkg, self.mesh, self.streams, self.names = pkg, mesh, streams, names
        self.name = mesh.name
        n = streams['count']
        self.P = streams['positions'].astype('f4').copy()
        self.T = streams['tangents'].copy()
        self.SK = streams['skin'].copy()
        self.UV = streams['uv'][:n].astype('f4').copy()
        self.PM = streams['point_map'].astype('u2').copy()
        self.tris = np.array(mesh.indices, dtype='u2').reshape(-1, 3)
        self.adj = np.frombuffer(pkg.data, '<u2', streams['adjacency_count'],
                                 streams['adjacency_at']).reshape(-1, 12).copy()

    @classmethod
    def load(cls, pkg, mesh_name):
        """pkg — Package (правки пишутся в него) или путь к пакету."""
        pkg = _package(pkg)
        m = read_mesh(pkg, mesh_name)
        s = read_streams(pkg, m)
        n, rows = s['count'], len(m.indices) // 3
        if len(s['point_map']) != n:
            raise ValueError(f'{mesh_name}: карта точек на {len(s["point_map"])} вершин, а вершин {n}')
        # у тела и у шляпы блок развёрток записан дважды подряд, как у Тремора
        raw = np.frombuffer(pkg.data, '<u2', len(s['uv']) * 4, s['uv_at']).reshape(-1, 4)
        if len(raw) != 2 * n or not np.array_equal(raw[:n], raw[n:]):
            raise ValueError(f'{mesh_name}: буфер развёрток не из двух одинаковых блоков по {n} вершин')
        if s['adjacency_count'] != 12 * rows:
            raise ValueError(f'{mesh_name}: в буфере соседства {s["adjacency_count"]} номеров, ожидалось {12 * rows}')
        e = cls(pkg, m, s, mesh_skeleton(pkg, m)[0])
        if not np.array_equal(e.adj[:, :3], e.tris):
            raise ValueError(f'{mesh_name}: буфер соседства не начинается с самого треугольника')
        return e

    def write(self):
        d, s = self.pkg.data, self.streams

        def put(at, arr):
            b = arr.tobytes()
            d[at:at + len(b)] = b

        put(s['positions_at'], self.P.astype('<f4'))
        put(s['tangents_at'], self.T.astype('u1'))
        put(s['skin_at'], self.SK.astype('u1'))
        uv = self.UV.astype('<f2')
        put(s['uv_at'], uv)
        put(s['uv_at'] + uv.nbytes, uv)
        put(s['point_map_at'], self.PM.astype('<u2'))
        put(self.mesh.index_at, self.tris.astype('<u2'))
        put(s['adjacency_at'], self.adj.astype('<u2'))

    def chunk_of(self, verts):
        """Номер чанка каждой вершины."""
        verts = np.asarray(verts, 'i8')
        starts = np.array([c.base_vertex for c in self.mesh.chunks])
        ends = starts + np.array([c.rigid + c.soft for c in self.mesh.chunks])
        idx = np.searchsorted(starts, verts, side='right') - 1
        if (idx < 0).any() or (verts >= ends[np.maximum(idx, 0)]).any():
            raise ValueError(f'{self.name}: вершины вне чанков')
        return idx


def section_verts(edit, i):
    """Вершины чанка секции i (у Raiden_B и шляпы номер чанка = номер секции)."""
    ch = edit.mesh.chunks[edit.mesh.sections[i].chunk]
    return np.arange(ch.base_vertex, ch.base_vertex + ch.rigid + ch.soft)


def section_rows(edit, i):
    sec = edit.mesh.sections[i]
    return np.arange(sec.base_index // 3, sec.base_index // 3 + sec.triangles)


def main_bone(edit, verts):
    """Имя кости с наибольшим суммарным весом у вершин verts."""
    verts = np.asarray(verts, 'i8').ravel()
    bi, bw = unpack_bones(edit.SK[verts])
    w = np.zeros(len(edit.names))
    ci = edit.chunk_of(verts)
    for c in np.unique(ci):
        sel = ci == c
        bmap = np.array(edit.mesh.chunks[c].bone_map)
        for k in range(4):
            np.add.at(w, bmap[np.minimum(bi[sel, k], len(bmap) - 1)], bw[sel, k])
    return edit.names[int(w.argmax())]


def _position_groups(P, decimals=POS_DECIMALS):
    return np.unique(np.round(np.asarray(P, 'f8'), decimals), axis=0, return_inverse=True)[1].ravel()


def components(edit, rows):
    """Связные куски треугольников rows: соседи — треугольники с общей точкой по положению вершин (швы
    развёртки не разрывают кусок). Список массивов строк, крупные (по числу вершин) первыми."""
    rows = np.asarray(rows, 'i8').ravel()
    if not len(rows):
        return []
    t = edit.tris[rows].astype('i8')
    verts, inv = np.unique(t, return_inverse=True)
    g = _position_groups(edit.P[verts])[inv.ravel()].reshape(t.shape)
    parent = np.arange(g.max() + 1)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b, c in g.tolist():
        ra = find(a)
        for x in (b, c):
            rx = find(x)
            if rx != ra:
                parent[rx] = ra
    label = np.array([find(a) for a in g[:, 0].tolist()])
    pieces = [rows[label == lab] for lab in np.unique(label)]
    pieces.sort(key=lambda p: (-len(np.unique(edit.tris[p])), -len(p), int(p[0])))
    return pieces


def recompute_frames(edit, verts):
    """Нормали и касательные вершин verts по нынешней форме. Нормаль — по всем треугольникам вокруг точки,
    поэтому вершины verts в одной точке (швы развёртки) получают общую нормаль. Меняется только T[verts]:
    если сдвинут кусок, его неподвижную кромку стоит передать тоже."""
    verts = np.unique(np.asarray(verts, 'i8').ravel())
    if not len(verts):
        return
    P = edit.P.astype('f8')
    g = _position_groups(P)
    near = np.isin(edit.tris, np.where(np.isin(g, g[verts]))[0]).any(1)
    t = edit.tris[near].astype('i8')
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    # в буфере обход обратный: нормаль грани по обходу смотрит внутрь
    face = -np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    acc = np.zeros((g.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, g[t[:, k]], face)
    n = acc[g[verts]]
    ln = np.linalg.norm(n, axis=1)
    N = unpack_normals(edit.T).astype('f8')
    ok = ln > 1e-12
    N[verts[ok]] = n[ok] / ln[ok, None]
    own = edit.tris[np.isin(edit.tris, verts).any(1)].astype('i8')
    own = own[(own[:, 0] != own[:, 1]) & (own[:, 1] != own[:, 2]) & (own[:, 0] != own[:, 2])]
    edit.T[verts] = tangent_frames(edit.P, edit.UV[:, :2], own, N)[verts]


# --- шляпа на голове ---

def _rotator_quat(pitch, yaw, roll):
    """UE3: R = Yaw(Z) · Pitch(Y) · Roll(X), 65536 = 360°."""
    k = 2 * np.pi / 65536

    def ax(axis, ang):
        q = np.zeros(4)
        q[axis], q[3] = np.sin(ang / 2), np.cos(ang / 2)
        return q

    return quat_mul(quat_mul(ax(2, yaw * k), ax(1, -pitch * k)), ax(0, -roll * k))


def _socket(pkg, name):
    d = pkg.data
    for e in pkg.exports:
        if e.class_name != 'SkeletalMeshSocket':
            continue
        by = {x.name: x for x in _tag_list(pkg, e.offset)[0]}
        if 'm_SocketName' in by and pkg.names[struct.unpack_from('<i', d, by['m_SocketName'].value)[0]] == name:
            bone = pkg.names[struct.unpack_from('<i', d, by['BoneName'].value)[0]]
            loc = struct.unpack_from('<3f', d, by['m_RelativeLocation'].value) if 'm_RelativeLocation' in by else (0, 0, 0)
            rot = struct.unpack_from('<3i', d, by['m_RelativeRotation'].value) if 'm_RelativeRotation' in by else (0, 0, 0)
            return bone, np.array(loc, 'f8'), rot
    raise KeyError(f'в пакете нет сокета {name}')


def hat_socket(pkg):
    """(кость, R, t): шляпа в позе привязки тела, мир = R · вершина шляпы + t. Все вершины шляпы жёстко на
    кости Scale в начале координат, поэтому её меш и есть пространство сокета Hat_Attach на кости Head."""
    pkg = _package(pkg)
    names, parents, q, t = mesh_skeleton(pkg, read_mesh(pkg, BODY))
    wb, wq = world_bones(names, parents, q, t)
    bone, loc, rot = _socket(pkg, HAT_SOCKET)
    hq = wq[names.index(bone)]
    sq = quat_mul(hq, _rotator_quat(*rot))
    R = np.stack([quat_rot(sq, e) for e in np.eye(3)], axis=1)
    return bone, R, wb[bone] + quat_rot(hq, loc)


# --- скрытые вершины ---

_VISIBILITY = {}


def _views():
    out = []
    for pitch in (-0.9, -0.45, 0.0, 0.45, 0.9):
        n = 10 if abs(pitch) < 0.5 else 6
        out += [(2 * np.pi * k / n, pitch) for k in range(n)]
    return out + [(0.0, 1.45), (0.0, -1.45)]


def _compute_visibility(path):
    """Видна ли вершина хоть с одного ракурса: тело и шляпа на голове рисуются вместе, так что тело
    заслоняет шляпа, а шляпу — голова."""
    pkg = Package.load(path)
    m, hm = read_mesh(pkg, BODY), read_mesh(pkg, HAT)
    s, hs = read_streams(pkg, m), read_streams(pkg, hm)
    P, N, idx = s['positions'].astype('f4'), unpack_normals(s['tangents']), np.array(m.indices)
    _, R, t = hat_socket(pkg)
    vis, hvis = np.zeros(len(P), bool), np.zeros(len(hs['positions']), bool)
    hidx = np.array(hm.indices)
    with np.errstate(all='ignore'):        # matmul numpy 2.0 + Accelerate на macOS шлёт ложные предупреждения
        HP = (hs['positions'].astype('f8') @ R.T + t).astype('f4')
        HN = unpack_normals(hs['tangents']).astype('f8') @ R.T
        for yaw, pitch in _views():
            c = Canvas(VIS_SIZE, VIS_SIZE, VIS_CENTER, VIS_SCALE, yaw=yaw, pitch=pitch)
            c.draw(P, N, idx)
            c.draw(HP, HN, hidx)
            for pts, flag in ((P, vis), (HP, hvis)):
                scr = c.project(pts)
                x = np.clip(scr[:, 0].astype(int), 0, c.w - 1)
                y = np.clip(scr[:, 1].astype(int), 0, c.h - 1)
                best = np.full(len(pts), -1e9, 'f4')
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        best = np.maximum(best, c.depth[np.clip(y + dy, 0, c.h - 1), np.clip(x + dx, 0, c.w - 1)])
                flag |= scr[:, 2] >= best - VIS_DEPTH
    return {BODY: vis, HAT: hvis}


def _visibility():
    """Считается один раз по ORIG (около минуты) и лежит в build/cache/; ключ — SHA-256 оригинала."""
    if not _VISIBILITY:
        path = os.path.join(CACHE, f'visibility_v{VIS_VERSION}_{_orig_sha()[:16]}.npz')
        if not os.path.exists(path):
            vis = _compute_visibility(ORIG)
            os.makedirs(CACHE, exist_ok=True)
            tmp = f'{path}.{os.getpid()}.tmp'
            with open(tmp, 'wb') as f:
                np.savez(f, body=vis[BODY], hat=vis[HAT])
            os.replace(tmp, path)       # рядом могут читать другие процессы
        with np.load(path) as d:
            _VISIBILITY.update({BODY: d['body'].astype(bool), HAT: d['hat'].astype(bool)})
    return _VISIBILITY


@functools.lru_cache(maxsize=None)
def _orig_tris(mesh_name):
    return np.array(read_mesh(_orig_package(), mesh_name).indices, 'i8').reshape(-1, 3)


def hidden(mesh_name):
    """bool[n]: вершины оригинала, не видимые ни с одного из 44 ракурсов в позе привязки, у которых и все
    треугольники не видны (ни одной видимой вершины). Такие вершины можно забрать под новую деталь."""
    vis = _visibility()[mesh_name]
    tris = _orig_tris(mesh_name)
    busy = np.zeros(len(vis), bool)
    busy[tris[vis[tris].any(1)].ravel()] = True
    return ~vis & ~busy


def hidden_rows(mesh_name):
    """bool[n_tris]: треугольники оригинала без единой видимой вершины."""
    return ~_visibility()[mesh_name][_orig_tris(mesh_name)].any(1)


# --- запас свободных вершин и запись новых деталей ---

@dataclass(eq=False)
class Stock:
    """Запас под новые детали: вершины (порядок — очерёдность, в которой их забирают), строки треугольников,
    номера точек, которыми пользуются только эти вершины, чанк.

    Запас замкнут: каждый треугольник, ссылающийся на вершину запаса, — в tri_rows. sign — отпечаток буферов
    запаса в момент создания: если они с тех пор изменились (запас уже занят другой вещью), fill_stock
    откажет. placed_verts, placed_rows есть только у результата fill_stock: куда легли новые вершины
    (по порядку pos) и строки с новыми треугольниками (по порядку tris)."""
    verts: np.ndarray
    tri_rows: np.ndarray
    point_ids: list
    chunk: int
    sign: str = None
    placed_verts: np.ndarray = None
    placed_rows: np.ndarray = None

    def __post_init__(self):
        self.verts = np.asarray(self.verts, 'i8').ravel()
        self.tri_rows = np.asarray(self.tri_rows, 'i8').ravel()
        self.point_ids = [int(i) for i in self.point_ids]
        self.chunk = int(self.chunk)

    @classmethod
    def of(cls, edit, verts, rows=None):
        """Запас из вершин verts (номера или bool[n]) с отпечатком нынешнего состояния edit. rows — строки
        треугольников запаса; по умолчанию — все, что ссылаются на verts. Номера точек — те, что есть только
        у verts. Строить по оригиналу (Edit.load(ORIG, ...)), а свободное в основе брать через stock_left."""
        verts = np.asarray(verts)
        if verts.dtype == bool:
            verts = np.where(verts)[0]
        verts = verts.astype('i8').ravel()
        if not len(verts):
            raise ValueError('пустой запас')
        chunks = edit.chunk_of(verts)
        if (chunks != chunks[0]).any():
            raise ValueError(f'вершины запаса из разных чанков: {sorted(set(chunks.tolist()))}')
        if rows is None:
            rows = np.where(np.isin(edit.tris, verts).any(1))[0]
        outside = np.ones(len(edit.PM), bool)
        outside[verts] = False
        ids = sorted(set(edit.PM[verts].tolist()) - set(edit.PM[outside].tolist()))
        st = cls(verts, rows, ids, int(chunks[0]))
        _check_stock(edit, st)
        st.sign = _sign(edit, st.verts, st.tri_rows)
        return st


def _sign(edit, verts, rows):
    h = hashlib.sha1()
    for a, dt in ((verts, '<i8'), (rows, '<i8'), (edit.P[verts], '<f4'), (edit.T[verts], 'u1'),
                  (edit.SK[verts], 'u1'), (edit.UV[verts], '<f4'), (edit.PM[verts], '<u2'), (edit.tris[rows], '<u2')):
        h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
    return h.hexdigest()


def _row_sections(edit, rows):
    starts = np.array([s.base_index // 3 for s in edit.mesh.sections])
    order = np.argsort(starts)
    k = np.searchsorted(starts[order], rows, side='right') - 1
    sec = order[np.maximum(k, 0)]
    ends = starts[sec] + np.array([edit.mesh.sections[i].triangles for i in sec], 'i8')
    if (k < 0).any() or (rows >= ends).any():
        raise ValueError('строки запаса вне секций меша')
    return sec


def _check_stock(edit, st):
    if not 0 <= st.chunk < len(edit.mesh.chunks):
        raise ValueError(f'нет чанка {st.chunk}')
    ch = edit.mesh.chunks[st.chunk]
    lo, hi = ch.base_vertex, ch.base_vertex + ch.rigid + ch.soft
    if len(np.unique(st.verts)) != len(st.verts) or len(np.unique(st.tri_rows)) != len(st.tri_rows):
        raise ValueError('в запасе повторяются вершины или строки')
    if ((st.verts < lo) | (st.verts >= hi)).any():
        raise ValueError(f'вершины запаса вне чанка {st.chunk} ({lo}–{hi - 1})')
    if ((st.tri_rows < 0) | (st.tri_rows >= len(edit.tris))).any():
        raise ValueError('строки запаса вне буфера индексов')
    if st.sign is not None and st.sign != _sign(edit, st.verts, st.tri_rows):
        raise ValueError('запас уже занят или изменён после того, как его взяли: '
                         'возьмите свободный остаток через stock_left')
    if len(st.tri_rows):
        secs = set(_row_sections(edit, st.tri_rows).tolist())
        if len(secs) != 1 or edit.mesh.sections[secs.pop()].chunk != st.chunk:
            raise ValueError('строки запаса должны быть в одной секции его чанка')
    touching = np.where(np.isin(edit.tris, st.verts).any(1))[0]
    lost = np.setdiff1d(touching, st.tri_rows)
    if len(lost):
        raise ValueError(f'запас не замкнут: {len(lost)} треугольников вне запаса ссылаются на его вершины '
                         f'(строки {lost[:5].tolist()}…)')
    outside = np.ones(len(edit.PM), bool)
    outside[st.verts] = False
    own = set(edit.PM[st.verts].tolist()) - set(edit.PM[outside].tolist())
    if not set(st.point_ids) <= own:
        raise ValueError('номера точек запаса есть у вершин вне запаса или не у вершин запаса')


def _bone_index(edit, bone):
    if isinstance(bone, (int, np.integer)):
        if not 0 <= bone < len(edit.names):
            raise ValueError(f'нет кости с номером {bone}')
        return int(bone)
    if bone not in edit.names:
        raise ValueError(f'в скелете {edit.name} нет кости {bone}')
    return edit.names.index(bone)


def _skin_rows(edit, chunk, bones, weights, k):
    """Байты привязки (формат игры) и признак «больше одной кости» для каждой новой вершины."""
    if bones is None:
        raise ValueError('не заданы кости новых вершин')
    one = (str, int, np.integer)
    rows = [[bones]] * k if isinstance(bones, one) else [[b] if isinstance(b, one) else list(b) for b in bones]
    if len(rows) != k:
        raise ValueError(f'костей задано на {len(rows)} вершин, а вершин {k}')
    m = len(rows[0])
    if any(len(r) != m for r in rows) or not 1 <= m <= 4:
        raise ValueError(f'на вершину нужно от 1 до 4 костей, поровну у всех; задано {sorted({len(r) for r in rows})}')
    if weights is None:
        W = np.zeros((k, m))
        W[:, 0] = 1
    else:
        W = np.asarray(weights, 'f8').reshape(k, -1)
        if W.shape != (k, m) or not np.isfinite(W).all() or (W < 0).any():
            raise ValueError(f'веса — неотрицательные числа {k} × {m}')
    ch = edit.mesh.chunks[chunk]
    bmap = list(ch.bone_map)
    idx4, w4 = np.zeros((k, 4), 'i8'), np.zeros((k, 4), 'i8')
    multi = np.zeros(k, bool)
    for i in range(k):
        acc = {}
        for bone, w in zip(rows[i], W[i]):
            if w == 0:
                continue
            b = _bone_index(edit, bone)
            if b not in bmap:
                raise ValueError(f'кости {edit.names[b]} нет в карте костей чанка {chunk} '
                                 f'({", ".join(edit.names[x] for x in bmap)})')
            acc[bmap.index(b)] = acc.get(bmap.index(b), 0.0) + w
        if not acc:
            raise ValueError(f'у новой вершины {i} все веса нулевые')
        items = sorted(acc.items(), key=lambda kv: -kv[1])
        total = sum(w for _, w in items)
        q = [int(np.floor(w / total * 255)) for _, w in items]
        q[0] += 255 - sum(q)
        keep = [(b, x) for (b, _), x in zip(items, q) if x > 0]
        if len(keep) > ch.max_influences:
            raise ValueError(f'у новой вершины {i} {len(keep)} костей, а чанк {chunk} допускает {ch.max_influences}')
        for j, (b, x) in enumerate(keep):
            idx4[i, j], w4[i, j] = b, x
        multi[i] = len(keep) > 1
    return pack_skin(idx4, w4), multi


def _own_adjacency(t):
    """Соседство «открытый край»: рёбра и углы треугольника ссылаются на его же вершины."""
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    return np.stack([a, b, c, a, b, b, c, c, a, a, b, c], 1).astype('u2')


def _detach(edit, rows_taken, taken):
    """Треугольники вне забранных строк, у которых «главное» ребро или угол были на забранных вершинах,
    получают там открытый край: эти вершины уехали."""
    rows = np.setdiff1d(np.arange(len(edit.tris)), rows_taken)
    adj = edit.adj[rows]
    bad = np.isin(adj, taken)
    bad[:, :3] = False
    if not bad.any():
        return
    for k in range(3):             # пара вершин ребра заменяется целиком
        pair = bad[:, 3 + 2 * k] | bad[:, 4 + 2 * k]
        bad[:, 3 + 2 * k] = bad[:, 4 + 2 * k] = pair
    edit.adj[rows] = np.where(bad, _own_adjacency(edit.tris[rows]), adj)


def _half(a):
    """Как значения лягут в буфер развёрток (16-битные числа)."""
    return np.asarray(a, 'f4').astype('<f2').astype('f4')


def _plan(edit, st, k, q, need_soft, groups):
    """Какие вершины и строки запаса забрать: вершины — по порядку запаса (сначала мягкие, если новым
    вершинам нужно несколько костей), вместе со всеми вершинами запаса с тем же номером точки, пока хватает
    вершин, номеров точек и строк. Строки — все, что ссылаются на забранные вершины, плюс при нехватке
    строки запаса без вершин запаса. Так остаток запаса остаётся замкнутым."""
    ch = edit.mesh.chunks[st.chunk]
    soft_lo = ch.base_vertex + ch.rigid
    order = st.verts.tolist()
    in_stock = set(order)
    stock_ids = set(st.point_ids)
    pm = edit.PM
    members = {}
    for v in order:
        members.setdefault(int(pm[v]), []).append(v)
    touch = {v: [] for v in order}
    free_rows = []
    for r, t in zip(st.tri_rows.tolist(), edit.tris[st.tri_rows].tolist()):
        mine = set(t) & in_stock
        for v in mine:
            touch[v].append(r)
        if not mine:
            free_rows.append(r)
    soft_total = sum(v >= soft_lo for v in order)

    def short(have_v, have_soft, have_ids, have_rows):
        return (f'не влезает в запас: нужно {k} вершин (из них {need_soft} с несколькими костями), {q} треугольников, '
                f'{groups} номеров точек; есть {have_v} вершин ({have_soft} мягких), {have_rows} треугольников, '
                f'{have_ids} номеров точек')

    if k > len(order) or need_soft > soft_total or q > len(st.tri_rows) or groups > len(stock_ids):
        raise ValueError(short(len(order), soft_total, len(stock_ids), len(st.tri_rows)))
    taken, taken_set, rows_set, ids = [], set(), set(), set()
    soft = 0

    def take(v):
        nonlocal soft
        pid = int(pm[v])
        for u in members[pid]:
            if u not in taken_set:
                taken.append(u)
                taken_set.add(u)
                rows_set.update(touch[u])
                soft += u >= soft_lo
        if pid in stock_ids:
            ids.add(pid)

    def enough():
        return (len(taken) >= k and soft >= need_soft and len(ids) >= groups
                and len(rows_set) + len(free_rows) >= q)

    for v in order:
        if soft >= need_soft:
            break
        if v >= soft_lo and v not in taken_set:
            take(v)
    for v in order:
        if enough():
            break
        if v not in taken_set:
            take(v)
    if not enough():
        raise ValueError(short(len(order), soft_total, len(stock_ids), len(st.tri_rows)))
    rows = [r for r in st.tri_rows.tolist() if r in rows_set]
    rows += free_rows[:max(0, q - len(rows))]
    return np.array(taken, 'i8'), np.array(rows, 'i8'), sorted(ids), soft_lo


def fill_stock(edit, stock, pos, nrm, tris, uv0, uv1=None, bones=None, weights=None):
    """Пишет новую деталь на место вершин и треугольников запаса и возвращает свободный остаток запаса.

    pos, nrm — k × 3 (см, единичные нормали); tris — q × 3 номера в pos с обходом «наружу» (векторное
    произведение рёбер смотрит по нормали), в буфер они ложатся с обратным обходом, как у игры; uv0, uv1 —
    k × 2 (uv1=None — как uv0). bones — имя кости (или её номер в скелете edit.names) для всех вершин, либо
    по вершине: кость или список до 4 костей; weights — k × m (None — всё на первую кость). Кости — только из карты костей чанка
    запаса, иначе ValueError; вершины с несколькими костями ложатся только на мягкие вершины чанка.

    Забранные лишние вершины схлопываются в первую новую, лишние строки становятся вырожденными
    треугольниками; соседство новых и вырожденных треугольников и треугольников, что ссылались на
    забранные вершины, — «открытый край». Новым точкам достаются номера, которые были только у забранных
    вершин. Не влезло — ValueError до любой записи, edit не меняется."""
    pos = np.asarray(pos, 'f8')
    k = len(pos)
    if k == 0 or pos.shape != (k, 3):
        raise ValueError('pos — непустой массив k × 3')
    nrm = np.asarray(nrm, 'f8')
    tris = np.asarray(tris, 'i8').reshape(-1, 3)
    uv0 = np.asarray(uv0, 'f8')
    uv1 = uv0 if uv1 is None else np.asarray(uv1, 'f8')
    if nrm.shape != (k, 3) or uv0.shape != (k, 2) or uv1.shape != (k, 2):
        raise ValueError(f'nrm — {k} × 3, uv0 и uv1 — {k} × 2')
    if not all(np.isfinite(a).all() for a in (pos, nrm, uv0, uv1)):
        raise ValueError('в данных детали есть NaN или бесконечность')
    if (np.linalg.norm(nrm, axis=1) < 1e-6).any():
        raise ValueError('нулевые нормали')
    if len(tris) and (tris.min() < 0 or tris.max() >= k):
        raise ValueError('номера вершин треугольников вне pos')
    q = len(tris)
    _check_stock(edit, stock)
    sk, multi = _skin_rows(edit, stock.chunk, bones, weights, k)
    groups = np.unique(np.round(pos, NEW_POS_DECIMALS), axis=0, return_inverse=True)[1].ravel()
    taken, rows, avail, soft_lo = _plan(edit, stock, k, q, int(multi.sum()), int(groups.max()) + 1)

    target = np.empty(k, 'i8')
    mi, si = np.where(multi)[0], np.where(~multi)[0]
    target[mi] = taken[taken >= soft_lo][:len(mi)]
    others = taken[~np.isin(taken, target[mi])]
    target[si] = others[:len(si)]
    spare = others[len(si):]
    anchor = int(target[0])

    e = edit
    e.P[target] = pos.astype('f4')
    e.T[target] = tangent_frames(pos, _half(uv0), tris, nrm)
    e.SK[target] = sk
    e.UV[target, 0:2] = _half(uv0)
    e.UV[target, 2:4] = _half(uv1)
    e.PM[target] = np.array(avail, 'u2')[groups]
    leftover = avail[int(groups.max()) + 1:]
    root = int(unpack_bones(e.SK[anchor:anchor + 1])[0][0, 0])
    lone = pack_skin(np.array([[root, 0, 0, 0]]), np.array([[255, 0, 0, 0]]))[0]
    for j, v in enumerate(spare.tolist()):
        e.P[v], e.T[v], e.UV[v], e.SK[v] = e.P[anchor], e.T[anchor], e.UV[anchor], lone
        e.PM[v] = leftover[j] if j < len(leftover) else e.PM[anchor]
    game = target[tris[:, [0, 2, 1]]]
    new = np.concatenate([game, np.full((len(rows) - q, 3), anchor)]).astype('u2')
    e.tris[rows] = new
    e.adj[rows] = _own_adjacency(new)
    _detach(e, rows, taken)

    rest_v = stock.verts[~np.isin(stock.verts, taken)]
    rest_r = stock.tri_rows[~np.isin(stock.tri_rows, rows)]
    rest = Stock(rest_v, rest_r, sorted(set(stock.point_ids) & set(e.PM[rest_v].tolist())), stock.chunk)
    rest.sign = _sign(e, rest.verts, rest.tri_rows)
    rest.placed_verts, rest.placed_rows = target, rows[:q]
    return rest


def stock_left(edit, orig_edit, stock):
    """Что из запаса ещё свободно: вершины и строки, совпадающие с orig_edit (тот же меш из ORIG), кроме
    вершин, на которые ссылаются изменённые треугольники. Порядок — как в stock."""
    v, r = stock.verts, stock.tri_rows
    same = np.ones(len(v), bool)
    for key in ('P', 'T', 'SK', 'UV', 'PM'):
        same &= (getattr(edit, key)[v] == getattr(orig_edit, key)[v]).reshape(len(v), -1).all(1)
    left_v, left_r = v[same], r[(edit.tris[r] == orig_edit.tris[r]).all(1)]
    other_rows = np.ones(len(edit.tris), bool)
    other_rows[left_r] = False
    busy = np.unique(edit.tris[other_rows])
    left_v = left_v[~np.isin(left_v, busy)]
    outside = np.ones(len(edit.PM), bool)
    outside[left_v] = False
    ids = (set(stock.point_ids) & set(edit.PM[left_v].tolist())) - set(edit.PM[outside].tolist())
    st = Stock(left_v, left_r, sorted(ids), stock.chunk)
    st.sign = _sign(edit, st.verts, st.tri_rows)
    return st


# --- текстуры и маски ---

def read_textures(pkg, names=TEXTURES):
    """Верхние уровни текстур, RGBA."""
    pkg = _package(pkg)
    return {n: mkx_texture.decode_mip(pkg, mkx_texture.read_texture(pkg, n).mips[0]) for n in names}


def write_textures(pkg, images):
    """Пишет картинки в текстуры пакета только блоками BC7 под изменёнными точками; число блоков по именам."""
    for n, img in images.items():
        top = mkx_texture.read_texture(pkg, n).mips[0]
        if img.size != (top.width, top.height):
            raise ValueError(f'{n}: картинка {img.size}, а текстура {(top.width, top.height)}')
    return {n: write_blocks(pkg, n, img) for n, img in images.items()}


def texel_mask(uv, tris, size):
    """bool[size, size]: точки атласа, которые задевает хоть один треугольник (строка — v, столбец — u).
    Треугольник за пределами [0, 1) сдвигается в него целиком. Касание по границе точки не считается."""
    uv = np.asarray(uv, 'f8').reshape(-1, 2)
    tris = np.asarray(tris, 'i8').reshape(-1, 3)
    mask = np.zeros((size, size), bool)
    if not len(tris):
        return mask
    t = uv[tris]
    t = (t - np.floor(t.min(axis=1, keepdims=True))) * size
    for tri in t:
        e1, e2 = tri[1] - tri[0], tri[2] - tri[0]
        if abs(e1[0] * e2[1] - e1[1] * e2[0]) < 1e-12:
            # нулевая площадь: точки вдоль рёбер (у вырожденной строки — одна точка, и та не красится)
            if np.ptp(tri, axis=0).max() > 0:
                pts = np.concatenate([np.linspace(tri[i], tri[(i + 1) % 3], 64) for i in range(3)])
                x, y = np.floor(pts).astype(int).T
                ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
                mask[y[ok], x[ok]] = True
            continue
        x0, y0 = np.maximum(np.floor(tri.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(tri.max(0)).astype(int), size)
        if x1 <= x0 or y1 <= y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        inside = np.ones(X.shape, bool)
        for i in range(3):
            a, b, c = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
            n = np.array([a[1] - b[1], b[0] - a[0]])
            if n @ (c - a) < 0:
                n = -n
            # квадрат точки [X, X+1] × [Y, Y+1] задевает полуплоскость ребра, если его дальний угол внутри
            inside &= n[0] * (X - a[0]) + n[1] * (Y - a[1]) + max(n[0], 0) + max(n[1], 0) > 1e-9
        mask[y0:y1, x0:x1] |= inside
    return mask


def save_mask(key, mask, folder):
    """<folder>/<ключ>.png: белое — точки вещи. Сборка вещи кладёт маску рядом со своим пакетом; в общий
    build/masks/ их переносит только сборка пунктов меню (gear_tests.publish_masks), чтобы тестовые сборки поверх
    чужой основы не подменяли маски, которые читают другие."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f'{key}.png')
    Image.fromarray(np.where(np.asarray(mask, bool), 255, 0).astype('u1'), 'L').save(path)
    return path


def bleed(a, painted, covered, r):
    """Разгоняет краску на r точек наружу по пустому месту атласа (не под треугольниками): новая точка — среднее
    закрашенных соседей. Точка достаётся краске, только если она ближе к ней, чем к любой другой точке под
    треугольниками: разгон соседнего острова встретится с нашим посередине щели, а не ляжет поверх, и результат
    не зависит от того, какая вещь записана последней. Возвращает маску закрашенного вместе с разгоном.
    Считается в рамке вокруг краски, а не по всей текстуре (4096² во float — сотни мегабайт)."""
    ys, xs = np.nonzero(painted)
    if not len(ys):
        return painted
    S = a.shape[0]
    m = 2 * r + 2
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, S)
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, S)
    sub = a[y0:y1, x0:x1].astype('f8')
    filled = painted[y0:y1, x0:x1].copy()
    free = ~covered[y0:y1, x0:x1]
    other = covered[y0:y1, x0:x1] & ~filled
    h, w = filled.shape

    def grown(x):
        return np.asarray(Image.fromarray(x.astype('u1') * 255).filter(ImageFilter.MaxFilter(3))) > 0

    for _ in range(r):
        other |= grown(other) & free & ~filled
        grow = grown(filled) & free & ~filled & ~other
        gy, gx = np.nonzero(grow)
        acc, cnt = np.zeros((len(gy), sub.shape[2])), np.zeros(len(gy))
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            yy, xx = np.clip(gy + dy, 0, h - 1), np.clip(gx + dx, 0, w - 1)
            ok = filled[yy, xx]
            acc[ok] += sub[yy[ok], xx[ok]]
            cnt[ok] += 1
        keep = cnt > 0
        sub[gy[keep], gx[keep]] = acc[keep] / cnt[keep, None]
        filled[gy[keep], gx[keep]] = True
    a[y0:y1, x0:x1] = np.round(sub)
    out = painted.copy()
    out[y0:y1, x0:x1] = filled
    return out


def pool_mask(m, size):
    """Маска m (квадрат, сторона кратна size) на атласе size: точка — если задета хоть одна точка m под ней."""
    k = m.shape[0] // size
    return m.reshape(size, k, size, k).any((1, 3)) if k > 1 else np.array(m, bool)


# --- проверки пакета ---

def tables(path):
    """Сводка и таблицы имён, импортов и экспортов: в распакованных данных они идут подряд с начала. Пакет,
    у которого они отличаются от оригинала, игра не запускает (проверено на Треморе 6.12.2026)."""
    p = _package(path)
    count = struct.unpack_from('<I', p.data, EXPORT_COUNT_OFF)[0]
    offset = struct.unpack_from('<Q', p.data, EXPORT_OFFSET_OFF)[0]
    return bytes(p.data[:offset + count * EXPORT_ENTRY.size])


def _export_index(p, positions):
    """Номер объекта для каждого смещения в распакованных данных (-1 — вне объектов)."""
    ex = sorted(range(len(p.exports)), key=lambda i: p.exports[i].offset)
    starts = np.array([p.exports[i].offset for i in ex], 'i8')
    ends = starts + np.array([p.exports[i].size for i in ex], 'i8')
    k = np.searchsorted(starts, positions, side='right') - 1
    inside = (k >= 0) & (positions < ends[np.maximum(k, 0)])
    return np.where(inside, np.array(ex)[np.maximum(k, 0)], -1)


def changed_exports(a, b):
    """Имена объектов, чьи байты в распакованных пакетах a и b различаются."""
    pa, pb = _package(a), _package(b)
    if len(pa.data) != len(pb.data):
        raise ValueError(f'распакованные пакеты разной длины: {len(pa.data)} и {len(pb.data)}')
    diff = np.flatnonzero(np.frombuffer(pa.data, 'u1') != np.frombuffer(pb.data, 'u1'))
    idx = np.unique(_export_index(pa, diff))
    return {pa.exports[i].name for i in idx if i >= 0}


def _mesh_counts(p, name):
    m = read_mesh(p, name)
    s = read_streams(p, m)
    return (s['count'], len(m.indices), s['adjacency_count'], len(s['uv']), s['uv_sets'],
            len(s['point_map']), [(x.material, x.chunk, x.base_index, x.triangles) for x in m.sections],
            [(c.base_vertex, tuple(c.bone_map), c.rigid, c.soft, c.max_influences) for c in m.chunks],
            m.index_at, s['positions_at'], s['tangents_at'], s['skin_at'], s['uv_at'], s['adjacency_at'],
            s['point_map_at'], s['tail_at'], m.export.offset, m.export.size)


# Проверка файлов при запуске игры. Хеш считается не по всему файлу, а по пяти окнам в начале сжатого файла: первое —
# с начала, шаг до следующего задаёт последний байт прочитанного куска; у полного куска в хеш идёт только середина
HVS_CHUNK = 0x8000              # байт: кусок, который игра читает за раз
HVS_MAX_CHUNKS = 5
STARTUP_HASH_ERROR = 'изменены байты, которые игра сверяет при запуске, — игра не запустится'


def _hvs_hashed(n):
    """(начало, длина) байт куска длины n, которые идут в хеш. Игра берёт слова, пока смещение меньше счётчика,
    поэтому длина округляется вверх до слова."""
    if n <= 0x4000:
        start, count = 0, n - 4
    elif n <= HVS_CHUNK:
        start, count = n >> 2, (n >> 1) - 4
    else:
        raise ValueError(n)
    return start, max(0, (count + 3) // 4 * 4)


def _hvs_chunks(data):
    """(смещение, длина) прочитанных кусков. Последний байт каждого, кроме последнего, задаёт шаг до следующего."""
    out, off = [], 0
    while len(out) < HVS_MAX_CHUNKS:
        n = min(HVS_CHUNK, len(data) - off)
        out.append((off, n))
        off += max(data[off + n - 1] << 11, 0x10000)
        if off + HVS_CHUNK >= len(data):
            break
    return out


def startup_hash(data):
    """Хеш, который игра сверяет с X64TOC (HVSFileHashCheck при запуске MK10, разобрано соседней сессией 9.12.2026):
    FNV-1a по 32-битным словам окон сжатого файла, окна через XOR."""
    total = 0
    for off, n in _hvs_chunks(data):
        start, count = _hvs_hashed(n)
        h = 0x811c9dc5
        for (word,) in struct.iter_unpack('<I', bytes(data[off + start:off + start + count])):
            h = ((h ^ word) * 0x1000193) & 0xFFFFFFFF
        total ^= h
    return total


def startup_checked_ranges(data):
    """Диапазоны байт сжатого файла [начало, конец), от которых зависит хеш: окна и байты шага между ними."""
    chunks = _hvs_chunks(data)
    out = []
    for i, (off, n) in enumerate(chunks):
        start, count = _hvs_hashed(n)
        out.append((off + start, off + start + count))
        if i + 1 < len(chunks):
            out.append((off + n - 1, off + n))
    return out


def startup_hash_ok(path_or_bytes, orig=ORIG):
    """Пройдёт ли файл проверку игры при запуске так же, как оригинал orig: тот же размер и тот же хеш окон."""
    data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else _read(path_or_bytes)
    return len(data) == os.path.getsize(orig) and startup_hash(data) == _orig_startup_hash(orig)


def _orig_startup_hash(orig=ORIG):
    return _startup_hash_of(os.path.abspath(orig))


@functools.lru_cache(maxsize=None)
def _startup_hash_of(path):
    return startup_hash(_read(path))


def assert_package_ok(built, base, allowed=ALLOWED, orig=ORIG, meshes=(BODY, HAT)):
    """Пакет built — допустимая правка base: тот же размер файла и хеш окон, которые игра сверяет при запуске
    (startup_hash_ok), сводка и таблицы как у base и оригинала orig,
    счётчики и раскладка мешей meshes те же, изменились только объекты из allowed. Иначе AssertionError.
    Возвращает множество изменённых объектов."""
    size = os.path.getsize(orig)
    for path in (built, base):
        if os.path.getsize(path) != size:
            raise AssertionError(f'{path}: {os.path.getsize(path)} байт, а оригинал {size}')
    if not startup_hash_ok(built, orig):
        raise AssertionError(f'{built}: {STARTUP_HASH_ERROR}')
    b, a, o = Package.load(built), Package.load(base), _orig_package(orig)
    if tables(b) != tables(a) or tables(b) != tables(o):
        raise AssertionError(f'{built}: изменены сводка или таблицы имён, импортов, экспортов — игра не запустится')
    if len(b.data) != len(a.data):
        raise AssertionError(f'{built}: распакованные данные другой длины')
    for name in meshes:
        try:
            got = _mesh_counts(b, name)
        except Exception as exc:                     # noqa: BLE001 — любая ошибка разбора и есть провал
            raise AssertionError(f'{name}: меш не читается: {exc}') from exc
        if got != _mesh_counts(a, name) or got != _mesh_counts(o, name):
            raise AssertionError(f'{name}: изменились счётчики или раскладка меша')
    diff = np.flatnonzero(np.frombuffer(a.data, 'u1') != np.frombuffer(b.data, 'u1'))
    idx = np.unique(_export_index(a, diff))
    bad = sorted({a.exports[i].name if i >= 0 else '<вне объектов>' for i in idx
                  if i < 0 or a.exports[i].name not in set(allowed)})
    if bad:
        raise AssertionError(f'{built}: изменены не разрешённые объекты: {", ".join(bad)}')
    return {a.exports[i].name for i in idx}


def _mesh_errors(e):
    m, n, errs = e.mesh, len(e.P), []
    for i, sec in enumerate(m.sections):
        c = m.chunks[sec.chunk]
        rows = e.tris[sec.base_index // 3:sec.base_index // 3 + sec.triangles]
        out = ~((rows >= c.base_vertex) & (rows < c.base_vertex + c.rigid + c.soft)).all(1)
        if out.any():
            errs.append(f'секция {i}: {int(out.sum())} треугольников с вершинами вне чанка {sec.chunk}')
    bi, bw = unpack_bones(e.SK)
    for i, c in enumerate(m.chunks):
        sl = slice(c.base_vertex, c.base_vertex + c.rigid + c.soft)
        used = bw[sl] > 0
        bad = ((bi[sl] >= len(c.bone_map)) & used).any(1)
        if bad.any():
            errs.append(f'чанк {i}: {int(bad.sum())} вершин с костью вне карты костей чанка')
        many = used.sum(1) > c.max_influences
        if many.any():
            errs.append(f'чанк {i}: {int(many.sum())} вершин с числом костей больше {c.max_influences}')
        rigid = (used[:c.rigid].sum(1) > 1)
        if rigid.any():
            errs.append(f'чанк {i}: {int(rigid.sum())} жёстких вершин с несколькими костями')
    for key in ('P', 'UV'):
        bad = ~np.isfinite(getattr(e, key).astype('f8')).all(1)
        if bad.any():
            errs.append(f'NaN или Inf в {key} у {int(bad.sum())} вершин')
    if (e.adj >= n).any():
        errs.append(f'соседство ссылается на несуществующие вершины в {int((e.adj >= n).any(1).sum())} строках')
    s = e.streams
    raw = np.frombuffer(e.pkg.data, '<u2', 2 * n * 4, s['uv_at']).reshape(-1, 4)
    if not np.array_equal(raw[:n], raw[n:]):
        errs.append(f'вторая копия развёрток отличается у {int((raw[:n] != raw[n:]).any(1).sum())} вершин')
    return errs


def _bounds_offset(edit):
    return next(s for s in edit.mesh.tags if s.name == 'Bounds').value


def mesh_bounds(edit):
    """Коробка свойства Bounds меша: (низ, верх), см."""
    v = np.array(struct.unpack_from('<6f', edit.pkg.data, _bounds_offset(edit)), 'f8')
    return v[:3] - v[3:], v[:3] + v[3:]


def bounds_radius(edit):
    """Радиус сферы из свойства Bounds меша, см."""
    return struct.unpack_from('<f', edit.pkg.data, _bounds_offset(edit) + 24)[0]


def set_bounds(edit, lo, hi):
    """Пишет в Bounds меша коробку (низ, верх), см, и сферу — как в оригинале, радиусом в полудиагональ."""
    lo, hi = np.asarray(lo, 'f8'), np.asarray(hi, 'f8')
    o, e = (lo + hi) / 2, (hi - lo) / 2
    struct.pack_into('<7f', edit.pkg.data, _bounds_offset(edit), *o, *e, float(np.linalg.norm(e)))


def structure_errors(pkg, meshes=(BODY, HAT)):
    """Что в мешах meshes (по умолчанию тело и шляпа) может уронить игру, а assert_package_ok не видит: вершины
    треугольников вне чанка своей секции, кости вне карты костей чанка (и лишние влияния), ссылки соседства на
    несуществующие вершины, NaN и Inf в положениях и развёртках, расхождение второй копии развёрток с первой.
    -> список ошибок."""
    p = _package(pkg)
    errs = []
    for name in meshes:
        try:
            e = Edit.load(p, name)      # сама проверяет обе копии развёрток и начало строк соседства
        except ValueError as exc:
            errs.append(str(exc))
            continue
        errs += [f'{name}: {x}' for x in _mesh_errors(e)]
    return errs


def recolored_base(dst):
    """Оригинал со сдвигом цвета всего Raiden_B_DIFF — основа «как у палитры» для проверки, что вещь находит
    свои вершины и точки атласа не по цвету. Собирается один раз в build/cache/, в dst кладётся копия."""
    cache = os.path.join(CACHE, f'recolored_v{RECOLOR_VERSION}_{_orig_sha()[:16]}.xxx')
    if not os.path.exists(cache):
        pkg = Package.load(ORIG)
        img = read_textures(pkg, ['Raiden_B_DIFF'])['Raiden_B_DIFF']
        a = np.asarray(img).copy()
        a[..., :3] = np.clip(np.round(a[..., [2, 0, 1]] * np.array(RECOLOR_GAIN)), 0, 255).astype('u1')
        write_blocks(pkg, 'Raiden_B_DIFF', Image.fromarray(a, 'RGBA'))
        tmp = f'{cache}.{os.getpid()}.tmp'
        save_package(pkg, tmp)
        os.replace(tmp, cache)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    shutil.copyfile(cache, dst)
    return dst


# --- рендер и поза ---

def _materials(pkg, m):
    by = {x.name: x for x in m.tags}
    n = struct.unpack_from('<i', pkg.data, by['Materials'].value)[0]
    refs = struct.unpack_from(f'<{n}i', pkg.data, by['Materials'].value + 4)
    return [pkg.exports[r - 1].name if r > 0 else str(r) for r in refs]


def _rotation(axis, degrees):
    a = np.asarray(axis, 'f8')
    if a.shape != (3,) or np.linalg.norm(a) < 1e-9:
        raise ValueError(f'ось поворота — вектор из трёх чисел, задано {axis}')
    x, y, z = a / np.linalg.norm(a)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    th = np.radians(degrees)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _joint_axis(names, T0, bone):
    side = next((s for s in ('Left', 'Right') if bone.startswith(s)), None)
    joint = bone[len(side):] if side else None

    def at(b):
        return T0[names.index(side + b)]

    if joint == 'Arm':
        return np.cross([0, 0, 1], at('ForeArm') - at('Arm'))
    if joint == 'ForeArm':
        return np.cross(at('ForeArm') - at('Arm'), at('Hand') - at('ForeArm'))
    if joint == 'UpLeg':
        return np.cross(at('Leg') - at('UpLeg'), [1, 0, 0])
    if joint == 'Leg':
        return np.cross(at('Foot') - at('Leg'), [-1, 0, 0])
    raise ValueError(f'для кости {bone} нет оси по умолчанию: задайте ((x, y, z), угол)')


def _pose_deltas(names, parents, T0, pose):
    """Поворот каждой кости относительно позы привязки (D) и её новое положение (T1). Угол кости задаётся
    вокруг оси в осях позы привязки и наследуется потомками, так что сгиб локтя идёт за опущенной рукой."""
    E = {}
    for bone, val in pose.items():
        if bone not in names:
            raise ValueError(f'в скелете нет кости {bone}')
        axis, deg = val if isinstance(val, (tuple, list)) else (_joint_axis(names, T0, bone), val)
        E[names.index(bone)] = _rotation(axis, deg)
    n = len(names)
    D, T1 = np.zeros((n, 3, 3)), T0.copy()
    for i in range(n):
        if i == 0:
            D[i] = E.get(i, np.eye(3))
            continue
        p = parents[i]
        T1[i] = T1[p] + D[p] @ (T0[i] - T0[p])
        D[i] = D[p] @ E.get(i, np.eye(3))
    return D, T1


class Model:
    """Тело и шляпа на голове из пакета для рендера: позиции и нормали в см (поза привязки), развёртка,
    текстура Raiden_B_DIFF. bones — положения костей в позе привязки по именам.

    hat — другая шляпа на том же сокете Hat_Attach: (пакет, меш, текстура), например шляпа Повелителя бурь из
    Char_Raiden_B_ScriptAssets; рисуется своей текстурой htex."""

    def __init__(self, path=ORIG, hat=None):
        self.pkg = _package(path)
        self.mesh = read_mesh(self.pkg, BODY)
        self.s = read_streams(self.pkg, self.mesh)
        self.mats = _materials(self.pkg, self.mesh)
        n = self.s['count']
        self.P = self.s['positions'].astype('f8')
        self.N = unpack_normals(self.s['tangents']).astype('f8')
        self.UV = self.s['uv'][:n, :2].astype('f8')
        self.tris = np.array(self.mesh.indices, 'i8').reshape(-1, 3)
        self.names, self.parents, q, t = mesh_skeleton(self.pkg, self.mesh)
        self.bones = world_bones(self.names, self.parents, q, t)[0]
        self.T0 = np.array([self.bones[b] for b in self.names])
        hpkg, hname = (_package(hat[0]), hat[1]) if hat else (self.pkg, HAT)
        hm = read_mesh(hpkg, hname)
        hs = read_streams(hpkg, hm)
        self.hat_bone, R, tt = hat_socket(self.pkg)
        with np.errstate(all='ignore'):    # ложные предупреждения matmul, см. _compute_visibility
            self.HP = hs['positions'].astype('f8') @ R.T + tt
            self.HN = unpack_normals(hs['tangents']).astype('f8') @ R.T
        self.HUV = hs['uv'][:hs['count'], :2].astype('f8')
        self.htris = np.array(hm.indices, 'i8').reshape(-1, 3)
        tex = read_textures(self.pkg, ['Raiden_B_DIFF', EYES_TEXTURE])
        self.tex = tex['Raiden_B_DIFF'].convert('RGB')
        self.eyes = tex[EYES_TEXTURE].convert('RGB')
        self._htex = read_textures(hpkg, [hat[2]])[hat[2]].convert('RGB') if hat else None

    @property
    def htex(self):
        # без своей шляпы — текущая tex: gear_wraps.Shots подменяет её на вид relief или p2, и шляпа идёт следом
        return self._htex if self._htex is not None else self.tex

    def posed(self, pose):
        """(P, N, HP, HN) в позе pose: {кость: угол в градусах} для LeftArm/RightArm, *ForeArm, *UpLeg, *Leg
        (знаки — как в POSES) или {кость: ((x, y, z), угол)} для любой кости. Шляпа идёт за головой."""
        if not pose:
            return self.P, self.N, self.HP, self.HN
        D, T1 = _pose_deltas(self.names, self.parents, self.T0, pose)
        bi, bw = unpack_bones(self.s['skin'])
        P, N = np.zeros_like(self.P), np.zeros_like(self.N)
        for c in self.mesh.chunks:
            sl = slice(c.base_vertex, c.base_vertex + c.rigid + c.soft)
            bmap = np.array(c.bone_map)
            for k in range(4):
                b = bmap[np.minimum(bi[sl, k], len(bmap) - 1)]
                w = bw[sl, k, None]
                P[sl] += w * (np.einsum('nij,nj->ni', D[b], self.P[sl] - self.T0[b]) + T1[b])
                N[sl] += w * np.einsum('nij,nj->ni', D[b], self.N[sl])
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        h = self.names.index(self.hat_bone)
        with np.errstate(all='ignore'):
            return P, N, (self.HP - self.T0[h]) @ D[h].T + T1[h], self.HN @ D[h].T

    def shot(self, yaw, center, scale, pose=None, size=(760, 760), pitch=0.0, ss=2, hat=True, flat=None):
        """Кадр с текстурой. yaw, pitch — радианы (yaw=0 — спереди), center — см, scale — точек на см.

        flat — функция «имя материала секции -> цвет RGB» (у шляпы имя пустое): вместо текстур ровный цвет, и по
        кадру видно, где какой материал."""
        def look(name, texture):
            return texture if flat is None else Image.new('RGB', (4, 4), flat(name))
        P, N, HP, HN = self.posed(pose)
        P, N, UV = P.astype('f4'), N.astype('f4'), self.UV.astype('f4')
        with np.errstate(all='ignore'):
            c = Canvas(size[0] * ss, size[1] * ss, center, scale * ss, yaw=yaw, pitch=pitch)
            for sec in self.mesh.sections:
                name = self.mats[sec.material]
                if any(k in name for k in SKIP_MATERIALS):
                    continue
                rows = self.tris[sec.base_index // 3:sec.base_index // 3 + sec.triangles]
                c.draw(P, N, rows, UV, look(name, self.eyes if 'Eyes' in name else self.tex))
            if hat:
                c.draw(HP.astype('f4'), HN.astype('f4'), self.htris, self.HUV.astype('f4'), look('', self.htex))
        return c.image().resize(size, Image.LANCZOS)


def sheet(cells, cols, path, title=None):
    """cells: [(картинка, подпись)] одного размера; лист — в path."""
    from ideas_lib import sheet as ideas_sheet
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return ideas_sheet(cells, cols, path, title)


# --- пункт меню ---

def _package_entry(orig_path, built_path):
    """Патч пакета built_path от оригинала orig_path и запись для skin.json. Перед этим: размер и хеш окон
    проверки при запуске как у оригинала, сводка и таблицы те же, патч воспроизводит файл."""
    orig, res = _read(orig_path), _read(built_path)
    if len(res) != len(orig):
        raise ValueError(f'{built_path}: {len(res)} байт, а оригинал {len(orig)}')
    if not startup_hash_ok(res, orig_path):
        raise ValueError(f'{built_path}: {STARTUP_HASH_ERROR}')
    if tables(built_path) != tables(_orig_package(orig_path)):
        raise ValueError(f'{built_path}: изменены сводка или таблицы имён, импортов, экспортов — '
                         'с таким пакетом игра не запустится')
    patch = skinpatch.make_patch(orig, res)
    if skinpatch.apply_patch(orig, patch) != res:
        raise ValueError(f'{built_path}: патч не воспроизводит собранный файл')
    name = os.path.splitext(os.path.basename(orig_path))[0] + '.patch'
    return patch, {'size': len(orig), 'original_sha256': hashlib.sha256(orig).hexdigest(),
                   'result_sha256': hashlib.sha256(res).hexdigest(), 'patch': name}


def pack_item(out_dir, skin_id, title, char_path, palette=None, palette_title=None, more=()):
    """Папка пункта переключателя (skin.json формата 1) с патчем CHAR_Raiden_B.xxx от оригинала к char_path и
    патчами пакетов more — пар (оригинал, собранный пакет), например (SCRIPT_ORIG, ...).

    Пункт входит в набор SET_ID; palette и palette_title — его строка в наборе (по умолчанию skin_id и title).
    Каждый пакет проверяется до записи (_package_entry): не прошёл хоть один — папка не пишется."""
    entries = [(CHAR, _package_entry(ORIG, char_path))]
    entries += [(os.path.basename(o), _package_entry(o, b)) for o, b in more]
    os.makedirs(out_dir, exist_ok=True)
    for _, (patch, info) in entries:
        with open(os.path.join(out_dir, info['patch']), 'wb') as f:
            f.write(patch)
    meta = {'format': 1, 'id': skin_id, 'title': title, 'hero_id': HERO_ID, 'hero_title': HERO_TITLE,
            'set': SET_ID, 'set_title': SET_TITLE,
            'palette': palette or skin_id, 'palette_title': palette_title or title,
            'packages': {name: info for name, (_, info) in entries}}
    # skin.json — последним и целиком: переключатель читает папку, как только в ней появляется описание
    tmp = os.path.join(out_dir, '.skin.json.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(tmp, os.path.join(out_dir, 'skin.json'))
    return meta


def render_check(path=os.path.join(IMG, 'lib_check.jpg')):
    m = Model(ORIG)
    full = ((0, 0, 118), 2.85)         # от -15 до 251 см: поднятые руки в кадре
    cells = [(m.shot(0.0, *full), 'Спереди'), (m.shot(0.75, *full), '3/4'), (m.shot(np.pi, *full), 'Сзади'),
             (m.shot(0.0, *full, pose=POSES['arms_up']), 'Руки вверх'),
             (m.shot(0.0, *full, pose=POSES['arms_down']), 'Руки вниз'),
             (m.shot(0.9, *full, pose=POSES['bend']), 'Сгиб локтей и коленей')]
    return sheet(cells, 3, path, 'gear_lib: CHAR_Raiden_B из backup/, шляпа на сокете Hat_Attach')


if __name__ == '__main__':
    print(f'лист: {render_check()}')
