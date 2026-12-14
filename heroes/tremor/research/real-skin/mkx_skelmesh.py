"""Разбор SkeletalMesh из пакетов MKX (NRS-вариант UE3). Только чтение; формат выяснен экспериментально."""
import os
import struct
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'tools')))
import mkx_material as mm  # noqa: E402


@dataclass
class Section:
    material: int
    chunk: int
    base_index: int
    triangles: int


@dataclass
class Chunk:
    base_vertex: int
    bone_map: list
    rigid: int
    soft: int
    max_influences: int


@dataclass
class Mesh:
    name: str
    export: object
    tags: list
    binary_at: int
    sections: list = field(default_factory=list)
    indices: tuple = ()
    index_at: int = 0
    active_bones: list = field(default_factory=list)
    chunks: list = field(default_factory=list)
    after_chunks: int = 0


def read_mesh(pkg, name):
    exp = [e for e in pkg.exports if e.name == name and e.class_name == 'SkeletalMesh'][0]
    tags, pos = mm._tag_list(pkg, exp.offset)
    d = pkg.data
    m = Mesh(name, exp, tags, pos)
    lods, _, nsec = struct.unpack_from('<III', d, pos)
    if lods != 1:
        raise ValueError(f'{name}: {lods} LODs')
    pos += 12
    for _ in range(nsec):
        mat, chunk, base, tris, flag = struct.unpack_from('<HHIIB', d, pos)
        pos += 13
        m.sections.append(Section(mat, chunk, base, tris))
    n = struct.unpack_from('<I', d, pos)[0]
    m.index_at = pos + 4
    m.indices = struct.unpack_from(f'<{n}H', d, pos + 4)
    pos += 4 + 2 * n
    pos += 8
    n = struct.unpack_from('<I', d, pos)[0]
    m.active_bones = list(struct.unpack_from(f'<{n}H', d, pos + 4))
    pos += 4 + 2 * n + 4
    n = struct.unpack_from('<I', d, pos)[0]
    pos += 4
    for _ in range(n):
        base = struct.unpack_from('<I', d, pos)[0]
        if d[pos + 4:pos + 20] != bytes(16):
            raise ValueError('chunk carries CPU-side vertex arrays')
        pos += 20
        nb = struct.unpack_from('<I', d, pos)[0]
        bones = list(struct.unpack_from(f'<{nb}H', d, pos + 4))
        pos += 4 + 2 * nb
        rigid, soft, infl = struct.unpack_from('<III', d, pos)
        pos += 12
        m.chunks.append(Chunk(base, bones, rigid, soft, infl))
    m.after_chunks = pos
    return m


BULK = struct.Struct('<IIIIQ')


def read_streams(pkg, m):
    """Вершинные потоки LOD0: numpy-массивы позиций, касательных, костей/весов, UV и карта «вершина → точка»."""
    import numpy as np
    d = pkg.data
    pos = m.after_chunks
    flags, nverts, _, nreq = struct.unpack_from('<IIII', d, pos)
    pos += 16 + nreq
    _, cnt, size, _, off = BULK.unpack_from(d, pos)
    pos += BULK.size
    out = {'count': nverts, 'point_map_at': pos}
    out['point_map'] = np.frombuffer(d, '<u2', cnt, pos).copy()
    pos += size + BULK.size  # пустой bulk перед потоками

    def stream(expect):
        nonlocal pos
        stride, c1, c2 = struct.unpack_from('<III', d, pos)
        if stride != expect or c1 != c2:
            raise ValueError(f'unexpected stream header at {pos:#x}: {stride} {c1} {c2}')
        at = pos + 12
        pos = at + stride * c1
        return at, c1

    at, n = stream(12)
    out['positions_at'] = at
    out['positions'] = np.frombuffer(d, '<f4', n * 3, at).reshape(n, 3).copy()
    at, n = stream(8)
    out['tangents_at'] = at
    out['tangents'] = np.frombuffer(d, 'u1', n * 8, at).reshape(n, 8).copy()
    at, n = stream(8)
    out['skin_at'] = at
    out['skin'] = np.frombuffer(d, 'u1', n * 8, at).reshape(n, 8).copy()
    uv_sets = struct.unpack_from('<I', d, pos)[0]
    pos += 4
    at, n = stream(8)
    out['uv_at'] = at
    out['uv_sets'] = uv_sets
    out['uv'] = np.frombuffer(d, '<f2', n * 4, at).reshape(n, 4).astype('f4')
    # Поток цветов вершин есть не у всех мешей: без него на его месте три нулевых слова.
    if struct.unpack_from('<I', d, pos)[0]:
        at, n = stream(4)
        out['color_at'] = at
        pos += 4
    else:
        pos += 12
    nadj = struct.unpack_from('<I', d, pos)[0]
    out['adjacency_at'] = pos + 4
    out['adjacency_count'] = nadj
    pos += 4 + 2 * nadj
    out['tail_at'] = pos
    out['tail'] = bytes(d[pos:m.export.offset + m.export.size])
    return out


def read_skeleton(pkg, export):
    """(имена, родители, локальные кватернионы, локальные позиции) костей."""
    import numpy as np
    d = pkg.data
    spans, end = mm._tag_list(pkg, export.offset)
    s = next(x for x in spans if x.name == 'NameIndexMap')
    n = struct.unpack_from('<i', d, s.value)[0]
    names = [None] * n
    for i in range(n):
        nm, num, idx = struct.unpack_from('<iii', d, s.value + 4 + 12 * i)
        names[idx] = pkg.names[nm] + (f'_{num - 1}' if num else '')
    nb = struct.unpack_from('<i', d, end)[0]
    raw = np.frombuffer(d, '<f4', nb * 7, end + 4).reshape(nb, 7)
    pos = end + 4 + 28 * nb
    npar = struct.unpack_from('<i', d, pos)[0]
    parents = list(struct.unpack_from(f'<{npar}H', d, pos + 4))
    return names, parents, raw[:, :4].copy(), raw[:, 4:].copy()


def mesh_skeleton(pkg, m):
    ref = next(struct.unpack_from('<i', pkg.data, s.value)[0] for s in m.tags if s.name == 'Skeleton')
    return read_skeleton(pkg, pkg.exports[ref - 1])
