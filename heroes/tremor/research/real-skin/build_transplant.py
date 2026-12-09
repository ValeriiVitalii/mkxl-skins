"""Опыт 2: «пересадка в занятые слоты». Наплечники Шиннока (костюм B) записываются на место родных плечевых
пластин и заклёпок Тремора: те же вершины и треугольники буферов получают новые координаты, нормали, веса,
UV и индексы. Количество вершин, треугольников, секций и размер пакета не меняются; лишние слоты схлопываются
в вырожденные треугольники. Результат — в build/transplant/ (копия; backup/ не трогается).
"""
import os, struct, sys, numpy as np
from donor import GAME, ROOT, load
from mkx_package import Package
from mkx_skelmesh import read_mesh, read_streams, mesh_skeleton
from render import unpack_bones
from tremor_parts import components
from transplant import shoulder_parts

K, DX, DY, DZ = 1.3, 1.0, 11.0, 1.0      # подгонка под плечи Тремора: масштаб вокруг плечевого сустава и сдвиг
DONOR_SCALE = 173.4 / 166.1               # скелет Male -> MaleTall


def pack_skin(idx4, w4):
    """4 индекса по 10 бит + 3 веса; четвёртый вес движок получает как остаток до 255."""
    out = np.zeros((len(idx4), 8), 'u1')
    v = sum(idx4[:, i].astype('u8') << np.uint64(10 * i) for i in range(4))
    for i in range(5):
        out[:, i] = (v >> np.uint64(8 * i)) & np.uint64(0xff)
    out[:, 5:8] = w4[:, :3]
    return out


def quantize(w):
    """Веса -> байты с суммой ровно 255, по убыванию."""
    order = np.argsort(-w, axis=1)
    w = np.take_along_axis(w, order, 1)
    q = np.floor(w / w.sum(1, keepdims=True) * 255).astype(int)
    q[:, 0] += 255 - q.sum(1)
    return order, q


def main():
    src = os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build', 'transplant', 'CHAR_Tremor_A.xxx')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pkg = Package.load(src)
    m = read_mesh(pkg, 'Tremor_A'); s = read_streams(pkg, m)
    names = mesh_skeleton(pkg, m)[0]
    n = s['count']
    P, T, SK = s['positions'].copy(), s['tangents'].copy(), s['skin'].copy()
    UV = s['uv'][:n].copy()
    PM = s['point_map'].copy()
    idx = np.array(m.indices, dtype='<u2')
    adj = np.frombuffer(pkg.data, '<u2', s['adjacency_count'], s['adjacency_at']).reshape(-1, 12).copy()
    ch = m.chunks[0]
    bmap = list(ch.bone_map)
    bi, bw = unpack_bones(SK)

    dp, dm, ds, dmats = load(os.path.join(GAME, 'CHAR_Shinnok_B.xxx'), 'Shinnok_B')
    dnames = mesh_skeleton(dp, dm)[0]
    DP, DT, DUV, DPM = ds['positions'] * DONOR_SCALE, ds['tangents'], ds['uv'][:ds['count']], ds['point_map']
    dbi, dbw = unpack_bones(ds['skin'])
    parts = shoulder_parts(dp, dm, ds, [0, 5], scale=DONOR_SCALE)

    sec0 = m.sections[0]
    tri_base = sec0.base_index // 3
    all_tris = idx.reshape(-1, 3)
    report = []
    for side, bone in ((-1, 'LeftShoulder'), (1, 'RightShoulder')):
        # слоты: родные пластины и заклёпки этой стороны
        slot_tris = []
        for tt in components(m, s, 0):
            v = np.unique(tt)
            w = np.zeros(len(names))
            for k in range(4): np.add.at(w, np.array(bmap)[bi[v, k]], bw[v, k])
            c = s['positions'][v].mean(0)
            if w[names.index(bone)] / len(v) >= 0.6 and c[2] > 178 and 14 < side * c[1] < 36:
                slot_tris.append(tt)
        slot_tris = np.concatenate(slot_tris)
        slot_verts = np.unique(slot_tris)
        # номера этих треугольников в индексном буфере
        key = {tuple(t) for t in slot_tris.tolist()}
        tri_slots = np.array([i for i in range(tri_base, tri_base + sec0.triangles) if tuple(all_tris[i].tolist()) in key])
        free_ids = sorted(set(PM[slot_verts].tolist()))

        dt = next(t for _, t, *_ in parts if np.sign(DP[np.unique(t), 1].mean()) == side)
        dv = np.unique(dt)
        if len(dv) > len(slot_verts) or len(dt) > len(tri_slots):
            raise ValueError(f'donor does not fit: {len(dv)}/{len(slot_verts)} verts, {len(dt)}/{len(tri_slots)} tris')
        soft_first = sorted(slot_verts, key=lambda i: (i < ch.base_vertex + ch.rigid, i))  # сначала «мягкие» слоты
        target = np.array(soft_first[:len(dv)])
        spare = np.array(soft_first[len(dv):])
        remap = dict(zip(dv.tolist(), target.tolist()))

        pivot = np.array([-2.0, side * 26.1, 169.9], 'f4')
        P[target] = pivot + K * (DP[dv] - pivot) + np.array([DX, side * DY, DZ], 'f4')
        T[target] = DT[dv]
        # UV: остров донора растягивается в прямоугольник, который в атласе Тремора занимала пластина
        for a in (0, 2):
            old = s['uv'][:n][slot_verts, a:a + 2]
            lo, hi = np.percentile(old, 2, axis=0), np.percentile(old, 98, axis=0)
            d = DUV[dv, 0:2]
            dn = (d - d.min(0)) / np.maximum(d.max(0) - d.min(0), 1e-6)
            UV[target, a:a + 2] = lo + dn * (hi - lo)
        # веса: кости донора по именам -> карта костей чанка 0; чего в чанке нет, уходит в кость плеча
        dmap = np.array(dm.chunks[dm.sections[0].chunk].bone_map)
        w = np.zeros((len(dv), len(bmap)), 'f4')
        fallback = bmap.index(names.index(bone))
        for k in range(4):
            for row, (b, wt) in enumerate(zip(dmap[dbi[dv, k]], dbw[dv, k])):
                nm = dnames[b]
                col = bmap.index(names.index(nm)) if nm in names and names.index(nm) in bmap else fallback
                w[row, col] += wt
        top = np.argsort(-w, axis=1)[:, :4]
        order, q = quantize(np.take_along_axis(w, top, 1) + 1e-9)
        bones4 = np.take_along_axis(top, order, 1)
        rigid = target < ch.base_vertex + ch.rigid
        q[rigid] = (255, 0, 0, 0)
        bones4[q == 0] = 0
        SK[target] = pack_skin(bones4, q)
        # карта «вершина -> точка»: одинаковые позиции донора получают один номер из освободившихся
        ids = {}
        for src_v, dst in zip(dv.tolist(), target.tolist()):
            pid = int(DPM[src_v])
            if pid not in ids:
                if len(ids) >= len(free_ids):
                    raise ValueError('not enough free point ids')
                ids[pid] = free_ids[len(ids)]
            PM[dst] = ids[pid]
        # лишние слоты: вершины схлопнуты в одну точку, треугольники вырождены
        rest_ids = free_ids[len(ids):]
        anchor = int(target[0])
        for j, v in enumerate(spare.tolist()):
            P[v], T[v], SK[v], UV[v] = P[anchor], T[anchor], SK[anchor], UV[anchor]
            PM[v] = rest_ids[j] if j < len(rest_ids) else PM[anchor]
        new_tris = np.array([[remap[a], remap[b], remap[c]] for a, b, c in dt.tolist()], '<u2')
        pad = np.full((len(tri_slots) - len(new_tris), 3), anchor, '<u2')
        tris = np.concatenate([new_tris, pad])
        all_tris[tri_slots] = tris
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        adj[tri_slots] = np.stack([a, b, c, a, b, b, c, c, a, a, b, c], 1)
        report.append((bone, len(slot_verts), len(tri_slots), len(dv), len(dt), len(free_ids), len(ids), int(rigid.sum())))

    d = pkg.data
    d[s['positions_at']:s['positions_at'] + P.nbytes] = P.astype('<f4').tobytes()
    d[s['tangents_at']:s['tangents_at'] + T.nbytes] = T.tobytes()
    d[s['skin_at']:s['skin_at'] + SK.nbytes] = SK.tobytes()
    uvb = UV.astype('<f2').tobytes()
    d[s['uv_at']:s['uv_at'] + len(uvb)] = uvb
    d[s['uv_at'] + len(uvb):s['uv_at'] + 2 * len(uvb)] = uvb
    d[s['point_map_at']:s['point_map_at'] + PM.nbytes] = PM.astype('<u2').tobytes()
    d[m.index_at:m.index_at + all_tris.nbytes] = all_tris.tobytes()
    d[s['adjacency_at']:s['adjacency_at'] + adj.nbytes] = adj.tobytes()
    for r in report:
        print('%s: slots %d verts / %d tris; donor %d verts / %d tris; point ids free %d used %d; rigid slots used %d' % r)
    pkg.save(out, target_size=os.path.getsize(src))
    print('saved', os.path.getsize(out), 'bytes == original', os.path.getsize(src))


if __name__ == '__main__':
    main()
