"""Пробник: острова развёртки забираемых кусков каркаса, их пересечение с чужими точками атласа, краска под ними."""
import numpy as np

import gear_lib as gl
from mkx_package import Package

pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.HAT)
b = gl.Edit.load(pkg, gl.BODY)
parts = gl.components(e, gl.section_rows(e, 0))
S = 2048


def islands(rows):
    """Куски строк, связанные общими вершинами с одинаковой развёрткой."""
    t = e.tris[rows].astype('i8')
    key = np.round(e.UV[:, :2], 5)
    _, inv = np.unique(key[t.ravel()], axis=0, return_inverse=True)
    g = inv.reshape(t.shape)
    parent = np.arange(g.max() + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b_, c in g.tolist():
        for x in (b_, c):
            ra, rx = find(a), find(x)
            if ra != rx:
                parent[rx] = ra
    lab = np.array([find(a) for a in g[:, 0].tolist()])
    return [rows[lab == k] for k in np.unique(lab)]


tex = gl.read_textures(pkg)
D, Nm, Pm = (np.asarray(tex[n]) for n in gl.TEXTURES)
taken = {1: 'кольцо 216', 4: 'перемычка 100', 5: 'перемычка 88'}
others_hat = np.concatenate([p for k, p in enumerate(parts) if k not in taken])
m_other = gl.texel_mask(e.UV[:, :2], e.tris[others_hat], S)
m_body = gl.texel_mask(b.UV[:, :2], b.tris, S)
for k, name in taken.items():
    print(f'== {name}')
    m_all = gl.texel_mask(e.UV[:, :2], e.tris[parts[k]], S)
    print(f'   точек {m_all.sum()}, общих с остальной шляпой {np.sum(m_all & m_other)}, с телом {np.sum(m_all & m_body)}')
    for isl in islands(parts[k]):
        v = np.unique(e.tris[isl])
        uv = np.mod(e.UV[v, :2], 1) * S
        lo, hi = uv.min(0), uv.max(0)
        mk = gl.texel_mask(e.UV[:, :2], e.tris[isl], S)
        P = e.P[v]
        ext = P.max(0) - P.min(0)
        # длина куска вдоль, примерно: сумма длин рёбер вдоль u
        print(f'   остров строк {len(isl)}, вершин {len(v)}: u {lo[0]:.1f}–{hi[0]:.1f} ({hi[0]-lo[0]:.1f}), '
              f'v {lo[1]:.1f}–{hi[1]:.1f} ({hi[1]-lo[1]:.1f}); точек {mk.sum()} (коробка {(hi-lo).prod():.0f}); '
              f'размер в см {np.round(ext, 1)}')
    sel = m_all
    print('   Diff сред', np.round(D[sel].mean(0)), 'Norm (по 2048)', 'Pmsk уник', np.unique(Pm[sel].reshape(-1, 4), axis=0)[:6], len(np.unique(Pm[sel].reshape(-1, 4), axis=0)))
    big = np.kron(sel, np.ones((2, 2), bool))
    print('   Norm сред', np.round(Nm[big].mean(0)), 'std', np.round(Nm[big].std(0)))
shell = gl.texel_mask(e.UV[:, :2], e.tris[parts[0]], S)
print('оболочка Pmsk уник', np.unique(Pm[shell].reshape(-1, 4), axis=0, return_counts=True))
print('оболочка Diff сред', np.round(D[shell].mean(0)))
print('UV1 перекрытия? каркас uv1 vs оболочка uv1')
m1 = gl.texel_mask(e.UV[:, 2:], e.tris[np.concatenate([parts[k] for k in taken])], 512)
m0 = gl.texel_mask(e.UV[:, 2:], e.tris[others_hat], 512)
print('   точек uv1 (512):', m1.sum(), 'общих', np.sum(m1 & m0))
