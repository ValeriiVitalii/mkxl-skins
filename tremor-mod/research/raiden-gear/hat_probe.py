"""Пробник шляпы: куски, их размеры в осях шляпы и в мире, развёртка забираемых кусков каркаса, точки атласа."""
import numpy as np

import gear_lib as gl
from mkx_package import Package
from render import unpack_normals

pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.HAT)
_, R, t = gl.hat_socket(pkg)
print('R =\n', np.round(R, 4), '\nt =', np.round(t, 3))
parts = gl.components(e, gl.section_rows(e, 0))
hid = gl.hidden(gl.HAT)
N = unpack_normals(e.T)
for k, rows in enumerate(parts):
    v = np.unique(e.tris[rows])
    P = e.P[v]
    W = P @ R.T + t
    uv = e.UV[v, :2]
    print(f'кусок {k}: вершин {len(v)}, строк {len(rows)}, свободных {hid[v].sum()}')
    print('   шляпа min', np.round(P.min(0), 2), 'max', np.round(P.max(0), 2))
    print('   мир   min', np.round(W.min(0), 2), 'max', np.round(W.max(0), 2))
    print('   uv0 min', np.round(uv.min(0), 4), 'max', np.round(uv.max(0), 4))
    print('   uv1 min', np.round(e.UV[v, 2:].min(0), 4), 'max', np.round(e.UV[v, 2:].max(0), 4))
    m = gl.texel_mask(e.UV[:, :2], e.tris[rows], 2048)
    print('   точек атласа 2048:', m.sum())
    pm = e.PM[v]
    print('   номеров точек', len(np.unique(pm)))

# оси: куда смотрит вершина конуса, где «перёд» (мир +X)
shell = np.unique(e.tris[parts[0]])
P = e.P[shell]
W = P @ R.T + t
top = shell[np.argmax(W[:, 2])]
print('верх конуса: шляпа', np.round(e.P[top], 2), 'мир', np.round(W.max(0), 2))
print('мир: верх шляпы z', W[:, 2].max(), 'низ', W[:, 2].min())
# радиус полей
c = W.mean(0)
r = np.linalg.norm(W[:, :2] - W[:, :2].mean(0), axis=1)
print('поля: радиус макс', r.max(), 'центр', np.round(W[:, :2].mean(0), 2))
# ось шляпы в мире
print('ось шляпы (R @ z_hat)', np.round(R @ [0, 0, 1], 3), 'R @ x', np.round(R @ [1, 0, 0], 3), 'R @ y', np.round(R @ [0, 1, 0], 3))
