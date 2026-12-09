"""Пробник атласа пояса: строки развёртки обхвата, масштаб точек на см, каналы текстур под поясом и шляпой."""
import numpy as np

import gear_lib as gl
from render import unpack_normals

e = gl.Edit.load(gl.ORIG, gl.BODY)
P = e.P.astype('f8')
belt = gl.components(e, gl.section_rows(e, 3))[0]
t = e.tris[belt]
uvv = e.UV[:, 1]
band_t = t[(e.UV[t, 1] > 0.9).all(1)]
bv = np.unique(band_t)
print('band verts', len(bv), 'v values (rounded):', np.unique(np.round(uvv[bv], 3), return_counts=True))
# масштаб: длина ребра в см / в точках атласа по u и по v
ed = np.concatenate([band_t[:, [0, 1]], band_t[:, [1, 2]], band_t[:, [2, 0]]])
d3 = np.linalg.norm(P[ed[:, 0]] - P[ed[:, 1]], axis=1)
du = np.abs(e.UV[ed[:, 0], 0] - e.UV[ed[:, 1], 0]) * 2048
dv = np.abs(e.UV[ed[:, 0], 1] - e.UV[ed[:, 1], 1]) * 2048
hor = dv < 1
ver = du < 1
print('px/cm along u:', np.median(du[hor] / d3[hor]), 'n', hor.sum(), ' along v:', np.median(dv[ver] / d3[ver]), 'n', ver.sum())
print('u range', e.UV[bv, 0].min(), e.UV[bv, 0].max())
tex = gl.read_textures(gl.ORIG)
for name, img in tex.items():
    a = np.asarray(img).astype(float)
    S = a.shape[0]
    m = gl.texel_mask(e.UV[band_t, :2], np.arange(len(band_t) * 3).reshape(-1, 3) * 0 + 0, S) if False else None
    uvb = e.UV[band_t, :2].reshape(-1, 2)
    mask = gl.texel_mask(uvb, np.arange(len(uvb)).reshape(-1, 3), S)
    px = a[mask]
    print(name, S, 'band texels', mask.sum(), 'mean', px.mean(0).round(1), 'std', px.std(0).round(1))
    print('   whole tex alpha range', a[..., 3].min(), a[..., 3].max(), 'alpha mean', a[..., 3].mean().round(1))
# шляпа: самый крупный кусок
h = gl.Edit.load(gl.ORIG, gl.HAT)
hp = gl.components(h, np.arange(len(h.tris)))
cone = hp[0]
uvh = h.UV[h.tris[cone], :2].reshape(-1, 2)
hm = gl.texel_mask(uvh, np.arange(len(uvh)).reshape(-1, 3), 2048)
a = np.asarray(tex['Raiden_B_DIFF']).astype(float)
print('hat cone verts', len(np.unique(h.tris[cone])), 'texels', hm.sum(), 'median', np.median(a[hm], 0), 'mean', a[hm].mean(0).round(1),
      'p10', np.percentile(a[hm], 10, 0), 'p90', np.percentile(a[hm], 90, 0))
ys, xs = np.nonzero(hm)
print('hat cone uv box', xs.min() / 2048, xs.max() / 2048, ys.min() / 2048, ys.max() / 2048)
for k, r in enumerate(hp[1:], 1):
    uvx = h.UV[h.tris[r], :2].reshape(-1, 2)
    print(' hat piece', k, 'verts', len(np.unique(h.tris[r])), 'uv box', uvx.min(0).round(3), uvx.max(0).round(3))
