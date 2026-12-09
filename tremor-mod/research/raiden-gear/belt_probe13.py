"""Пробник места развёртки сидэ: самые светлые и гладкие участки ткани фартука и низа рубахи (Diff и Norm)."""
import numpy as np
from PIL import Image, ImageFilter

import gear_lib as gl

e = gl.Edit.load(gl.ORIG, gl.BODY)
h = gl.Edit.load(gl.ORIG, gl.HAT)
tex = gl.read_textures(gl.ORIG)
d = np.asarray(tex['Raiden_B_DIFF']).astype('f8')
n2 = np.asarray(tex['Raiden_B_Norm']).astype('f8').reshape(2048, 2, 2048, 2, 4).mean((1, 3))
P = e.P
rows0 = gl.section_rows(e, 0)
pieces = gl.components(e, rows0)
apron, shirt, pants = pieces[2], pieces[1], pieces[0]

def mask(edit, rows):
    uv = edit.UV[edit.tris[rows], :2].reshape(-1, 2)
    return gl.texel_mask(uv, np.arange(len(uv)).reshape(-1, 3), 2048)

atlas_rows = np.concatenate([gl.section_rows(e, i) for i in range(5)])   # секции 5–7 берут свои текстуры
others = np.setdiff1d(atlas_rows, np.concatenate([apron, shirt]))
foreign = mask(e, others) | mask(h, np.arange(len(h.tris)))
low_shirt = shirt[(P[e.tris[shirt], 2].mean(1) < 150)]
L = d[..., 0] * 0.3 + d[..., 1] * 0.59 + d[..., 2] * 0.11
flat = np.linalg.norm((n2[..., :2] - 127.5) / 127.5, axis=-1)
for name, rows in (('apron', apron), ('low shirt', low_shirt), ('shirt', shirt)):
    m = mask(e, rows) & ~foreign
    print(f'{name}: texels {m.sum()}, L median {np.median(L[m]):.1f}, p90 {np.percentile(L[m], 90):.1f}, p99 {np.percentile(L[m], 99):.1f}; '
          f'normal tilt median {np.median(flat[m]):.3f}; AO median {np.median(d[..., 3][m]):.0f}')
# окно 16×48 точек: средняя яркость минус разброс, только целиком внутри своей ткани
win = (48, 16)
def box(a, wy, wx):
    c = np.cumsum(np.cumsum(np.pad(a, ((1, 0), (1, 0))), 0), 1)
    return (c[wy:, wx:] - c[:-wy, wx:] - c[wy:, :-wx] + c[:-wy, :-wx]) / (wy * wx)
for name, rows in (('apron', apron), ('low shirt', low_shirt)):
    m = (mask(e, rows) & ~foreign).astype('f8')
    for wy, wx in ((48, 16), (16, 48)):
        full = box(m, wy, wx) > 0.999
        mL, mL2 = box(L, wy, wx), box(L * L, wy, wx)
        sd = np.sqrt(np.maximum(mL2 - mL * mL, 0))
        mt = box(flat, wy, wx)
        score = np.where(full, mL - 2 * sd - 60 * mt, -1e9)
        y, x = np.unravel_index(np.argmax(score), score.shape)
        print(f'  {name} window {wy}x{wx}: best at x {x} y {y} (uv {x/2048:.3f},{y/2048:.3f}) mean L {mL[y, x]:.1f} sd {sd[y, x]:.1f} tilt {mt[y, x]:.3f} '
              f'rgb {d[y:y+wy, x:x+wx, :3].reshape(-1,3).mean(0).round(1)} AO {d[y:y+wy, x:x+wx, 3].mean():.0f}')
