"""Пробник знака карты нормалей: связь наклона нормали с градиентом затенения (A в Diff; тёмное — впадина)."""
import numpy as np
from PIL import Image, ImageFilter

import gear_lib as gl

e = gl.Edit.load(gl.ORIG, gl.BODY)
h = gl.Edit.load(gl.ORIG, gl.HAT)
tex = gl.read_textures(gl.ORIG)
d = np.asarray(tex['Raiden_B_DIFF']).astype('f8')
n4 = np.asarray(tex['Raiden_B_Norm']).astype('f8')
n2 = n4.reshape(2048, 2, 2048, 2, 4).mean((1, 3))
L = d[..., 3]   # затенение (A в Diff): тёмное — впадина
blur = np.asarray(Image.fromarray(np.clip(L, 0, 255).astype('u1')).filter(ImageFilter.GaussianBlur(6))).astype('f8')
hp = L - blur
gx = np.zeros_like(hp); gy = np.zeros_like(hp)
gx[:, 1:-1] = (hp[:, 2:] - hp[:, :-2]) / 2
gy[1:-1] = (hp[2:] - hp[:-2]) / 2
nx, ny = (n2[..., 0] - 127.5) / 127.5, (n2[..., 1] - 127.5) / 127.5

def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

def region(edit, rows):
    uv = edit.UV[edit.tris[rows], :2].reshape(-1, 2)
    return gl.texel_mask(uv, np.arange(len(uv)).reshape(-1, 3), 2048)

parts = {'hat cone': region(h, gl.components(h, np.arange(len(h.tris)))[0])}
for i in range(5):
    parts[f'body sec {i}'] = region(e, gl.section_rows(e, i))
for k, m in parts.items():
    m = m.copy()
    m[:, [0, -1]] = False; m[[0, -1]] = False
    print(f'{k:12} texels {m.sum():7d}  corr(nx, -dL/dx) {corr(nx[m], -gx[m]):+.3f}  corr(ny, -dL/dy) {corr(ny[m], -gy[m]):+.3f}'
          f'  corr(nx,-dL/dy) {corr(nx[m], -gy[m]):+.3f}')
