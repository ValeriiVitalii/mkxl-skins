"""Пробник: знак карты нормалей Raiden_B_Norm (высота из нормалей против затенения в A у Raiden_B_DIFF),
затенение на гладкой ткани, солома шляпы в атласе."""
import numpy as np
from PIL import Image

import gear_lib as gl


def gaussian_filter(a, r):
    H, W = a.shape
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.fftfreq(W)[None, :]
    g = np.exp(-2 * (np.pi * r) ** 2 * (kx ** 2 + ky ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(a) * g))


tex = gl.read_textures(gl.ORIG)
D = np.asarray(tex['Raiden_B_DIFF']).astype('f8')
N = np.asarray(tex['Raiden_B_Norm'].resize((2048, 2048), Image.BOX)).astype('f8')
for name, (u0, u1, v0, v1) in (('fore', (0.735, 0.87, 0.78, 0.985)), ('shin', (0.55, 0.715, 0.78, 0.985))):
    ys, ye, xs, xe = int(v0 * 2048), int(v1 * 2048), int(u0 * 2048), int(u1 * 2048)
    nx = (N[ys:ye, xs:xe, 0] - 127.5) / 127.5
    ny = (N[ys:ye, xs:xe, 1] - 127.5) / 127.5
    nz = np.maximum((N[ys:ye, xs:xe, 2] - 127.5) / 127.5, 0.2)
    gx, gy = -nx / nz, -ny / nz            # гипотеза: n = (-dh/dx, -dh/dy, 1)
    H, W = gx.shape
    kx = np.fft.fftfreq(W)[None, :] * 2 * np.pi
    ky = np.fft.fftfreq(H)[:, None] * 2 * np.pi
    den = kx ** 2 + ky ** 2
    den[0, 0] = 1
    h = np.real(np.fft.ifft2((-1j * kx * np.fft.fft2(gx) - 1j * ky * np.fft.fft2(gy)) / den))
    ao = D[ys:ye, xs:xe, 3]
    # высокие частоты: вычесть размытое
    hh = h - gaussian_filter(h, 8)
    aa = ao - gaussian_filter(ao, 8)
    print(name, 'corr(height, AO) =', round(float(np.corrcoef(hh.ravel(), aa.ravel())[0, 1]), 3),
          'curl check corr(dR/dy, dG/dx) =', round(float(np.corrcoef(np.gradient(nx, axis=0).ravel(), np.gradient(ny, axis=1).ravel())[0, 1]), 3))
    print('   AO pct', np.percentile(ao, [5, 25, 50, 75, 95]).round(0), 'rgb median', np.median(D[ys:ye, xs:xe, :3].reshape(-1, 3), 0))
# гладкие места: рубаха спереди
e = gl.Edit.load(gl.ORIG, gl.BODY)
for sec in (0, 2, 3):
    rows = gl.section_rows(e, sec)
    m = gl.texel_mask(e.UV[:, :2], e.tris[rows], 2048)
    a = D[m]
    print('sec', sec, 'texels', m.sum(), 'AO pct', np.percentile(a[:, 3], [5, 25, 50, 75, 95]).round(0), 'rgb med', np.median(a[:, :3], 0))
h = gl.Edit.load(gl.ORIG, gl.HAT)
pieces = gl.components(h, gl.section_rows(h, 0))
m = gl.texel_mask(h.UV[:, :2], h.tris[pieces[0]], 2048)
a = D[m]
print('hat cone texels', m.sum(), 'rgb pct25/50/75', np.percentile(a[:, :3], [10, 25, 50, 75, 90], axis=0).round(0).tolist(), 'AO med', np.median(a[:, 3]))
uv = h.UV[np.unique(h.tris[pieces[0]]), :2]
print('hat uv', uv.min(0).round(3), uv.max(0).round(3))
Pm = np.asarray(tex['Raiden_B_Pmsk']).astype('f8')
print('hat pmsk med', np.median(Pm[m], 0))
