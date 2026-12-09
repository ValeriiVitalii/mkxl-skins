"""Пробник: какие куски тела и шляпы делят точки атласа с фартуком, обхватом, узлом, концами пояса и запасом."""
import numpy as np

import gear_lib as gl

e = gl.Edit.load(gl.ORIG, gl.BODY)
h = gl.Edit.load(gl.ORIG, gl.HAT)

def mask(edit, rows):
    uv = edit.UV[edit.tris[rows], :2].reshape(-1, 2)
    return gl.texel_mask(uv, np.arange(len(uv)).reshape(-1, 3), 2048)

hid = gl.hidden_rows(gl.BODY)
parts = {}
for i in range(8):
    rows = gl.section_rows(e, i)
    for k, r in enumerate(gl.components(e, rows)):
        if len(r) >= 10:
            vis = r[~hid[r]]
            parts[f's{i}p{k}'] = vis
            if hid[r].any():
                parts[f's{i}p{k}-hidden'] = r[hid[r]]
belt = gl.components(e, gl.section_rows(e, 3))[0]
t = e.tris[belt]
strip = (e.UV[t, 1] > 0.9).all(1)
parts['band'] = belt[strip]
parts['knot+tails'] = belt[~strip]
masks = {k: mask(e, r) for k, r in parts.items()}
masks['hat'] = mask(h, np.arange(len(h.tris)))
for a in ('s0p2', 's0p2-hidden', 's0p0-hidden', 'band', 'knot+tails'):
    if a not in masks:
        continue
    ov = {b: int((masks[a] & masks[b]).sum()) for b in masks if b != a and not b.startswith(a)}
    ov = {k: v for k, v in ov.items() if v}
    print(a, 'texels', int(masks[a].sum()), 'overlaps', ov)
