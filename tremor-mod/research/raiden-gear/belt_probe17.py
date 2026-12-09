"""Пробник: где расходятся пакеты belt(чужая(оригинал)) и чужая(belt(оригинал))."""
import os
import sys

import numpy as np

import gear_belt as gb
import gear_lib as gl
import test_gear_belt as t
from mkx_package import Package

S = sys.argv[1]
other = t.fake_other_item(gl.ORIG, os.path.join(S, 'other', gl.CHAR))
a = gb.build(os.path.join(S, 'a', gl.CHAR), other)
belt = gb.build(os.path.join(S, 'belt', gl.CHAR), gl.ORIG)
b = t.fake_other_item(belt, os.path.join(S, 'b', gl.CHAR))
da, db = (np.frombuffer(Package.load(x).data, 'u1') for x in (a, b))
diff = np.where(da != db)[0]
print('байт различается', len(diff), diff[:5], diff[-5:])
ea, eb = gl.Edit.load(a, gl.BODY), gl.Edit.load(b, gl.BODY)
for k in ('P', 'T', 'SK', 'UV', 'PM', 'tris'):
    x, y = getattr(ea, k), getattr(eb, k)
    bad = np.where((x != y).reshape(len(x), -1).any(1))[0]
    print(k, len(bad), bad[:10])
ta, tb = gl.read_textures(a, ('Raiden_B_DIFF', 'Raiden_B_Norm')), gl.read_textures(b, ('Raiden_B_DIFF', 'Raiden_B_Norm'))
for n in ta:
    m = (np.asarray(ta[n]) != np.asarray(tb[n])).any(-1)
    ys, xs = np.nonzero(m)
    print(n, m.sum(), (ys.min(), ys.max(), xs.min(), xs.max()) if m.any() else '')
