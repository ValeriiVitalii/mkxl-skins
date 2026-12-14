import sys, os, struct, numpy as np
from PIL import Image
from mkx_skelmesh import read_mesh, read_streams, mesh_skeleton
from mkx_package import Package
import mkx_texture
from render import Canvas, unpack_normals, unpack_bones
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'tools')
p = Package.load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'))
m = read_mesh(p, 'Tremor_A'); s = read_streams(p, m)
sp = Package.load(os.path.join(ROOT, 'backup', 'Char_Tremor_A_ScriptAssets.xxx'))
names_all = [e.name for e in sp.exports if e.class_name == 'SkeletalMesh']
for nm in names_all:
    rm = read_mesh(sp, nm); rs = read_streams(sp, rm)
    bn, par, q, t = mesh_skeleton(sp, rm)
    by = {x.name: x for x in rm.tags}
    n = struct.unpack_from('<i', sp.data, by['Materials'].value)[0]
    mats = [sp.exports[r - 1].name if r > 0 else str(r) for r in struct.unpack_from(f'<{n}i', sp.data, by['Materials'].value + 4)]
    P = rs['positions']
    print(f'{nm}: verts {len(P)} tris {sum(x.triangles for x in rm.sections)} bones {len(bn)} bbox {P.min(0).round(1)} {P.max(0).round(1)} mats {mats}')
    if nm == 'Tremor_RockArms_Sk':
        print('  bones:', bn)
        print('  tags:', [x.name for x in rm.tags])
