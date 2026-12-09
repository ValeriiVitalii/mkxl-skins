"""Пробник скелета, сокета шляпы и текстур Raiden_B (для gear_lib)."""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', 'tools'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tremor', 'research', 'real-skin'))

import mkx_material as mm  # noqa: E402
import mkx_texture  # noqa: E402
from donor import load, world_bones  # noqa: E402
from mkx_skelmesh import mesh_skeleton  # noqa: E402
from render import unpack_bones  # noqa: E402

ORIG = os.path.join(ROOT, 'backup', 'CHAR_Raiden_B.xxx')
p, m, s, mats = load(ORIG, 'Raiden_B')
names, parents, q, t = mesh_skeleton(p, m)
print('parent<child:', all(parents[i] < i for i in range(1, len(names))))
wb, wq = world_bones(names, parents, q, t)
for side in ('Left', 'Right'):
    for b in names:
        if b.startswith(side) and any(k in b for k in ('Arm', 'Elbow', 'Hand', 'Leg', 'Foot', 'Shoulder', 'Knee')) and 'Finger' not in b and 'Thumb' not in b and 'Index' not in b and 'Middle' not in b and 'Ring' not in b and 'Pinky' not in b:
            print(f'  {b:28} parent {names[parents[names.index(b)]]:24} pos {wb[b].round(1)}')
for b in ('Head', 'Neck', 'Hips', 'Spine3'):
    print(b, wb[b].round(1), 'parent', names[parents[names.index(b)]])
print('mats', mats)
for sec in m.sections:
    mic = mats[sec.material]
    try:
        slots = mm._param_slots(p, mic, 'TextureParameterValues')
        tex = {k: p.exports[struct.unpack_from('<i', p.data, v)[0] - 1].name for k, v in slots.items() if struct.unpack_from('<i', p.data, v)[0] > 0}
    except Exception as e:
        tex = repr(e)
    print(' ', mic, tex)
for n in ('Raiden_B_DIFF', 'Raiden_B_Norm', 'Raiden_B_Pmsk'):
    tx = mkx_texture.read_texture(p, n)
    print(n, tx.width, tx.height, tx.format, tx.srgb, [(mp.width, mp.size) for mp in tx.mips][:3], len(tx.mips))
print([e.name for e in p.exports if e.class_name == 'Texture2D'])
hp, hm, hs, hmats = load(ORIG, 'Raiden_B_Hat_sk')
hn, hpar, hq, ht = mesh_skeleton(hp, hm)
hwb, hwq = world_bones(hn, hpar, hq, ht)
print('hat bones', hn, 'bone_map', hm.chunks[0].bone_map, {k: v.round(2) for k, v in hwb.items()}, [x.round(3) for x in hwq])
print('hat mats', hmats)
print('hat bbox', hs['positions'].min(0).round(1), hs['positions'].max(0).round(1))
for e in p.exports:
    if e.class_name != 'SkeletalMeshSocket':
        continue
    ss, _ = mm._tag_list(p, e.offset)
    by = {x.name: x for x in ss}
    if 'm_SocketName' in by and p.names[struct.unpack_from('<i', p.data, by['m_SocketName'].value)[0]] == 'Hat_Attach':
        print('socket', e.name, {x.name: x.typ for x in ss})
        print('  bone', p.names[struct.unpack_from('<i', p.data, by['BoneName'].value)[0]])
        for k in ('m_RelativeLocation', 'm_RelativeRotation', 'RelativeScale'):
            if k in by:
                print(' ', k, struct.unpack_from('<3f' if k != 'm_RelativeRotation' else '<3i', p.data, by[k].value))
