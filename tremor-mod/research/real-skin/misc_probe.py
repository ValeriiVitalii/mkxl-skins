import os, struct, sys, numpy as np
from donor import ROOT, GAME
from mkx_package import Package
import mkx_material as mm
p = Package.load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx')); d = p.data
def oname(i): return f'{p.exports[i-1].class_name}:{p.exports[i-1].name}' if i > 0 else (f'import{i}' if i < 0 else 'None')
# сокеты
for e in p.exports:
    if e.class_name == 'SkeletalMeshSocketSet' and (e.name.startswith('Tremor_A_Bone') or e.name.startswith('MaleTall')):
        spans, _ = mm._tag_list(p, e.offset)
        for s in spans:
            if s.typ == 'ArrayProperty':
                n = struct.unpack_from('<i', d, s.value)[0]
                refs = struct.unpack_from(f'<{n}i', d, s.value + 4)
                socks = []
                for r in refs:
                    se = p.exports[r - 1]
                    ss, _ = mm._tag_list(p, se.offset)
                    by = {x.name: x for x in ss}
                    nm = p.names[struct.unpack_from('<i', d, by['SocketName'].value)[0]] if 'SocketName' in by else '?'
                    bn = p.names[struct.unpack_from('<i', d, by['BoneName'].value)[0]] if 'BoneName' in by else '?'
                    socks.append(f'{nm}@{bn}')
                print(e.name, s.name, n, socks)
print()
for mic in ('TR_A1_Skin_MIC', 'TR_A1_Metal_MIC', 'TR_A1_Leather1_MIC'):
    try:
        print(mic, 'vector:', sorted(mm.vector_params(p, mic)), '\n   scalar:', {k: round(v, 3) for k, v in mm.scalar_params(p, mic).items()})
        e = p.export(mic); spans, _ = mm._tag_list(p, e.offset)
        for s in spans:
            if s.name == 'Parent': print('   parent', oname(struct.unpack_from('<i', d, s.value)[0]))
            if s.name == 'TextureParameterValues':
                slots = mm._param_slots(p, mic, 'TextureParameterValues')
                print('   textures:', {k: oname(struct.unpack_from('<i', d, v)[0]) for k, v in slots.items()})
    except Exception as ex: print(mic, 'ERR', ex)
print('Texture2D:', [e.name for e in p.exports if e.class_name == 'Texture2D'])
e = next(x for x in p.exports if x.class_name == 'CharacterAsset')
print('CharacterAsset raw:', bytes(d[e.offset:e.offset + e.size])[:476].hex(' ', 4))
