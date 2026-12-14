import sys, struct
from mkx_skelmesh import read_mesh
from mkx_package import Package
import mkx_material as mm
p = Package.load(sys.argv[1]); m = read_mesh(p, sys.argv[2]); d = p.data
def oname(i):
    if i > 0: return f'{p.exports[i-1].class_name}:{p.exports[i-1].name}'
    return f'import{i}' if i < 0 else 'None'
by = {s.name: s for s in m.tags}
mats = mm.get_object_refs(p, None, None) if False else struct.unpack_from(f'<{struct.unpack_from("<i", d, by["Materials"].value)[0]}i', d, by['Materials'].value + 4)
for i, (s, c) in enumerate(zip(m.sections, m.chunks)):
    print(f'section {i}: {oname(mats[s.material]):50} tris {s.triangles:5} verts {c.rigid + c.soft:5} bones {len(c.bone_map)}')
print('Skeleton', oname(struct.unpack_from('<i', d, by['Skeleton'].value)[0]))
n = struct.unpack_from('<i', d, by['SocketSets'].value)[0]
for r in struct.unpack_from(f'<{n}i', d, by['SocketSets'].value + 4): print(' socketset', oname(r))
for nm in ('AlternateMaterialSets', 'MaterialSlotMapping', 'MeshMaterialVisibilityRegions', 'DismembermentRegionNames', 'DismembermentAssetNames', 'DLCSocketSetPaths', 'LODInfo'):
    s = by[nm]
    raw = bytes(d[s.value:s.end])
    print('==', nm, s.size)
    # crude nested tag dump
    def walk(pos, end, depth):
        while pos < end:
            try:
                nmi = struct.unpack_from('<q', d, pos)[0]
                if not (0 <= nmi < len(p.names)): return pos
                name = p.names[nmi]
                if name == 'None': return pos + 8
                typ = p.names[struct.unpack_from('<q', d, pos + 8)[0]]
                size = struct.unpack_from('<i', d, pos + 16)[0]
            except Exception: return pos
            val = pos + 24 + (8 if typ == 'StructProperty' else 0)
            if typ == 'BoolProperty': size = 4
            ex = ''
            if typ == 'ObjectProperty': ex = oname(struct.unpack_from('<i', d, val)[0])
            elif typ == 'NameProperty': ex = p.names[struct.unpack_from('<i', d, val)[0]]
            elif typ == 'IntProperty': ex = struct.unpack_from('<i', d, val)[0]
            elif typ == 'FloatProperty': ex = struct.unpack_from('<f', d, val)[0]
            elif typ == 'StrProperty': ex = bytes(d[val+4:val+size-1]).decode('latin-1')
            elif typ == 'ArrayProperty':
                cnt = struct.unpack_from('<i', d, val)[0]
                ex = f'n={cnt}'
                if size == 4 + 4*cnt: ex += ' ' + str([oname(x) if abs(x) < 8000 and x else x for x in struct.unpack_from(f'<{cnt}i', d, val+4)])
                elif size == 4 + 8*cnt: ex += ' ' + str([p.names[x] if 0 <= x < len(p.names) else x for x in struct.unpack_from(f'<{cnt}q', d, val+4)])
            print('   ' * depth + f'{name} {typ} {size} {ex}')
            pos = val + size
        return pos
    cnt = struct.unpack_from('<i', d, s.value)[0]
    q = s.value + 4
    if s.typ == 'ArrayProperty':
        for i in range(cnt):
            print(f'  [{i}]')
            q2 = walk(q, s.end, 2)
            if q2 == q:
                print('    raw', raw[:200].hex(' ', 4)); break
            q = q2
    else:
        print('    raw', raw.hex(' ', 4))
