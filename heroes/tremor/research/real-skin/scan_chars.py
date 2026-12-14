"""Обходит пакеты персонажей в папке игры (только чтение) и собирает сводку по мешам: секции, материалы, скелет."""
import glob, json, os, struct, sys
from mkx_skelmesh import read_mesh, read_streams, mesh_skeleton
from mkx_package import Package
GAME = os.path.expanduser('~/Library/Application Support/PixelPort/GameData/prefixes/free-steam/drive_c/Program Files (x86)/Steam/steamapps/common/MK10/Asset')
out = {}
files = sorted(f for f in glob.glob(os.path.join(GAME, '*.xxx')) if os.path.basename(f).lower().startswith('char_') and 'scriptassets' not in f.lower())
for f in files:
    base = os.path.basename(f)
    try:
        p = Package.load(f)
    except Exception as ex:
        out[base] = {'error': str(ex)}; print(base, 'ERR', ex, flush=True); continue
    info = {'meshes': []}
    for e in p.exports:
        if e.class_name != 'SkeletalMesh' or 'Xray' in e.name:
            continue
        try:
            m = read_mesh(p, e.name)
            by = {s.name: s for s in m.tags}
            d = p.data
            n = struct.unpack_from('<i', d, by['Materials'].value)[0]
            mats = [p.exports[r - 1].name if r > 0 else str(r) for r in struct.unpack_from(f'<{n}i', d, by['Materials'].value + 4)]
            ss = []
            if 'SocketSets' in by:
                n = struct.unpack_from('<i', d, by['SocketSets'].value)[0]
                ss = [p.exports[r - 1].name if r > 0 else str(r) for r in struct.unpack_from(f'<{n}i', d, by['SocketSets'].value + 4)]
            names, parents, q, t = mesh_skeleton(p, m)
            info['meshes'].append({'name': e.name, 'size': e.size, 'tris': sum(s.triangles for s in m.sections),
                                   'sections': [[mats[s.material] if s.material < len(mats) else '?', s.triangles] for s in m.sections],
                                   'bones': len(names), 'socket_sets': ss, 'bone_names': names})
        except Exception as ex:
            info['meshes'].append({'name': e.name, 'error': repr(ex)})
    out[base] = info
    print(base, [(m['name'], m.get('bones'), m.get('tris'), m.get('error')) for m in info['meshes']], flush=True)
json.dump(out, open('data/char_scan.json', 'w'))
