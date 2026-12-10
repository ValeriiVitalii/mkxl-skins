"""Карты шейдеров в конце SeekFreeShaderCache: какому материалу принадлежит шейдер и где лежат копии карты.

За последним блоком DXBC кеша идут карты по материалам. Карта — записи (тип шейдера FName 8 байт, 1 байт, 16 байт
ID шейдера) по фабрикам вершин; закрывают её GUID материала, длина и имя материала строкой. ID шейдера повторяется
и за самим блоком: CRC, 16 байт, 4 байта, ID. GUID лежит в экспорте материала, по нему различаются одноимённые
материалы разных наборов (BaseMaterials_TraitWipe.CHAR_Costume_MAT и другие CHAR_Costume_MAT).

Если материал — копия чужого объекта (полный путь начинается с другого пакета, Package.object_path), его карта с
тем же GUID лежит и в других пакетах. Игра может взять объект из любого из них, поэтому правку повторяют во всех
(docs/skin-pitfalls.md, docs/effect-search.md).

Запуск из корня репозитория:
    .venv/bin/python tools/mkx_shadermap.py ПАКЕТ                      карты: кеш, путь материала, шейдеров
    .venv/bin/python tools/mkx_shadermap.py ПАКЕТ --material ПУТЬ      шейдеры карты материала (конец пути) и
                                                                      выражения его хвоста (параметры для cb0)
    .venv/bin/python tools/mkx_shadermap.py ПАКЕТ --dis СМЕЩЕНИЕ       код шейдера текстом (смещение из --material)
    .venv/bin/python tools/mkx_shadermap.py ПАКЕТ --fnv ХЕШ [ХЕШ ...]  чьи шейдеры с хешами 3DMigoto
    .venv/bin/python tools/mkx_shadermap.py ПАКЕТ --copies ПАПКА       в каких пакетах папки те же карты
"""
import argparse
import os
import re
import struct
import sys
from dataclasses import dataclass

import mkx_dxbc
import mkx_hvs
import mkx_material
from mkx_package import Package

# Имя материала строкой: длина с нулём (int32), буквы, ноль.
_NAME = re.compile(rb'([\x05-\x60])\x00\x00\x00([A-Za-z][A-Za-z0-9_]{3,})\x00')


@dataclass
class ShaderMap:
    cache: str      # экспорт ShaderCache
    material: str   # имя материала строкой из карты
    guid: bytes
    shaders: list   # [(тип шейдера, mkx_dxbc.Blob)] в порядке записей
    owner: int = 0  # экспорт материала с этим GUID (с 1), 0 — материал не в этом пакете


def shader_id(data, blob):
    end = blob.offset + blob.size
    return bytes(data[end + 24:end + 40])


def fnv1_64(data):
    """Хеш 3DMigoto (FNV-1, 64 бита, начальное значение 0) по байтам блока DXBC: имена файлов ShaderFixes модов."""
    h = 0
    for c in data:
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF ^ c
    return h


def shader_maps(pkg):
    data = bytes(pkg.data)
    materials = [(i + 1, e) for i, e in enumerate(pkg.exports) if e.class_name == 'Material']
    out = []
    for cache in (e for e in pkg.exports if e.class_name == 'ShaderCache'):
        blobs = mkx_dxbc.blobs(pkg, cache)
        if not blobs:
            continue
        by_id = {shader_id(data, b): b for b in blobs}
        prev = max(b.offset + b.size + 40 for b in blobs)
        for m in _NAME.finditer(data, prev, cache.offset + cache.size):
            name = m.group(2)
            if m.group(1)[0] != len(name) + 1:
                continue
            at = m.start()
            shaders = []
            for q in range(prev + 9, at - 16):
                blob = by_id.get(data[q:q + 16])
                if blob is None:
                    continue
                index, number = struct.unpack_from('<ii', data, q - 9)
                if 0 < index < len(pkg.names) and number == 0:
                    shaders.append((pkg.names[index], blob))
            guid = data[at - 16:at]
            owner = next((i for i, e in materials if data.find(guid, e.offset, e.offset + e.size) >= 0), 0)
            out.append(ShaderMap(cache.name, name.decode(), guid, shaders, owner))
            prev = m.end()
    return out


def pixel_shaders(maps, guids):
    """Блоки пиксельных шейдеров (TNoxPixelShader…, цвет на экране) из карт с этими GUID, по смещению."""
    return {b.offset: (m, kind, b) for m in maps if m.guid in guids
            for kind, b in m.shaders if kind.startswith('TNoxPixelShader')}


def set_guids(pkg, maps, outer):
    """GUID карт материалов, чей внешний пакет называется outer (BaseMaterials_TraitWipe)."""
    return {m.guid for m in maps if m.owner and pkg.object_path(m.owner).split('.')[-2] == outer}


def copies(guids, paths):
    """(путь, сколько из guids) для пакетов, где лежат карты с этими GUID. Пакеты, которые не читаются, пропускает."""
    for path in paths:
        try:
            data = bytes(Package.load(path).data)
        except Exception:  # noqa: BLE001 — звуковые и служебные пакеты другого формата
            continue
        found = sum(1 for g in guids if data.find(g) >= 0)
        if found:
            yield path, found


def _report(pkg, maps, args):
    data = bytes(pkg.data)
    owner = {m.owner: pkg.object_path(m.owner) for m in maps if m.owner}
    path = lambda m: owner.get(m.owner, f'?.{m.material}')  # noqa: E731
    if args.material:
        for m in maps:
            if path(m).endswith(args.material):
                print(f'{m.cache} {path(m)} GUID {m.guid.hex()}')
                for kind, b in m.shaders:
                    frozen = ' заморожен' if mkx_hvs.is_frozen(pkg, b.offset, b.offset + b.size + 4) else ''
                    print(f'  {kind:64} @{b.offset:#x} {b.size:6} fnv {fnv1_64(data[b.offset:b.offset + b.size]):016x}'
                          f'{frozen}')
                if m.owner:
                    print('  выражения хвоста по порядку (векторы, затем скаляры — регистры cb0 подряд):')
                    for u in mkx_material.uniform_expressions(pkg, pkg.exports[m.owner - 1]):
                        value = ', '.join(f'{v:g}' for v in u.value)
                        print(f'    {u.kind:26} {u.param:34} {value}')
    elif args.dis is not None:
        blob = next((b for m in maps for _, b in m.shaders if b.offset == args.dis), None)
        if blob is None:
            raise SystemExit(f'нет шейдера со смещением {args.dis:#x} в картах пакета')
        print('\n'.join(mkx_dxbc.disassemble(pkg.data, blob)))
    elif args.fnv:
        want = {int(h, 16) for h in args.fnv}
        seen = {}
        for m in maps:
            for kind, b in m.shaders:
                h = seen.setdefault(b.offset, fnv1_64(data[b.offset:b.offset + b.size]))
                if h in want:
                    print(f'{h:016x} {m.cache} @{b.offset:#x} {kind} {path(m)}')
    elif args.copies:
        guids = {m.guid for m in maps if m.owner}
        files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(args.copies) for f in fs if f.endswith('.xxx'))
        for file, found in copies(guids, files):
            print(f'{found:4} из {len(guids)}  {file}')
    else:
        for m in maps:
            print(f'{m.cache:24} {len(m.shaders):3} {path(m)}')


def main(argv=None):
    ap = argparse.ArgumentParser(description='Карты шейдеров пакета: чей шейдер и где копии карт')
    ap.add_argument('package')
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--material', help='конец пути материала: BaseMaterials_TraitWipe.CHAR_Costume_MAT')
    group.add_argument('--fnv', nargs='+', help='хеши 3DMigoto (имена файлов ShaderFixes)')
    group.add_argument('--copies', help='папка с пакетами игры (Asset)')
    group.add_argument('--dis', type=lambda x: int(x, 0), help='смещение блока DXBC: 0x167528 или 1471752')
    args = ap.parse_args(argv)
    pkg = Package.load(args.package)
    _report(pkg, shader_maps(pkg), args)


if __name__ == '__main__':
    sys.exit(main())
