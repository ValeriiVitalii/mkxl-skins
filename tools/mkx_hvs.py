"""Проверка файлов при запуске MK10: HVSFileHashCheck::vCheckFileHash в MK10.exe (разобрано по MK10.pdb, 9.12.2026).

Перед первым кадром игра обходит X64TOC и для каждого файла сверяет точный размер и хеш (третье поле строки).
Хеш считается не по всему файлу, а по пяти окнам: первое — с начала файла, шаг до следующего задаёт последний байт
прочитанного куска. Окна лежат в первых 1–2 МБ сжатого файла, поэтому правки дальше проверку проходят. Несовпадение
даёт окно «проверьте целостность кеша игры MKX».

Проверить файлы в игре так же, как она при запуске (по умолчанию — пакеты всех пунктов Skins/):
    python3 mkx_hvs.py <MK10> [файл.xxx ...]
Какие объекты пакета нельзя менять (их сжатые команды лежат в проверяемых байтах):
    python3 mkx_hvs.py --frozen <пакет.xxx> [...]
"""
import argparse
import bisect
import glob
import json
import os
import struct
import sys

CHUNK = 0x8000
MAX_CHUNKS = 5
SKIPPED = ('bgnd_', 'loadscreen_', 'snd_', 'movies\\', 'billboard_\\', 'galleryart\\', 'ui_')


def is_checked(toc_path):
    """Файлы с этими подстроками в пути (в нижнем регистре) игра не проверяет, например UI_PS_TREMOR_SCRIPTASSETS."""
    return not any(s in toc_path.lower() for s in SKIPPED)


def _hashed(n):
    """Какие байты куска длины n идут в хеш: (начало, длина). У полного куска — только середина. Игра берёт слова,
    пока смещение меньше счётчика, поэтому длина округляется вверх до слова."""
    if n <= 0x4000:
        start, count = 0, n - 4
    elif n <= CHUNK:
        start, count = n >> 2, (n >> 1) - 4
    else:
        raise ValueError(n)
    return start, max(0, (count + 3) // 4 * 4)


def _chunks(data):
    """(смещение, длина) прочитанных кусков. Последний байт каждого, кроме последнего, задаёт шаг."""
    out, off = [], 0
    while len(out) < MAX_CHUNKS:
        n = min(CHUNK, len(data) - off)
        out.append((off, n))
        off += max(data[off + n - 1] << 11, 0x10000)
        if off + CHUNK >= len(data):
            break
    return out


def file_hash(data):
    """Хеш, который игра сравнивает с третьим полем X64TOC: FNV-1a по 32-битным словам окон, окна через XOR."""
    total = 0
    for off, n in _chunks(data):
        start, count = _hashed(n)
        h = 0x811c9dc5
        for (word,) in struct.iter_unpack('<I', data[off + start:off + start + count]):
            h = ((h ^ word) * 0x1000193) & 0xFFFFFFFF
        total ^= h
    return total


def checked_ranges(data):
    """Диапазоны байт [начало, конец), от которых зависит хеш: окна и байты шага между ними."""
    chunks = _chunks(data)
    ranges = []
    for i, (off, n) in enumerate(chunks):
        start, count = _hashed(n)
        ranges.append((off + start, off + start + count))
        if i + 1 < len(chunks):
            ranges.append((off + n - 1, off + n))
    return ranges


def last_checked(data):
    """Конец последнего байта, от которого зависит хеш. Всё дальше игра при запуске не читает."""
    return max(end for _, end in checked_ranges(data))


def clip(ranges, start, end):
    """Части диапазонов ranges внутри [start, end) в координатах от start."""
    return [(max(a, start) - start, min(b, end) - start) for a, b in ranges if a < end and b > start]


def editable_from(pkg):
    """Распакованное смещение, с которого правки пакета (mkx_package.Package) не ограничены ничем.

    С этого места начинаются чанки, которые в сжатом файле лежат за последним проверяемым байтом: их можно пережимать
    как угодно. Раньше Package.save сохраняет сжатую длину каждого блока и дословно оставляет команды в проверяемых
    байтах, поэтому там нельзя менять только замороженные байты (frozen_ranges).
    """
    from mkx_package import CHUNK_ENTRY, CHUNK_TABLE_OFF
    last = last_checked(pkg._file)
    for i, ch in enumerate(pkg.chunks):
        if CHUNK_ENTRY.unpack_from(pkg.header, CHUNK_TABLE_OFF + i * CHUNK_ENTRY.size)[2] >= last:
            return ch.uncomp_off
    return len(pkg.data)


def frozen_ranges(pkg):
    """Распакованные байты пакета, которые Package.save не даст менять из-за проверки при запуске: [(начало, конец)]
    по порядку.

    Это литералы, которые лежат в проверяемых байтах файла, и совпадения, команда которых (вместе с её 1–3
    литералами) задевает проверяемые байты: и их выход, и источник, откуда они копируют. Правка любого одного
    такого байта — ValueError. Правка остальных байт до editable_from обычно проходит, но не обязана: участок между
    замороженными командами должен пережаться ровно в прежнюю длину.
    """
    if getattr(pkg, '_frozen', None) is None:
        import mkx_lzo
        ranges = checked_ranges(pkg._file)
        out = []
        for b in pkg.layout():
            keep = clip(ranges, b.pos, b.pos + b.size)
            if keep:
                raw = pkg.chunks[b.chunk].payloads[b.index]
                out += [(b.out + x, b.out + y) for x, y in mkx_lzo.frozen(raw, keep)]
        pkg._frozen = mkx_lzo.merge(out)
    return pkg._frozen


def frozen_count(ranges, start, end):
    """Сколько байт [start, end) попадает в отсортированные непересекающиеся ranges."""
    i = max(0, bisect.bisect_right(ranges, (start,)) - 1)
    n = 0
    for a, b in ranges[i:]:
        if a >= end:
            break
        n += max(0, min(b, end) - max(a, start))
    return n


def is_frozen(pkg, start, end):
    """Задевает ли правка распакованных байт [start, end) замороженные байты пакета (frozen_ranges)."""
    return frozen_count(frozen_ranges(pkg), start, end) > 0


def frozen_objects(pkg):
    """Что в пакете заморожено: (таблицы, объекты).

    Таблицы — [(название, заморожено байт, всего байт)]: имён, импортов, экспортов и «прочее» (замороженное вне
    таблиц и объектов). Объекты — [(класс, имя, заморожено, размер)] с замороженными байтами, больше — раньше.
    """
    from mkx_package import (EXPORT_COUNT_OFF, EXPORT_ENTRY, EXPORT_OFFSET_OFF, IMPORT_COUNT_OFF, IMPORT_ENTRY,
                             IMPORT_OFFSET_OFF, NAME_OFFSET_OFF)
    fr = frozen_ranges(pkg)
    d = pkg.data
    names = struct.unpack_from('<Q', d, NAME_OFFSET_OFF)[0]
    names_end = names + sum(4 + len(n) + 1 for n in pkg.names)
    imports = struct.unpack_from('<Q', d, IMPORT_OFFSET_OFF)[0]
    imports_end = imports + struct.unpack_from('<I', d, IMPORT_COUNT_OFF)[0] * IMPORT_ENTRY.size
    exports = struct.unpack_from('<Q', d, EXPORT_OFFSET_OFF)[0]
    exports_end = exports + struct.unpack_from('<I', d, EXPORT_COUNT_OFF)[0] * EXPORT_ENTRY.size
    spans = [('таблица имён', names, names_end), ('таблица импортов', imports, imports_end),
             ('таблица экспортов', exports, exports_end)]
    tables = [(name, frozen_count(fr, a, b), b - a) for name, a, b in spans]
    objects = [(e.class_name, e.name, frozen_count(fr, e.offset, e.offset + e.size), e.size) for e in pkg.exports]
    objects = sorted((o for o in objects if o[2]), key=lambda o: (-o[2], o[0], o[1]))
    other = sum(b - a for a, b in fr) - sum(t[1] for t in tables) - sum(o[2] for o in objects)
    return tables + [('прочее', other, None)], objects


def _num(n):
    return f'{n:,}'.replace(',', ' ')


def print_frozen(path):
    from mkx_package import Package
    pkg = Package.load(path)
    tables, objects = frozen_objects(pkg)
    total = sum(b - a for a, b in frozen_ranges(pkg))
    print(f'{os.path.basename(path)}: заморожено {_num(total)} байт распакованных данных; '
          f'без ограничений — с {editable_from(pkg):#x}')
    print(f'{"заморожено":>12} {"всего":>12}  что')
    for name, n, size in tables:
        print(f'{_num(n):>12} {_num(size) if size is not None else "":>12}  {name}')
    for cls, name, n, size in objects:
        print(f'{_num(n):>12} {_num(size):>12}  {cls}:{name}')


def check(orig, res, name):
    """ValueError, если игра при запуске отличит res от оригинала orig."""
    if len(res) != len(orig) or file_hash(res) != file_hash(orig):
        raise ValueError(f'{name}: изменены байты, которые игра сверяет при запуске (mkx_hvs), игра не запустится')


def read_toc(game):
    """{имя файла в нижнем регистре: (размер, хеш, путь)} из X64TOCClear.txt: «размер 0 хеш 0 группа путь флаг»."""
    out = {}
    for line in open(os.path.join(game, 'X64TOCClear.txt'), encoding='latin-1'):
        p = line.split()
        if len(p) >= 6:
            out[p[5].rsplit('\\', 1)[-1].lower()] = (int(p[0]), int(p[2]), p[5])
    return out


def check_game(game, files=None):
    """[(файл, пройдёт ли проверку)] для файлов из Asset/. Файл, которого нет в оглавлении, игра не проверяет."""
    toc = read_toc(game)
    if files is None:
        skins = [json.load(open(meta, encoding='utf-8')) for meta in glob.glob(os.path.join(game, 'Skins', '*', 'skin.json'))]
        # У комплекта (формат 2) список файлов лежит в files, у отдельного пункта — в packages.
        files = sorted({f for skin in skins for f in skin.get('files', skin.get('packages', {}))})
    out = []
    for name in files:
        entry = toc.get(name.lower())
        ok = True
        if entry and is_checked(entry[2]):
            data = open(os.path.join(game, 'Asset', name), 'rb').read()
            ok = len(data) == entry[0] and file_hash(data) == entry[1]
        out.append((name, ok))
    return out


def main():
    ap = argparse.ArgumentParser(description='Пройдут ли файлы игры проверку хешей при запуске')
    ap.add_argument('game', nargs='?', help='папка игры MK10')
    ap.add_argument('files', nargs='*', help='файлы в Asset/; по умолчанию пакеты всех пунктов Skins/')
    ap.add_argument('--frozen', nargs='+', metavar='ПАКЕТ',
                    help='вместо проверки: какие объекты пакетов .xxx нельзя менять (frozen_ranges)')
    args = ap.parse_args()
    if args.frozen:
        for path in args.frozen:
            print_frozen(path)
        return 0
    if not args.game:
        ap.error('нужна папка игры MK10 или --frozen')
    result = check_game(args.game, args.files or None)
    for name, ok in result:
        print(('ok    ' if ok else 'FAIL  ') + name)
    return 0 if all(ok for _, ok in result) else 1


if __name__ == '__main__':
    sys.exit(main())
