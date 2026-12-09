"""Проверка файлов при запуске MK10: HVSFileHashCheck::vCheckFileHash в MK10.exe (разобрано по MK10.pdb, 9.12.2026).

Перед первым кадром игра обходит X64TOC и для каждого файла сверяет точный размер и хеш (третье поле строки).
Хеш считается не по всему файлу, а по пяти окнам: первое — с начала файла, шаг до следующего задаёт последний байт
прочитанного куска. Окна лежат в первых 1–2 МБ сжатого файла, поэтому правки дальше проверку проходят. Несовпадение
даёт окно «проверьте целостность кеша игры MKX».

Проверить файлы в игре так же, как она при запуске (по умолчанию — пакеты всех пунктов Skins/):
    python3 mkx_hvs.py <MK10> [файл.xxx ...]
"""
import argparse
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


def editable_from(pkg):
    """Распакованное смещение, с которого правки пакета (mkx_package.Package) не трогают хеш.

    Правка блока меняет его сжатые байты, заголовок его чанка и сдвигает всё дальше. Поэтому править можно только чанки,
    которые в сжатом файле начинаются после последнего проверяемого байта.
    """
    from mkx_package import CHUNK_ENTRY, CHUNK_TABLE_OFF
    last = last_checked(pkg._file)
    for i, ch in enumerate(pkg.chunks):
        if CHUNK_ENTRY.unpack_from(pkg.header, CHUNK_TABLE_OFF + i * CHUNK_ENTRY.size)[2] >= last:
            return ch.uncomp_off
    return len(pkg.data)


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
        files = sorted({f for meta in glob.glob(os.path.join(game, 'Skins', '*', 'skin.json'))
                        for f in json.load(open(meta, encoding='utf-8'))['packages']})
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
    ap.add_argument('game', help='папка игры MK10')
    ap.add_argument('files', nargs='*', help='файлы в Asset/; по умолчанию пакеты всех пунктов Skins/')
    args = ap.parse_args()
    result = check_game(args.game, args.files or None)
    for name, ok in result:
        print(('ok    ' if ok else 'FAIL  ') + name)
    return 0 if all(ok for _, ok in result) else 1


if __name__ == '__main__':
    sys.exit(main())
