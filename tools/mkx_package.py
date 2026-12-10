import struct
from dataclasses import dataclass, field
from typing import NamedTuple

import mkx_hvs
import mkx_lzo

PACKAGE_TAG = 0x9E2A83C1
# NRS (MK10, ver 677/157) summary: fixed offsets, verified against CHAR_Tremor_A.xxx.
NAME_COUNT_OFF = 0x35
NAME_OFFSET_OFF = 0x39
EXPORT_COUNT_OFF = 0x41
EXPORT_OFFSET_OFF = 0x45
IMPORT_COUNT_OFF = 0x4D
IMPORT_OFFSET_OFF = 0x51
CHUNK_COUNT_OFF = 0xA1
CHUNK_TABLE_OFF = 0xA5
CHUNK_ENTRY = struct.Struct('<QIQI')  # uncomp_off, uncomp_size, comp_off, comp_size (with chunk header)
CHUNK_HDR = struct.Struct('<QQQQ')  # tag, block size, comp size (payload), uncomp size
BLOCK = struct.Struct('<QQ')  # comp size, uncomp size
FILE_ALIGN = 0x10000
# Field positions (in int32 units) are what matters: import [5,6] = object name; export [0] = class,
# [3,4] = object name, [13] = serial size, [14] = serial offset in the uncompressed stream.
IMPORT_ENTRY = struct.Struct('<11i')
EXPORT_ENTRY = struct.Struct('<22i')


@dataclass
class Export:
    name: str
    class_name: str
    offset: int
    size: int


@dataclass
class Chunk:
    uncomp_off: int
    uncomp_size: int
    block_size: int
    blocks: list  # [(comp_size, uncomp_size)]
    payloads: list = field(repr=False)  # compressed bytes per block


class BlockPos(NamedTuple):
    chunk: int
    index: int
    pos: int  # сжатые байты в исходном файле
    size: int
    out: int  # смещение в распакованных данных
    unc: int


class Package:
    def __init__(self):
        self.header = b''
        self.chunks = []
        self.data = bytearray()
        self._orig = b''
        self._file = b''
        self.names = []

    @classmethod
    def load(cls, path):
        p = cls()
        d = open(path, 'rb').read()
        count = struct.unpack_from('<I', d, CHUNK_COUNT_OFF)[0]
        entries = [CHUNK_ENTRY.unpack_from(d, CHUNK_TABLE_OFF + i * CHUNK_ENTRY.size) for i in range(count)]
        table_end = CHUNK_TABLE_OFF + count * CHUNK_ENTRY.size
        p.header = d[:entries[0][2]]
        view_header = p.header[:CHUNK_TABLE_OFF] + p.header[table_end:]
        if len(view_header) != entries[0][0]:
            raise ValueError('chunk table layout differs from the expected NRS format')
        total = max(u_off + u_size for u_off, u_size, _, _ in entries)
        p.data = bytearray(total)
        p.data[:len(view_header)] = view_header
        for u_off, u_size, c_off, c_size in entries:
            tag, bs, payload, us = CHUNK_HDR.unpack_from(d, c_off)
            if tag != PACKAGE_TAG or us != u_size or CHUNK_HDR.size + payload + 16 * len(range(0, us, bs)) != c_size:
                raise ValueError(f'bad chunk at {c_off:#x}')
            n = (us + bs - 1) // bs
            blocks = [BLOCK.unpack_from(d, c_off + CHUNK_HDR.size + BLOCK.size * i) for i in range(n)]
            pos = c_off + CHUNK_HDR.size + BLOCK.size * n
            payloads, out = [], u_off
            for comp, unc in blocks:
                raw = d[pos:pos + comp]
                payloads.append(raw)
                p.data[out:out + unc] = mkx_lzo.decompress(raw, unc)
                pos += comp
                out += unc
            p.chunks.append(Chunk(u_off, u_size, bs, blocks, payloads))
        p._orig = bytes(p.data)
        p._file = d
        p._parse_names()
        p._parse_objects()
        return p

    def _fname(self, idx, number):
        return self.names[idx] + (f'_{number - 1}' if number else '')

    def _parse_objects(self):
        icount = struct.unpack_from('<I', self.data, IMPORT_COUNT_OFF)[0]
        ioff = struct.unpack_from('<Q', self.data, IMPORT_OFFSET_OFF)[0]
        ecount = struct.unpack_from('<I', self.data, EXPORT_COUNT_OFF)[0]
        eoff = struct.unpack_from('<Q', self.data, EXPORT_OFFSET_OFF)[0]
        imports = [IMPORT_ENTRY.unpack_from(self.data, ioff + i * IMPORT_ENTRY.size) for i in range(icount)]
        raw = [EXPORT_ENTRY.unpack_from(self.data, eoff + i * EXPORT_ENTRY.size) for i in range(ecount)]

        def obj_name(index):
            if index < 0:
                imp = imports[-index - 1]
                return self._fname(imp[5], imp[6])
            if index > 0:
                return self._fname(raw[index - 1][3], raw[index - 1][4])
            return 'Class'

        self.exports = [Export(self._fname(e[3], e[4]), obj_name(e[0]), e[14], e[13]) for e in raw]
        self._imports, self._export_entries = imports, raw

    def object_path(self, index):
        """Полный путь объекта через точку, от внешнего пакета: index > 0 — экспорт (с 1), < 0 — импорт.

        Путь — это имя объекта в игре, а не файл, где он лежит: собранный пакет несёт копии чужих объектов под их
        путями (в CHAR_Raiden_B лежит Characters.CHAR.Raiden.CHAR_Raiden_A.BaseMaterials_*).
        """
        parts = []
        while index:
            if index < 0:
                entry = self._imports[-index - 1]
                parts.append(self._fname(entry[5], entry[6]))
                index = entry[4]
            else:
                entry = self._export_entries[index - 1]
                parts.append(self._fname(entry[3], entry[4]))
                index = entry[2]
        return '.'.join(reversed(parts))

    def export(self, name):
        found = [e for e in self.exports if e.name == name]
        if len(found) != 1:
            raise KeyError(f'{name}: found {len(found)} exports')
        return found[0]

    def chunk_pos(self, i):
        """Смещение чанка i (его заголовка) в исходном файле."""
        return CHUNK_ENTRY.unpack_from(self.header, CHUNK_TABLE_OFF + i * CHUNK_ENTRY.size)[2]

    def layout(self):
        """Где лежит каждый блок в исходном файле: [BlockPos] по порядку."""
        out = []
        for ci, ch in enumerate(self.chunks):
            pos, off = self.chunk_pos(ci) + CHUNK_HDR.size + BLOCK.size * len(ch.blocks), ch.uncomp_off
            for bi, (comp, unc) in enumerate(ch.blocks):
                out.append(BlockPos(ci, bi, pos, comp, off, unc))
                pos += comp
                off += unc
        return out

    def _parse_names(self):
        count = struct.unpack_from('<I', self.data, NAME_COUNT_OFF)[0]
        pos = struct.unpack_from('<Q', self.data, NAME_OFFSET_OFF)[0]
        names = []
        for _ in range(count):
            ln = struct.unpack_from('<i', self.data, pos)[0]
            names.append(self.data[pos + 4:pos + 4 + ln - 1].decode('latin-1'))
            pos += 4 + ln
        self.names = names

    def save(self, path, target_size=None):
        """Записать пакет; с target_size файл добивается ровно до этого размера.

        Игра сверяет размер каждого файла с оглавлением (X64TOC.txt) и при расхождении не запускается, поэтому
        изменённый пакет обязан сохранить размер. Ещё она хеширует окна первых мегабайт файла (mkx_hvs), и они
        обязаны остаться прежними. Поэтому блоки чанков, которые начинаются до последнего проверяемого байта,
        сохраняют сжатую длину (mkx_lzo.refit), а их команды в проверяемых диапазонах — остаются дословно.
        Правка байт, которые выдают эти команды (mkx_hvs.frozen_ranges), — ValueError. В конце хеш и проверяемые
        байты результата сверяются с исходным файлом.
        """
        view_len = self.chunks[0].uncomp_off
        if self.data[:view_len] != self._orig[:view_len]:
            raise ValueError('editing the package summary is not supported')
        ranges = mkx_hvs.checked_ranges(self._file) if self._file else []
        last = max((b for _, b in ranges), default=0)
        # Сжатые размеры блоков записаны в заголовке чанка: если он лежит до последнего проверяемого байта, длину
        # сохраняют все блоки чанка, даже лежащие дальше.
        fixed = {ci for ci in range(len(self.chunks)) if self.chunk_pos(ci) < last}
        payloads = [list(ch.payloads) for ch in self.chunks]
        untouched = []
        for b in self.layout():
            cur = self.data[b.out:b.out + b.unc]
            if cur == self._orig[b.out:b.out + b.unc]:
                if b.chunk not in fixed:
                    untouched.append(b)
                continue
            if b.chunk not in fixed:
                payloads[b.chunk][b.index] = mkx_lzo.compress(bytes(cur))
                continue
            keep = mkx_hvs.clip(ranges, b.pos, b.pos + b.size)
            try:
                payloads[b.chunk][b.index] = mkx_lzo.refit(payloads[b.chunk][b.index], cur, keep)
            except mkx_lzo.FrozenError as e:
                raise ValueError(f'байты пакета [{b.out + e.start:#x}, {b.out + e.end:#x}) заморожены — {e.reason}: '
                                 f'игра сверяет их сжатые команды при запуске (mkx_hvs.frozen_ranges), '
                                 f'правка не даст запустить игру') from None
            except ValueError as e:
                raise ValueError(f'блок {b.chunk}:{b.index} (байты пакета [{b.out:#x}, {b.out + b.unc:#x})) '
                                 f'не пересжать в прежние {b.size} байт, а игра сверяет начало файла при запуске '
                                 f'(mkx_hvs): {e}') from None

        def total():
            return len(self.header) + sum(
                CHUNK_HDR.size + BLOCK.size * len(row) + sum(map(len, row)) for row in payloads)

        if target_size is not None:
            # Изменённые текстуры редко жмутся так же хорошо, как оригинал: LZO1X-999 на нетронутых блоках
            # возвращает разницу, не меняя их содержимого. С конца и только в чанках, от которых не зависит
            # проверка при запуске (mkx_hvs).
            for b in reversed(untouched):
                if total() <= target_size:
                    break
                better = mkx_lzo.compress(bytes(self.data[b.out:b.out + b.unc]))
                if len(better) < len(payloads[b.chunk][b.index]):
                    payloads[b.chunk][b.index] = better
            if total() > target_size:
                raise ValueError(f'package needs {total()} bytes, more than the required {target_size}')

        header = bytearray(self.header)
        pos = len(header)
        body = bytearray()
        for i, (ch, row) in enumerate(zip(self.chunks, payloads)):
            chunk = bytearray(CHUNK_HDR.pack(PACKAGE_TAG, ch.block_size, sum(map(len, row)), ch.uncomp_size))
            for raw, (_, unc) in zip(row, ch.blocks):
                chunk += BLOCK.pack(len(raw), unc)
            for raw in row:
                chunk += raw
            CHUNK_ENTRY.pack_into(header, CHUNK_TABLE_OFF + i * CHUNK_ENTRY.size,
                                  ch.uncomp_off, ch.uncomp_size, pos, len(chunk))
            body += chunk
            pos += len(chunk)
        out = header + body
        pad_to = target_size if target_size is not None else len(out) + (-len(out) % FILE_ALIGN)
        out += b'\0' * (pad_to - len(out))
        if self._file and (any(out[a:b] != self._file[a:b] for a, b in ranges)
                           or mkx_hvs.file_hash(out) != mkx_hvs.file_hash(self._file)):
            raise ValueError('сохранённый пакет меняет байты, которые игра сверяет при запуске (mkx_hvs): '
                             'игра не запустится')
        with open(path, 'wb') as f:
            f.write(out)
