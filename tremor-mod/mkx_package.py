import struct
from dataclasses import dataclass, field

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


class Package:
    def __init__(self):
        self.header = b''
        self.chunks = []
        self.data = bytearray()
        self._orig = b''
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

    def export(self, name):
        found = [e for e in self.exports if e.name == name]
        if len(found) != 1:
            raise KeyError(f'{name}: found {len(found)} exports')
        return found[0]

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
        """Write the package; with target_size the file is padded to exactly that many bytes.

        The game compares every file's size with its table of contents (X64TOC.txt) and refuses
        to start on a mismatch, so edited packages must keep the original size. It also hashes
        windows of the first megabytes of the file (mkx_hvs), which must stay as they were.
        """
        view_len = self.chunks[0].uncomp_off
        if self.data[:view_len] != self._orig[:view_len]:
            raise ValueError('editing the package summary is not supported')
        payloads = []
        untouched = []
        for ci, ch in enumerate(self.chunks):
            row, off = [], ch.uncomp_off
            for bi, ((_, unc), raw) in enumerate(zip(ch.blocks, ch.payloads)):
                cur = self.data[off:off + unc]
                if cur != self._orig[off:off + unc]:
                    raw = mkx_lzo.compress(bytes(cur))
                else:
                    untouched.append((ci, bi, off, unc))
                row.append(raw)
                off += unc
            payloads.append(row)

        def total():
            return len(self.header) + sum(
                CHUNK_HDR.size + BLOCK.size * len(row) + sum(map(len, row)) for row in payloads)

        if target_size is not None:
            # Edited texture data rarely compresses as well as the original; LZO1X-999 on
            # untouched blocks wins back the difference without changing their content.
            # From the end: the start-up hash check (mkx_hvs) reads the first megabytes of the file.
            for ci, bi, off, unc in reversed(untouched):
                if total() <= target_size:
                    break
                better = mkx_lzo.compress(bytes(self.data[off:off + unc]))
                if len(better) < len(payloads[ci][bi]):
                    payloads[ci][bi] = better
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
        with open(path, 'wb') as f:
            f.write(out)
