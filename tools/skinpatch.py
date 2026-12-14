"""Binary patch from an original game package to a skinned one; the in-game switcher (switcher/core) reads it.

Format, little-endian: header '<4sIQQ' (b'MKXP', version 1, source_size, result_size), then commands until END:
  0x01 COPY '<QI' src_offset, length   bytes from the original
  0x02 DATA '<I'  length, then bytes   new bytes
  0x03 ZERO '<I'  length               zero bytes
  0x04 POOL '<QI' pool_offset, length  bytes from the pool; only in version 2
  0x00 END
The result is written front to back and must come out exactly result_size long.

Package.save keeps the compressed payload of every untouched block and only moves it, so a patch that finds
original blocks by content carries just the recompressed ones: about 24 MB instead of the whole package.

A pool (Pool) holds recompressed blocks that many patches share: a kit (skin_kit.py) has a patch for every combination
of items and palettes, and the combinations differ in a few blocks each. A patch made with a pool is version 2 and is
applied with the same pool bytes.
"""
import hashlib
import struct

from mkx_package import BLOCK, CHUNK_COUNT_OFF, CHUNK_ENTRY, CHUNK_HDR, CHUNK_TABLE_OFF, PACKAGE_TAG

MAGIC = b'MKXP'
VERSION, POOL_VERSION = 1, 2
HEADER = struct.Struct('<4sIQQ')
COPY, DATA, ZERO, POOL, END = 1, 2, 3, 4, 0
COPY_ARGS = struct.Struct('<QI')
LEN_ARG = struct.Struct('<I')
GAP_PIECE = 4096


def package_blocks(data):
    """(offset, length) of every compressed block payload of a package, in file order."""
    if len(data) < CHUNK_TABLE_OFF:
        raise ValueError('not a game package')
    count = struct.unpack_from('<I', data, CHUNK_COUNT_OFF)[0]
    if count == 0 or CHUNK_TABLE_OFF + count * CHUNK_ENTRY.size > len(data):
        raise ValueError('not a game package')
    blocks = []
    for i in range(count):
        _, _, c_off, c_size = CHUNK_ENTRY.unpack_from(data, CHUNK_TABLE_OFF + i * CHUNK_ENTRY.size)
        if c_off + c_size > len(data) or c_size < CHUNK_HDR.size:
            raise ValueError(f'chunk {i} lies outside the file')
        tag, bs, _, us = CHUNK_HDR.unpack_from(data, c_off)
        if tag != PACKAGE_TAG or bs == 0:
            raise ValueError(f'bad chunk {i} at {c_off:#x}')
        n = (us + bs - 1) // bs
        pos = c_off + CHUNK_HDR.size + BLOCK.size * n
        for b in range(n):
            comp, _ = BLOCK.unpack_from(data, c_off + CHUNK_HDR.size + BLOCK.size * b)
            blocks.append((pos, comp))
            pos += comp
        if pos > c_off + c_size:
            raise ValueError(f'chunk {i} blocks overrun the chunk')
    return blocks


class Pool:
    def __init__(self):
        self.data = bytearray()
        self._index = {}

    def put(self, raw):
        """Offset of raw in data, added once however many patches need it."""
        key = hashlib.sha256(raw).digest()
        if key not in self._index:
            self._index[key] = len(self.data)
            self.data += raw
        return self._index[key]


class _Writer:
    def __init__(self):
        self.ops = []  # [kind, a, b]: COPY and POOL (offset, length), DATA (bytearray, None), ZERO (length, None)

    def copy(self, offset, length, kind=COPY):
        last = self.ops[-1] if self.ops else None
        if last and last[0] == kind and last[1] + last[2] == offset:
            last[2] += length
        else:
            self.ops.append([kind, offset, length])

    def data(self, raw):
        last = self.ops[-1] if self.ops else None
        if last and last[0] == DATA:
            last[1] += raw
        else:
            self.ops.append([DATA, bytearray(raw), None])

    def zero(self, length):
        last = self.ops[-1] if self.ops else None
        if last and last[0] == ZERO:
            last[1] += length
        else:
            self.ops.append([ZERO, length, None])

    def finish(self, source_size, result_size):
        version = POOL_VERSION if any(op[0] == POOL for op in self.ops) else VERSION
        out = bytearray(HEADER.pack(MAGIC, version, source_size, result_size))
        for kind, a, b in self.ops:
            if kind in (COPY, POOL):
                for start in range(0, b, 0xFFFFFFFF):
                    out += bytes([kind]) + COPY_ARGS.pack(a + start, min(b - start, 0xFFFFFFFF))
            elif kind == DATA:
                for start in range(0, len(a), 0xFFFFFFFF):
                    piece = a[start:start + 0xFFFFFFFF]
                    out += bytes([DATA]) + LEN_ARG.pack(len(piece)) + piece
            else:
                for start in range(0, a, 0xFFFFFFFF):
                    out += bytes([ZERO]) + LEN_ARG.pack(min(a - start, 0xFFFFFFFF))
        out += bytes([END])
        return bytes(out)


def _gap(w, source, result, start, end):
    # Headers, block tables and padding between blocks: mostly the same bytes in the same place, or zeros.
    for a in range(start, end, GAP_PIECE):
        b = min(a + GAP_PIECE, end)
        piece = result[a:b]
        if b <= len(source) and source[a:b] == piece:
            w.copy(a, b - a)
        elif piece.count(0) == len(piece):
            w.zero(b - a)
        else:
            w.data(piece)


def make_patch(source, result, pool=None):
    try:
        src_blocks, res_blocks = package_blocks(source), package_blocks(result)
    except ValueError:
        src_blocks, res_blocks = [], []
    index = {}
    for off, length in src_blocks:
        index.setdefault(hashlib.sha1(source[off:off + length]).digest(), (off, length))
    w = _Writer()
    pos = 0
    for off, length in res_blocks:
        _gap(w, source, result, pos, off)
        payload = result[off:off + length]
        hit = index.get(hashlib.sha1(payload).digest())
        if hit and hit[1] == length and source[hit[0]:hit[0] + length] == payload:
            w.copy(hit[0], length)
        elif pool is not None and length:
            w.copy(pool.put(payload), length, POOL)
        else:
            w.data(payload)
        pos = off + length
    _gap(w, source, result, pos, len(result))
    return w.finish(len(source), len(result))


def apply_patch(source, patch, pool=b''):
    if len(patch) < HEADER.size:
        raise ValueError('patch is truncated')
    magic, version, source_size, result_size = HEADER.unpack_from(patch, 0)
    if magic != MAGIC or version not in (VERSION, POOL_VERSION):
        raise ValueError('not a skin patch of a known version')
    if len(source) != source_size:
        raise ValueError(f'original is {len(source)} bytes, the patch expects {source_size}')
    out = bytearray()
    pos = HEADER.size
    while True:
        if pos >= len(patch):
            raise ValueError('patch is truncated')
        op = patch[pos]
        pos += 1
        if op == END:
            break
        if op == COPY or op == POOL and version == POOL_VERSION:
            if pos + COPY_ARGS.size > len(patch):
                raise ValueError('patch is truncated')
            offset, length = COPY_ARGS.unpack_from(patch, pos)
            pos += COPY_ARGS.size
            from_ = source if op == COPY else pool
            if offset + length > len(from_):
                raise ValueError('patch copies past the end of the ' + ('original' if op == COPY else 'pool'))
            piece = from_[offset:offset + length]
        elif op in (DATA, ZERO):
            if pos + LEN_ARG.size > len(patch):
                raise ValueError('patch is truncated')
            length = LEN_ARG.unpack_from(patch, pos)[0]
            pos += LEN_ARG.size
            if op == DATA:
                if pos + length > len(patch):
                    raise ValueError('patch is truncated')
                piece = patch[pos:pos + length]
                pos += length
            else:
                piece = bytes(length)
        else:
            raise ValueError(f'unknown patch command {op:#x}')
        if len(out) + len(piece) > result_size:
            raise ValueError('patch result is longer than declared')
        out += piece
    if pos != len(patch):
        raise ValueError('extra bytes after the end of the patch')
    if len(out) != result_size:
        raise ValueError(f'patch result is {len(out)} bytes, declared {result_size}')
    return bytes(out)
