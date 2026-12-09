"""Сколько места можно освободить в пакете, не меняя размер файла: пересжатие LZO1X-999 и обнуление куска данных."""
import os, struct, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'tools'))
import mkx_lzo
from mkx_package import Package, CHUNK_HDR, BLOCK, EXPORT_OFFSET_OFF, EXPORT_COUNT_OFF, NAME_OFFSET_OFF, IMPORT_OFFSET_OFF
path = sys.argv[1]
p = Package.load(path)
fsize = os.path.getsize(path)
d = p.data
print('file', fsize, 'header on disk', len(p.header), 'uncompressed', len(d), 'chunks', len(p.chunks), 'blocks', sum(len(c.blocks) for c in p.chunks))
print('first chunk starts at uncompressed', p.chunks[0].uncomp_off, '| name table at', struct.unpack_from('<Q', d, NAME_OFFSET_OFF)[0], '| import table at', struct.unpack_from('<Q', d, IMPORT_OFFSET_OFF)[0],
      '| export table at', struct.unpack_from('<Q', d, EXPORT_OFFSET_OFF)[0], 'count', struct.unpack_from('<I', d, EXPORT_COUNT_OFF)[0])
last = p.chunks[-1]
print('last chunk: uncomp_off', last.uncomp_off, 'size', last.uncomp_size, 'block size', last.block_size, 'ends at', last.uncomp_off + last.uncomp_size)
print('chunk uncompressed sizes:', sorted(set(c.uncomp_size for c in p.chunks))[:5], '...', max(c.uncomp_size for c in p.chunks))
used = len(p.header) + sum(CHUNK_HDR.size + BLOCK.size * len(c.blocks) + sum(map(len, c.payloads)) for c in p.chunks)
print('bytes used', used, 'padding at end', fsize - used)
gain = 0
for c in p.chunks:
    off = c.uncomp_off
    for (comp, unc), raw in zip(c.blocks, c.payloads):
        better = mkx_lzo.compress(bytes(d[off:off + unc]))
        gain += max(0, len(raw) - len(better))
        off += unc
print('gain from LZO1X-999 recompression of every block', gain)
if len(sys.argv) > 2:
    e = [x for x in p.exports if x.name == sys.argv[2] and x.class_name == 'SkeletalMesh'][0]
    zs = 0
    for c in p.chunks:
        off = c.uncomp_off
        for (comp, unc), raw in zip(c.blocks, c.payloads):
            lo, hi = max(off, e.offset), min(off + unc, e.offset + e.size)
            if lo < hi:
                buf = bytearray(d[off:off + unc]); buf[lo - off:hi - off] = bytes(hi - lo)
                zs += len(raw) - len(mkx_lzo.compress(bytes(buf)))
            off += unc
    print(f'zeroing the old slot of {sys.argv[2]} ({e.size} bytes) frees', zs, 'compressed bytes; the mesh itself compresses to', len(mkx_lzo.compress(bytes(d[e.offset:e.offset + e.size]))))
