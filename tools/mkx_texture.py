import struct
from dataclasses import dataclass

import etcpak
import texture2ddecoder
from PIL import Image

PF_BC7 = 22
# flags, element count, size on disk, unknown (always 0), absolute offset in the uncompressed stream
BULK = struct.Struct('<IIIIQ')
# Between the two empty bulk blocks and the mip count NRS stores 12 bytes, zero in every Tremor texture.
PRE_MIPS_PAD = 12
# Cooked textures with LODBias drop their top mips: the header stays, marked unused, with no data.
BULK_UNUSED = 0x20
NO_DATA = 0xFFFFFFFF


@dataclass
class Mip:
    width: int
    height: int
    offset: int
    size: int


@dataclass
class Texture:
    name: str
    width: int
    height: int
    format: int
    srgb: bool
    mips: list


def _read_props(pkg, pos):
    d, names = pkg.data, pkg.names
    props = {}
    while True:
        name = names[struct.unpack_from('<i', d, pos)[0]]
        pos += 8
        if name == 'None':
            return props, pos
        typ = names[struct.unpack_from('<i', d, pos)[0]]
        size = struct.unpack_from('<i', d, pos + 8)[0]
        pos += 16
        if typ == 'BoolProperty':
            props[name] = bool(struct.unpack_from('<I', d, pos)[0])
            pos += 4
        elif typ == 'StructProperty':
            pos += 8 + size
        else:
            props[name] = int.from_bytes(d[pos:pos + size], 'little')
            pos += size


def read_texture(pkg, name):
    exp = pkg.export(name)
    if exp.class_name != 'Texture2D':
        raise ValueError(f'{name} is {exp.class_name}, not Texture2D')
    props, pos = _read_props(pkg, exp.offset)
    for _ in range(2):
        pos += BULK.size + BULK.unpack_from(pkg.data, pos)[2]
    pos += PRE_MIPS_PAD
    count = struct.unpack_from('<I', pkg.data, pos)[0]
    pos += 4
    mips = []
    for _ in range(count):
        flags, _, size, _, offset = BULK.unpack_from(pkg.data, pos)
        if flags & BULK_UNUSED and size == NO_DATA:
            pos += BULK.size + 8
            continue
        if flags != 0 or offset != pos + BULK.size:
            raise ValueError(f'{name}: mip data is not stored inline (flags {flags:#x})')
        data_at = pos + BULK.size
        pos = data_at + size
        w, h = struct.unpack_from('<II', pkg.data, pos)
        pos += 8
        mips.append(Mip(w, h, data_at, size))
    if pos != exp.offset + exp.size:
        raise ValueError(f'{name}: {exp.offset + exp.size - pos} unparsed bytes after mips')
    return Texture(name, props['SizeX'], props['SizeY'], props['Format'], props.get('SRGB', False), mips)


def decode_bc7(data, width, height):
    bgra = texture2ddecoder.decode_bc7(bytes(data), width, height)
    return Image.frombytes('RGBA', (width, height), bgra, 'raw', 'BGRA')


def encode_bc7(img):
    img = img.convert('RGBA')
    return etcpak.compress_bc7(img.tobytes(), img.width, img.height, etcpak.BC7CompressBlockParams())


def decode_mip(pkg, mip):
    return decode_bc7(pkg.data[mip.offset:mip.offset + mip.size], mip.width, mip.height)


def replace_texture(pkg, name, img):
    tex = read_texture(pkg, name)
    if tex.format != PF_BC7:
        raise ValueError(f'{name}: format {tex.format} is not BC7')
    stored = (tex.mips[0].width, tex.mips[0].height)
    if img.size not in ((tex.width, tex.height), stored):
        raise ValueError(f'{name}: image is {img.size}, texture is {(tex.width, tex.height)} (stored {stored})')
    img = img.convert('RGBA')
    for mip in tex.mips:
        level = img if img.size == (mip.width, mip.height) else img.resize((mip.width, mip.height), Image.LANCZOS)
        data = encode_bc7(level)
        if len(data) != mip.size:
            raise ValueError(f'{name}: encoded mip {mip.width} is {len(data)} bytes, expected {mip.size}')
        pkg.data[mip.offset:mip.offset + mip.size] = data
