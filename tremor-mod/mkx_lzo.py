import ctypes
import os
import subprocess

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, 'lzo1x.c')
_LIB = os.path.join(_HERE, 'liblzo1x.dylib')
_BREW = '/opt/homebrew'


def _load():
    if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
        subprocess.run(['cc', '-O2', '-shared', '-fPIC', f'-I{_BREW}/include', f'-L{_BREW}/lib',
                        '-llzo2', '-o', _LIB, _SRC], check=True)
    lib = ctypes.CDLL(_LIB)
    for fn in (lib.lzo1x_dec, lib.lzo1x_comp):
        fn.restype = ctypes.c_long
    lib.lzo1x_dec.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.lzo1x_comp.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return lib


_lib = _load()


def decompress(src: bytes, out_len: int) -> bytes:
    buf = ctypes.create_string_buffer(out_len)
    n = _lib.lzo1x_dec(src, len(src), buf, out_len)
    if n < 0:
        raise ValueError(f'LZO stream is corrupt (code {n})')
    if n != out_len:
        raise ValueError(f'LZO produced {n} bytes, expected {out_len}')
    return buf.raw


def compress(data: bytes, best: bool = True) -> bytes:
    cap = len(data) + len(data) // 16 + 64 + 3
    buf = ctypes.create_string_buffer(cap)
    n = _lib.lzo1x_comp(data, len(data), buf, cap, 1 if best else 0)
    if n < 0:
        raise RuntimeError(f'LZO compression failed (code {n})')
    return buf.raw[:n]
