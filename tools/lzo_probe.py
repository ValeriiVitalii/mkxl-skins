import struct
import sys


def lzo1x_decompress(src, out_len):
    dst = bytearray()
    ip = 0
    state = 0

    def copy_match(m_pos, n):
        for _ in range(n):
            dst.append(dst[m_pos])
            m_pos += 1

    if src[ip] > 17:
        t = src[ip] - 17
        ip += 1
        dst += src[ip:ip + t]
        ip += t
        state = t if t < 4 else 4

    while True:
        t = src[ip]
        ip += 1
        if t < 16:
            if state == 0:
                if t == 0:
                    while src[ip] == 0:
                        t += 255
                        ip += 1
                    t += 15 + src[ip]
                    ip += 1
                t += 3
                dst += src[ip:ip + t]
                ip += t
                state = 4
                continue
            elif state != 4:
                nxt = t & 3
                m_pos = len(dst) - 1 - (t >> 2) - (src[ip] << 2)
                ip += 1
                copy_match(m_pos, 2)
            else:
                nxt = t & 3
                m_pos = len(dst) - (1 + 0x0800) - (t >> 2) - (src[ip] << 2)
                ip += 1
                copy_match(m_pos, 3)
        else:
            if t >= 64:
                nxt = t & 3
                m_pos = len(dst) - 1 - ((t >> 2) & 7) - (src[ip] << 3)
                ip += 1
                n = (t >> 5) - 1 + 2
            elif t >= 32:
                n = (t & 31) + 2
                if n == 2:
                    while src[ip] == 0:
                        n += 255
                        ip += 1
                    n += 31 + src[ip]
                    ip += 1
                v = src[ip] | (src[ip + 1] << 8)
                ip += 2
                m_pos = len(dst) - 1 - (v >> 2)
                nxt = v & 3
            else:
                m_pos = len(dst) - ((t & 8) << 11)
                n = (t & 7) + 2
                if n == 2:
                    while src[ip] == 0:
                        n += 255
                        ip += 1
                    n += 7 + src[ip]
                    ip += 1
                v = src[ip] | (src[ip + 1] << 8)
                ip += 2
                m_pos -= v >> 2
                nxt = v & 3
                if m_pos == len(dst):
                    break
                m_pos -= 0x4000
            copy_match(m_pos, n)
        state = nxt
        if nxt:
            dst += src[ip:ip + nxt]
            ip += nxt
    return bytes(dst)


def main():
    d = open(sys.argv[1], 'rb').read()
    o = int(sys.argv[2], 16)
    _, bs, cs, us = struct.unpack_from('<QQQQ', d, o)
    n = (us + bs - 1) // bs
    blocks = [struct.unpack_from('<QQ', d, o + 32 + 16 * i) for i in range(n)]
    p = o + 32 + 16 * n
    out = lzo1x_decompress(d[p:p + blocks[0][0]], blocks[0][1])
    print('block0 out', hex(len(out)), 'expected', hex(blocks[0][1]))
    print(out[:200])


if __name__ == "__main__":
    main()
