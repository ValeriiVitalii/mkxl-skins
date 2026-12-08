#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <lzo/lzo1x.h>

/* best != 0 selects LZO1X-999: much slower, but the output must fit the original file size. */
long lzo1x_comp(const uint8_t *src, size_t sl, uint8_t *dst, size_t dcap, int best) {
    static int inited = 0;
    if (!inited) {
        if (lzo_init() != LZO_E_OK) return -10;
        inited = 1;
    }
    void *wrk = malloc(best ? LZO1X_999_MEM_COMPRESS : LZO1X_1_MEM_COMPRESS);
    if (!wrk) return -12;
    lzo_uint out_len = dcap;
    int r = best ? lzo1x_999_compress(src, sl, dst, &out_len, wrk)
                 : lzo1x_1_compress(src, sl, dst, &out_len, wrk);
    free(wrk);
    return r == LZO_E_OK ? (long)out_len : -11;
}

/* LZO1X decoder with bounds checks; follows the instruction set of lzo1x_decompress_safe. */
long lzo1x_dec(const uint8_t *src, size_t sl, uint8_t *dst, size_t dl) {
    size_t ip = 0, op = 0, t, n, m, v, nxt;
    unsigned state = 0;
#define NEED_IP(x) if (ip + (x) > sl) return -1
#define NEED_OP(x) if (op + (x) > dl) return -2
#define EXTEND(var, base) do { \
        for (;;) { NEED_IP(1); if (src[ip]) break; var += 255; ip++; } \
        var += (base) + src[ip++]; } while (0)

    NEED_IP(1);
    if (src[ip] > 17) {
        t = src[ip++] - 17;
        NEED_IP(t); NEED_OP(t);
        memcpy(dst + op, src + ip, t); ip += t; op += t;
        state = t < 4 ? (unsigned)t : 4;
    }
    for (;;) {
        NEED_IP(1);
        t = src[ip++];
        if (t < 16) {
            if (state == 0) {
                if (t == 0) EXTEND(t, 15);
                t += 3;
                NEED_IP(t); NEED_OP(t);
                memcpy(dst + op, src + ip, t); ip += t; op += t;
                state = 4;
                continue;
            }
            NEED_IP(1);
            nxt = t & 3;
            if (state != 4) { m = 1 + (t >> 2) + ((size_t)src[ip++] << 2); n = 2; }
            else { m = 1 + 0x800 + (t >> 2) + ((size_t)src[ip++] << 2); n = 3; }
        } else if (t >= 64) {
            NEED_IP(1);
            nxt = t & 3;
            m = 1 + ((t >> 2) & 7) + ((size_t)src[ip++] << 3);
            n = (t >> 5) + 1;
        } else if (t >= 32) {
            n = (t & 31) + 2;
            if (n == 2) EXTEND(n, 31);
            NEED_IP(2);
            v = src[ip] | ((size_t)src[ip + 1] << 8); ip += 2;
            m = 1 + (v >> 2); nxt = v & 3;
        } else {
            size_t hi = (t & 8) << 11;
            n = (t & 7) + 2;
            if (n == 2) EXTEND(n, 7);
            NEED_IP(2);
            v = src[ip] | ((size_t)src[ip + 1] << 8); ip += 2;
            m = hi + (v >> 2); nxt = v & 3;
            if (m == 0) break;
            m += 0x4000;
        }
        if (m > op) return -3;
        NEED_OP(n);
        for (size_t k = 0; k < n; k++, op++) dst[op] = dst[op - m];
        state = (unsigned)nxt;
        if (nxt) {
            NEED_IP(nxt); NEED_OP(nxt);
            memcpy(dst + op, src + ip, nxt); ip += nxt; op += nxt;
        }
    }
    return (long)op;
}
