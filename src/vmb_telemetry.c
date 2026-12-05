/* Opt-in aggregated ZGEMM shape telemetry: one row per distinct
   (m, n, k, trans, leading dimensions, beta class, outcome). Operand values and
   addresses are never recorded. */
#include "vmb.h"
#include "vmb_internal.h"

#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

#define SLOTS 4096  /* power of two; shapes beyond this are only counted */

struct entry {
    struct vmb_shape shape;
    int status, used;
    uint64_t count;
    double total, min, max;
};

static struct entry table[SLOTS];
static uint64_t dropped;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static int same(const struct vmb_shape *x, const struct vmb_shape *y)
{
    return x->m == y->m && x->n == y->n && x->k == y->k && x->lda == y->lda &&
           x->ldb == y->ldb && x->ldc == y->ldc && x->ta == y->ta && x->tb == y->tb &&
           x->beta_class == y->beta_class;
}

static uint32_t hash(const struct vmb_shape *s, int status)
{
    const int fields[] = {s->m, s->n, s->k, s->lda, s->ldb, s->ldc, s->ta, s->tb,
                          s->beta_class, status};
    uint32_t h = 2166136261u;  /* FNV-1a */
    for (size_t i = 0; i < sizeof fields / sizeof fields[0]; i++) {
        h ^= (uint32_t)fields[i];
        h *= 16777619u;
    }
    return h;
}

void vmb_telemetry_record(const struct vmb_shape *shape, int status, double seconds)
{
    pthread_mutex_lock(&lock);
    uint32_t h = hash(shape, status);
    for (uint32_t probe = 0; probe < SLOTS; probe++) {
        struct entry *e = &table[(h + probe) & (SLOTS - 1)];
        if (!e->used) {
            *e = (struct entry){.shape = *shape, .status = status, .used = 1,
                                .count = 1, .total = seconds, .min = seconds, .max = seconds};
            goto out;
        }
        if (e->status == status && same(&e->shape, shape)) {
            e->count++;
            e->total += seconds;
            if (seconds < e->min)
                e->min = seconds;
            if (seconds > e->max)
                e->max = seconds;
            goto out;
        }
    }
    dropped++;
out:
    pthread_mutex_unlock(&lock);
}

void vmb_telemetry_write(const char *path)
{
    FILE *out = fopen(path, "w");
    if (!out) {
        fprintf(stderr, "vmb: cannot write telemetry to %s\n", path);
        return;
    }
    vmb_telemetry_write_stream(out);
    fclose(out);
}

uint64_t vmb_telemetry_write_stream(FILE *out)
{
    static const char *const beta_names[3] = {"zero", "one", "other"};
    pthread_mutex_lock(&lock);
    fprintf(out, "# vmb shape telemetry v1; times are seconds per zgemm_ call (host entry "
                 "to return); dropped_shapes=%llu\n", (unsigned long long)dropped);
    fprintf(out, "m\tn\tk\ttransa\ttransb\tlda\tldb\tldc\tbeta\tstatus\tcount\t"
                 "total_s\tmin_s\tmax_s\n");
    for (int i = 0; i < SLOTS; i++) {
        const struct entry *e = &table[i];
        if (!e->used)
            continue;
        fprintf(out, "%d\t%d\t%d\t%c\t%c\t%d\t%d\t%d\t%s\t%d\t%llu\t%.9f\t%.9f\t%.9f\n",
                e->shape.m, e->shape.n, e->shape.k, e->shape.ta, e->shape.tb, e->shape.lda,
                e->shape.ldb, e->shape.ldc, beta_names[e->shape.beta_class], e->status,
                (unsigned long long)e->count, e->total, e->min, e->max);
    }
    uint64_t n_dropped = dropped;
    pthread_mutex_unlock(&lock);
    return n_dropped;
}

/* Async-signal-safe helpers for the crash record (#41). */
void vmb_sbuf_char(struct vmb_sbuf *b, char c)
{
    if (b->len < b->cap)
        b->p[b->len++] = c;
    else
        b->overflow = 1;
}

void vmb_sbuf_str(struct vmb_sbuf *b, const char *s)
{
    while (s && *s)
        vmb_sbuf_char(b, *s++);
}

void vmb_sbuf_u64(struct vmb_sbuf *b, uint64_t v)
{
    char digits[24];
    int n = 0;
    do {
        digits[n++] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    while (n)
        vmb_sbuf_char(b, digits[--n]);
}

void vmb_sbuf_i64(struct vmb_sbuf *b, int64_t v)
{
    if (v < 0) {
        vmb_sbuf_char(b, '-');
        vmb_sbuf_u64(b, (uint64_t)0 - (uint64_t)v);
    } else {
        vmb_sbuf_u64(b, (uint64_t)v);
    }
}

void vmb_sbuf_hex(struct vmb_sbuf *b, uint64_t v)
{
    static const char hex[] = "0123456789abcdef";
    char digits[16];
    int n = 0;
    do {
        digits[n++] = hex[v & 15];
        v >>= 4;
    } while (v);
    vmb_sbuf_str(b, "0x");
    while (n)
        vmb_sbuf_char(b, digits[--n]);
}

void vmb_sbuf_seconds(struct vmb_sbuf *b, double s)
{
    if (!(s >= 0.0 && s < 1e10)) {
        vmb_sbuf_str(b, "nan");
        return;
    }
    uint64_t ns = (uint64_t)(s * 1e9 + 0.5);
    vmb_sbuf_u64(b, ns / 1000000000u);
    vmb_sbuf_char(b, '.');
    uint64_t frac = ns % 1000000000u;
    for (uint64_t scale = 100000000u; scale; scale /= 10)
        vmb_sbuf_char(b, (char)('0' + frac / scale % 10));
}

int vmb_write_all(int fd, const char *p, size_t n)
{
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0 && errno == EINTR)
            continue;
        if (w <= 0)
            return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

long vmb_telemetry_write_fd(int fd)
{
    static const char *const beta_names[3] = {"zero", "one", "other"};
    char line[320];
    struct vmb_sbuf b = {line, 0, sizeof line, 0};
    vmb_sbuf_str(&b, "# vmb shape telemetry v1, crash record (#41): read without the lock, so a row "
                     "being updated may be torn; times are seconds per zgemm_ call; dropped_shapes=");
    vmb_sbuf_u64(&b, dropped);
    vmb_sbuf_str(&b, "\nm\tn\tk\ttransa\ttransb\tlda\tldb\tldc\tbeta\tstatus\tcount\t"
                     "total_s\tmin_s\tmax_s\n");
    if (vmb_write_all(fd, line, b.len) != 0)
        return -1;
    long rows = 0;
    for (int i = 0; i < SLOTS; i++) {
        const struct entry *e = &table[i];
        if (!e->used)
            continue;
        b.len = 0;
        const int ints[] = {e->shape.m, e->shape.n, e->shape.k};
        for (int j = 0; j < 3; j++) {
            vmb_sbuf_i64(&b, ints[j]);
            vmb_sbuf_char(&b, '\t');
        }
        vmb_sbuf_char(&b, e->shape.ta);
        vmb_sbuf_char(&b, '\t');
        vmb_sbuf_char(&b, e->shape.tb);
        vmb_sbuf_char(&b, '\t');
        const int lds[] = {e->shape.lda, e->shape.ldb, e->shape.ldc};
        for (int j = 0; j < 3; j++) {
            vmb_sbuf_i64(&b, lds[j]);
            vmb_sbuf_char(&b, '\t');
        }
        int bc = e->shape.beta_class;
        vmb_sbuf_str(&b, bc >= 0 && bc < 3 ? beta_names[bc] : "other");
        vmb_sbuf_char(&b, '\t');
        vmb_sbuf_i64(&b, e->status);
        vmb_sbuf_char(&b, '\t');
        vmb_sbuf_u64(&b, e->count);
        vmb_sbuf_char(&b, '\t');
        vmb_sbuf_seconds(&b, e->total);
        vmb_sbuf_char(&b, '\t');
        vmb_sbuf_seconds(&b, e->min);
        vmb_sbuf_char(&b, '\t');
        vmb_sbuf_seconds(&b, e->max);
        vmb_sbuf_char(&b, '\n');
        if (vmb_write_all(fd, line, b.len) != 0)
            return -1;
        rows++;
    }
    return rows;
}
