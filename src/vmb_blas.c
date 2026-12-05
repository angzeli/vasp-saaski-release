/* DGEMV and DGEMM interposers: v0.5 telemetry, the v0.8 routes and the v0.8d tiny path.
 *
 * Each call is forwarded, unchanged, to the OpenBLAS image or to Accelerate:
 * VMB_DBLAS_LIBRARY selects the library, and with Accelerate the v0.8 DGEMV stride
 * route and DGEMM library choice refine it (see dblas_init). The exception is the
 * opt-in tiny-DGEMV path (v0.8d, VMB_DGEMV_TINY, off by default, below): it gathers
 * a small strided call into contiguous vectors for Accelerate, or computes a small
 * call in its own NEON kernel. With profiling active (vmb_profile_level) the layer
 * aggregates calls and time per (shape, return address). At level REUSE it
 * also checks, per DGEMV call site, whether consecutive calls use the same
 * matrix contents and whether one call's output feeds the next call's input.
 * Matrix contents are hashed in memory only; no value, hash or address is
 * written, only offsets inside the calling image and run statistics. */
#define _DARWIN_C_SOURCE
#include "vmb.h"
#include "vmb_internal.h"

#include <arm_neon.h>
#include <dlfcn.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*dgemv_fn)(const char *, const int *, const int *, const double *,
                         const double *, const int *, const double *, const int *,
                         const double *, double *, const int *, size_t);
typedef void (*dgemm_fn)(const char *, const char *, const int *, const int *, const int *,
                         const double *, const double *, const int *, const double *,
                         const int *, const double *, double *, const int *, size_t, size_t);

void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, const double *x, const int *incx,
            const double *beta, double *y, const int *incy, size_t len_trans);
void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda, const double *b,
            const int *ldb, const double *beta, double *c, const int *ldc, size_t len_transa,
            size_t len_transb);

static dgemv_fn cpu_dgemv;      /* the declared library's DGEMV (Accelerate or OpenBLAS) */
static dgemv_fn unit_dgemv;     /* stride route: OpenBLAS's, for unit-stride calls */
static dgemm_fn cpu_dgemm;
static char blas_library[1024];
static pthread_once_t resolve_once = PTHREAD_ONCE_INIT;

/* DGEMV and DGEMM (only these two) forwarded to Accelerate instead of OpenBLAS
   (v0.5; the default since v0.6), selected by VMB_DBLAS_LIBRARY=openblas|accelerate
   or, for runners that strip VMB_* settings, the build default
   DBLAS_ACCELERATE_DEFAULT. Results are Accelerate's own, so they may differ from
   OpenBLAS in the last bits. */
#ifndef VMB_DBLAS_ACCELERATE_DEFAULT
#define VMB_DBLAS_ACCELERATE_DEFAULT 1
#endif
#define CONFIG_ERROR 78
#define ACCELERATE "/System/Library/Frameworks/Accelerate.framework/Accelerate"
static int use_accelerate;

/* With Accelerate selected (v0.8, #39), two refinements, as build defaults (runners
   strip VMB_* settings) and settings:
   - DGEMV route, VMB_DGEMV_ROUTE=stride+small|stride|all, build default
     DGEMV_ROUTE_DEFAULT (2 = stride+small, 1 = stride, 0 = all):
     - "stride": a DGEMV with incx or incy other than 1 goes to Accelerate, a
       unit-stride one to OpenBLAS. In the v0.8 replay with 8 processes, OpenBLAS was
       10-14x slower than Accelerate on strided DGEMV (the HSE06 augmentation shapes,
       incx = incy = 2), while on large unit-stride DGEMV (the projectors of large
       cells) Accelerate's per-call times spread across processes and the slowest
       rank set the pace (docs/RESULTS-v0.8.md).
     - "stride+small": as "stride", but a unit-stride DGEMV whose matrix (m x n
       doubles) is at most DGEMV_SMALL_BYTES (VMB_DGEMV_SMALL_BYTES, default 1 MiB)
       also goes to Accelerate. Small projector tables stay in cache, where
       Accelerate's DGEMV won in VASP (12-atom TiO2 PBE: "stride" was 3.3-4.1% slower
       than all-Accelerate). The boundary is this host's; #38 calibrates it per machine.
     - "all" sends every DGEMV to Accelerate, as v0.5-v0.7.
   - DGEMM library, VMB_DGEMM_LIBRARY=accelerate|openblas, build default
     DGEMM_ACCELERATE_DEFAULT (1).
   Both are inactive with VMB_DBLAS_LIBRARY=openblas. */
#ifndef VMB_DGEMV_ROUTE_DEFAULT
#define VMB_DGEMV_ROUTE_DEFAULT 2
#endif
#ifndef VMB_DGEMV_SMALL_BYTES
#define VMB_DGEMV_SMALL_BYTES 1048576
#endif
#ifndef VMB_DGEMM_ACCELERATE_DEFAULT
#define VMB_DGEMM_ACCELERATE_DEFAULT 1
#endif
static int dgemv_stride, dgemv_small, dgemm_accelerate;
static size_t small_bytes;  /* "stride+small": unit-stride matrices up to this size to Accelerate */
/* With the stride route on, where strided calls go: Accelerate (the built-in rule) or,
   from a routing table (#38), OpenBLAS. */
static int dgemv_strided_accelerate = 1;
/* stride route: [0] unit stride to OpenBLAS, [1] strided, [2] unit stride, small, to Accelerate */
static uint64_t dgemv_calls[3];

/* Tiny DGEMV fast path (v0.8d, #48), with Accelerate selected: VMB_DGEMV_TINY=
   off|destride|kernel-strided|kernel, build default DGEMV_TINY_DEFAULT (0-3). HSE06's
   exchange augmentation calls DGEMV hundreds of millions of times per rank on 324 x 9
   and 324 x 25 matrices, with incx = incy = 2 in vasp_std and 1 in vasp_gam. In the
   v0.8a replay with 8 processes, Accelerate's strided path took about three times as
   long as its unit-stride path on the non-transposed calls. The path serves a call
   that would go to Accelerate when the matrix has at most TINY_ELEMENTS doubles, trans
   is N or T, both increments are 1 or 2, and alpha is not zero:
   - "destride": a strided call is gathered into contiguous vectors, run through
     Accelerate's unit-stride DGEMV, and scattered back. Unit-stride calls are as before.
   - "kernel-strided": a strided call runs in the NEON kernel below.
   - "kernel": strided and unit-stride calls run in the kernel.
   The kernel sums in its own order, so results may differ from Accelerate's in the
   last bits. Only the elements DGEMV may write are written. */
#ifndef VMB_DGEMV_TINY_DEFAULT
#define VMB_DGEMV_TINY_DEFAULT 0
#endif
#define TINY_ELEMENTS 16384  /* m x n at most 128 KiB; no vector is longer than this */
enum { TINY_OFF, TINY_DESTRIDE, TINY_KERNEL_STRIDED, TINY_KERNEL };
static const char *const tiny_names[] = {"off", "destride", "kernel-strided", "kernel"};
static int dgemv_tiny;
static uint64_t dgemv_tiny_calls;

static int setting(const char *name, const char *a, const char *b, int dflt)
{
    const char *v = getenv(name);
    if (!v)
        return dflt;
    if (strcmp(v, a) == 0 || strcmp(v, b) == 0)
        return strcmp(v, a) == 0;
    fprintf(stderr, "vmb: %s must be %s or %s\n", name, a, b);
    exit(CONFIG_ERROR);
}

__attribute__((constructor)) static void dblas_init(void)
{
    /* A routing table (#38) replaces the build defaults below; a VMB_* setting still wins
       for its own routine. */
    const struct vmb_routing *routing = vmb_routing();
    use_accelerate = setting("VMB_DBLAS_LIBRARY", "accelerate", "openblas",
                             VMB_DBLAS_ACCELERATE_DEFAULT);
    if (routing->loaded && getenv("VMB_DBLAS_LIBRARY"))
        vmb_routing_overridden("dblas");
    else if (routing->loaded)
        use_accelerate = 1;  /* the table routes each class; OpenBLAS stays reachable */
    const char *route = getenv("VMB_DGEMV_ROUTE");
    int r = VMB_DGEMV_ROUTE_DEFAULT;
    if (route) {
        if (strcmp(route, "all") == 0)
            r = 0;
        else if (strcmp(route, "stride") == 0)
            r = 1;
        else if (strcmp(route, "stride+small") == 0)
            r = 2;
        else {
            fprintf(stderr, "vmb: VMB_DGEMV_ROUTE must be stride+small, stride or all\n");
            exit(CONFIG_ERROR);
        }
    }
    dgemv_stride = use_accelerate && r >= 1;
    dgemv_small = use_accelerate && r == 2;
    small_bytes = VMB_DGEMV_SMALL_BYTES;
    const char *sb = getenv("VMB_DGEMV_SMALL_BYTES");
    if (sb) {
        char *end;
        unsigned long long v = strtoull(sb, &end, 10);
        if (!*sb || *end) {
            fprintf(stderr, "vmb: VMB_DGEMV_SMALL_BYTES must be a byte count\n");
            exit(CONFIG_ERROR);
        }
        small_bytes = (size_t)v;
    }
    if (routing->loaded && use_accelerate && (route || sb)) {
        vmb_routing_overridden("dgemv");
    } else if (routing->loaded && use_accelerate) {
        if (routing->dgemv_strided_accelerate && routing->dgemv_unit_max_bytes == SIZE_MAX) {
            dgemv_stride = dgemv_small = 0;  /* every DGEMV to Accelerate: "all" */
        } else {
            dgemv_stride = 1;
            dgemv_strided_accelerate = routing->dgemv_strided_accelerate;
            dgemv_small = routing->dgemv_unit_max_bytes > 0;
            small_bytes = routing->dgemv_unit_max_bytes;
        }
    }
    dgemm_accelerate = use_accelerate && setting("VMB_DGEMM_LIBRARY", "accelerate", "openblas",
                                                 VMB_DGEMM_ACCELERATE_DEFAULT);
    if (routing->loaded && use_accelerate && getenv("VMB_DGEMM_LIBRARY"))
        vmb_routing_overridden("dgemm");
    else if (routing->loaded && use_accelerate)
        dgemm_accelerate = routing->dgemm_accelerate;
    const char *tiny = getenv("VMB_DGEMV_TINY");
    int mode = VMB_DGEMV_TINY_DEFAULT;
    if (tiny) {
        for (mode = 0; mode < 4 && strcmp(tiny, tiny_names[mode]) != 0; mode++)
            ;
        if (mode == 4) {
            fprintf(stderr, "vmb: VMB_DGEMV_TINY must be off, destride, kernel-strided or kernel\n");
            exit(CONFIG_ERROR);
        }
    }
    dgemv_tiny = use_accelerate ? mode : TINY_OFF;
}

static void resolve(void)
{
    /* Accelerate's BLAS image is libBLAS.dylib inside vecLib; Metal normally has
       it loaded already, otherwise it is loaded here, local to this lookup. */
    const char *image = use_accelerate ? "libBLAS" : "libopenblas";
    if (use_accelerate && !dlopen(ACCELERATE, RTLD_NOW | RTLD_LOCAL)) {
        fprintf(stderr, "vmb: cannot load Accelerate for VMB_DBLAS_LIBRARY=accelerate\n");
        abort();
    }
    cpu_dgemv = (dgemv_fn)vmb_find_symbol(image, "dgemv_", (const void *)dgemv_, blas_library,
                                          sizeof blas_library);
    cpu_dgemm = (dgemm_fn)vmb_find_symbol(use_accelerate && !dgemm_accelerate ? "libopenblas" : image,
                                          "dgemm_", (const void *)dgemm_, NULL, 0);
    if (dgemv_stride)
        unit_dgemv = (dgemv_fn)vmb_find_symbol("libopenblas", "dgemv_", (const void *)dgemv_,
                                               NULL, 0);
    if (!cpu_dgemv || !cpu_dgemm || (dgemv_stride && !unit_dgemv)) {
        fprintf(stderr, "vmb: %s dgemv_/dgemm_ not found among loaded images; "
                        "link libvmb.a ahead of -lopenblas\n", image);
        abort();
    }
}

void vmb_dblas_write_json(FILE *out)
{
    const char *lib = strrchr(blas_library, '/');
    fprintf(out, "{\"library\": \"%s\", \"image\": ", use_accelerate ? "accelerate" : "openblas");
    vmb_json_string(out, blas_library[0] ? (lib ? lib + 1 : blas_library) : NULL);
    fprintf(out, "}");
}

/* The v0.8 DGEMV/DGEMM route declaration (#39): where DGEMV and DGEMM go when
   Accelerate is selected ("off" with OpenBLAS), and the stride route's call counts. */
void vmb_dblas_route_write_json(FILE *out)
{
    /* "small" and "openblas" (#38): the stride route with strided calls on OpenBLAS, and
       small unit-stride ones on Accelerate or none. */
    fprintf(out, "{\"dgemv\": \"%s\", \"dgemm\": \"%s\", \"small_bytes\": %llu, "
                 "\"dgemv_strided_calls\": %llu, \"dgemv_unit_small_calls\": %llu, "
                 "\"dgemv_unit_stride_calls\": %llu, \"tiny\": \"%s\", \"tiny_elements\": %d, "
                 "\"dgemv_tiny_calls\": %llu}",
            !use_accelerate ? "off"
            : !dgemv_stride ? "all"
            : !dgemv_strided_accelerate ? (dgemv_small ? "small" : "openblas")
            : dgemv_small ? "stride+small" : "stride",
            !use_accelerate ? "off" : dgemm_accelerate ? "accelerate" : "openblas",
            (unsigned long long)(dgemv_small ? small_bytes : 0),
            (unsigned long long)dgemv_calls[1], (unsigned long long)dgemv_calls[2],
            (unsigned long long)dgemv_calls[0], tiny_names[dgemv_tiny],
            dgemv_tiny ? TINY_ELEMENTS : 0, (unsigned long long)dgemv_tiny_calls);
}

/* ---- tiny DGEMV fast path (v0.8d) ----------------------------------------- */

static __thread double tiny_buf[2][TINY_ELEMENTS];

#define TINY_BLOCK 9  /* columns per pass: VASP's 9 in one pass, its 25 in three */

/* t[0..m) += A[:, 0..nc) xs[0..nc), nc <= TINY_BLOCK a constant at each call. The rows
   are independent, so the multiply-adds of a row need not wait for each other. */
static inline __attribute__((always_inline)) void tiny_axpys(const double *restrict a, size_t lda,
                                                             const double *xs, int m, int nc,
                                                             double *restrict t)
{
    float64x2_t xv[TINY_BLOCK];
    for (int c = 0; c < nc; c++)
        xv[c] = vdupq_n_f64(xs[c]);
    int i = 0;
    for (; i + 4 <= m; i += 4) {
        float64x2_t t0 = vld1q_f64(t + i), t1 = vld1q_f64(t + i + 2);
        for (int c = 0; c < nc; c++) {
            t0 = vfmaq_f64(t0, vld1q_f64(a + c * lda + i), xv[c]);
            t1 = vfmaq_f64(t1, vld1q_f64(a + c * lda + i + 2), xv[c]);
        }
        vst1q_f64(t + i, t0);
        vst1q_f64(t + i + 2, t1);
    }
    for (; i < m; i++) {
        double v = t[i];
        for (int c = 0; c < nc; c++)
            v += a[c * lda + i] * xs[c];
        t[i] = v;
    }
}

/* d[c] = A[:, c] . x for c < nc, nc <= TINY_BLOCK a constant at each call: two
   accumulators per column, so up to eighteen independent chains. A pass takes about as
   long for one column as for nine, which is why columns are split evenly below. */
static inline __attribute__((always_inline)) void tiny_dots(const double *restrict a, size_t lda,
                                                            const double *x, int m, int nc,
                                                            double *restrict d)
{
    float64x2_t acc0[TINY_BLOCK], acc1[TINY_BLOCK];
    for (int c = 0; c < nc; c++)
        acc0[c] = acc1[c] = vdupq_n_f64(0.0);
    int i = 0;
    for (; i + 4 <= m; i += 4) {
        const float64x2_t x0 = vld1q_f64(x + i), x1 = vld1q_f64(x + i + 2);
        for (int c = 0; c < nc; c++) {
            acc0[c] = vfmaq_f64(acc0[c], vld1q_f64(a + c * lda + i), x0);
            acc1[c] = vfmaq_f64(acc1[c], vld1q_f64(a + c * lda + i + 2), x1);
        }
    }
    for (int c = 0; c < nc; c++) {
        double v = vaddvq_f64(vaddq_f64(acc0[c], acc1[c]));
        for (int k = i; k < m; k++)
            v += a[c * lda + k] * x[k];
        d[c] = v;
    }
}

/* The two loops above with nc a literal, so each block size gets its own unrolled code. */
static void tiny_block(int transposed, const double *a, size_t lda, const double *x, int m, int nc,
                       double *out)
{
#define TINY_CASE(k) \
    case k: \
        if (transposed) \
            tiny_dots(a, lda, x, m, k, out); \
        else \
            tiny_axpys(a, lda, x, m, k, out); \
        break;
    switch (nc) {
        TINY_CASE(1) TINY_CASE(2) TINY_CASE(3) TINY_CASE(4) TINY_CASE(5)
        TINY_CASE(6) TINY_CASE(7) TINY_CASE(8) TINY_CASE(9)
    }
#undef TINY_CASE
}

/* y[k * inc] = beta * y[k * inc] + alpha * v[k]; y is not read when beta is zero. */
static inline void tiny_update(double *y, int inc, int len, double alpha, double beta, const double *v)
{
    if (beta == 0.0)
        for (int k = 0; k < len; k++)
            y[(size_t)k * inc] = alpha * v[k];
    else if (beta == 1.0)
        for (int k = 0; k < len; k++)
            y[(size_t)k * inc] += alpha * v[k];
    else
        for (int k = 0; k < len; k++)
            y[(size_t)k * inc] = beta * y[(size_t)k * inc] + alpha * v[k];
}

/* The NEON kernel: y = alpha op(A) x + beta y for a small matrix, increments 1 or 2. */
static void tiny_kernel(int transposed, int m, int n, double alpha, const double *a, size_t lda,
                        const double *x, int incx, double beta, double *y, int incy)
{
    double *v = tiny_buf[0], *w = tiny_buf[1];
    const int lenx = transposed ? m : n;
    const double *xs = x;
    if (incx != 1) {  /* a contiguous copy of x */
        for (int k = 0; k < lenx; k++)
            w[k] = x[(size_t)k * incx];
        xs = w;
    }
    if (!transposed)  /* v = A x accumulates over the passes */
        memset(v, 0, (size_t)m * sizeof(double));
    /* The fewest passes of at most TINY_BLOCK columns, of nearly equal width. */
    const int passes = (n + TINY_BLOCK - 1) / TINY_BLOCK;
    for (int j = 0, left = passes; left > 0; left--) {
        const int nc = (n - j + left - 1) / left;
        if (transposed)  /* v[j..j+nc) = A[:, j..j+nc)' x */
            tiny_block(1, a + j * lda, lda, xs, m, nc, v + j);
        else
            tiny_block(0, a + j * lda, lda, xs + j, m, nc, v);
        j += nc;
    }
    tiny_update(y, incy, transposed ? n : m, alpha, beta, v);
}

/* 1 when the fast path served the call (which pick_dgemv has already sent to Accelerate). */
static inline int tiny_dgemv(const char *trans, const int *mp, const int *np, const double *alpha,
                             const double *a, const int *ldap, const double *x, const int *incxp,
                             const double *beta, double *y, const int *incyp)
{
    const int m = *mp, n = *np, incx = *incxp, incy = *incyp;
    const char t = (char)(*trans & ~0x20);  /* upper case */
    if (m < 1 || n < 1 || (size_t)m * (size_t)n > TINY_ELEMENTS || *ldap < m ||
        (incx != 1 && incx != 2) || (incy != 1 && incy != 2) || (t != 'N' && t != 'T') ||
        *alpha == 0.0)
        return 0;
    const int strided = incx != 1 || incy != 1;
    if (!strided && dgemv_tiny != TINY_KERNEL)
        return 0;
    dgemv_tiny_calls++;
    if (dgemv_tiny != TINY_DESTRIDE) {
        tiny_kernel(t == 'T', m, n, *alpha, a, (size_t)*ldap, x, incx, *beta, y, incy);
        return 1;
    }
    /* Gather, Accelerate's unit-stride DGEMV, scatter. */
    const int lenx = t == 'N' ? n : m, leny = t == 'N' ? m : n, one = 1;
    double *const bx = tiny_buf[0], *const by = tiny_buf[1];
    const double *xs = x;
    double *ys = y;
    if (incx != 1) {
        for (int k = 0; k < lenx; k++)
            bx[k] = x[(size_t)k * incx];
        xs = bx;
    }
    if (incy != 1) {
        if (*beta != 0.0)  /* DGEMV does not read y when beta is zero */
            for (int k = 0; k < leny; k++)
                by[k] = y[(size_t)k * incy];
        ys = by;
    }
    cpu_dgemv(trans, mp, np, alpha, a, ldap, xs, &one, beta, ys, &one, 1);
    if (incy != 1)
        for (int k = 0; k < leny; k++)
            y[(size_t)k * incy] = ys[k];
    return 1;
}

/* The DGEMV a call goes to: under the stride route, unit stride to OpenBLAS, except
   (stride+small) matrices of at most small_bytes. */
static inline dgemv_fn pick_dgemv(const int *m, const int *n, const int *incx, const int *incy)
{
    if (!dgemv_stride)
        return cpu_dgemv;
    /* VASP's ranks call BLAS from one thread, so plain counters suffice. */
    if (*incx != 1 || *incy != 1) {
        dgemv_calls[1]++;
        return dgemv_strided_accelerate ? cpu_dgemv : unit_dgemv;
    }
    if (dgemv_small && *m > 0 && *n > 0 && (size_t)*m * (size_t)*n * sizeof(double) <= small_bytes) {
        dgemv_calls[2]++;
        return cpu_dgemv;
    }
    dgemv_calls[0]++;
    return unit_dgemv;
}

/* ---- shape table ---------------------------------------------------------- */

enum { OP_DGEMV, OP_DGEMM };
#define SLOTS 16384  /* power of two; keys beyond this are only counted */

struct key {
    const void *site;
    int op, m, n, k, lda, ldb, ldc;  /* DGEMV: ldb = incx, ldc = incy, k = 0 */
    char ta, tb;
    signed char alpha_class, beta_class;
};

struct entry {
    struct key key;
    int used;
    uint64_t calls, ticks, max_ticks;
};

static struct entry table[SLOTS];
static uint64_t dropped, total_calls[2], total_ticks[2];
static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;

static signed char scalar_class(double v) { return v == 0.0 ? 0 : v == 1.0 ? 1 : 2; }

static uint32_t key_hash(const struct key *k)
{
    uint64_t h = 1469598103934665603ull ^ (uint64_t)(uintptr_t)k->site;
    const int f[] = {k->op, k->m, k->n, k->k, k->lda, k->ldb, k->ldc, k->ta, k->tb,
                     k->alpha_class, k->beta_class};
    for (size_t i = 0; i < sizeof f / sizeof f[0]; i++)
        h = (h ^ (uint32_t)f[i]) * 1099511628211ull;
    return (uint32_t)(h ^ (h >> 32));
}

static int key_same(const struct key *x, const struct key *y)
{
    return x->site == y->site && x->op == y->op && x->m == y->m && x->n == y->n &&
           x->k == y->k && x->lda == y->lda && x->ldb == y->ldb && x->ldc == y->ldc &&
           x->ta == y->ta && x->tb == y->tb && x->alpha_class == y->alpha_class &&
           x->beta_class == y->beta_class;
}

static void record(const struct key *k, uint64_t ticks)
{
    os_unfair_lock_lock(&lock);
    total_calls[k->op]++;
    total_ticks[k->op] += ticks;
    uint32_t h = key_hash(k);
    for (uint32_t probe = 0; probe < SLOTS; probe++) {
        struct entry *e = &table[(h + probe) & (SLOTS - 1)];
        if (!e->used) {
            *e = (struct entry){.key = *k, .used = 1, .calls = 1, .ticks = ticks,
                                .max_ticks = ticks};
            goto out;
        }
        if (key_same(&e->key, k)) {
            e->calls++;
            e->ticks += ticks;
            if (ticks > e->max_ticks)
                e->max_ticks = ticks;
            goto out;
        }
    }
    dropped++;
out:
    os_unfair_lock_unlock(&lock);
}

/* ---- DGEMV reuse probe (level REUSE) ------------------------------------- */

#define SITES 1024
#define RUN_BUCKETS 8  /* run lengths 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, >= 65 */

struct site_state {
    const void *site;
    int used, m, n, lda, run;
    uint64_t hash;
    const char *a, *y_lo, *y_hi;
    uint64_t calls, same_content, same_pointer_changed, feeds_next, runs[RUN_BUCKETS];
};

static struct site_state sites[SITES];
static uint64_t sites_dropped, feeds_from_previous_call;
static const char *prev_y_lo, *prev_y_hi;

static int bucket(int run)
{
    int b = 0;
    for (int len = 1; len < run && b < RUN_BUCKETS - 1; len *= 2)
        b++;
    return b;
}

/* Stored elements of the m x n matrix with leading dimension lda. */
static uint64_t matrix_hash(const double *a, int m, int n, int lda)
{
    uint64_t h = 1469598103934665603ull;
    for (int j = 0; j < n; j++) {
        const uint64_t *col = (const uint64_t *)(const void *)(a + (size_t)j * lda);
        for (int i = 0; i < m; i++)
            h = (h ^ col[i]) * 1099511628211ull;
    }
    return h;
}

static void span(const double *v, int len, int inc, const char **lo, const char **hi)
{
    size_t bytes = len > 0 ? ((size_t)(len - 1) * (size_t)(inc < 0 ? -inc : inc) + 1) * sizeof *v : 0;
    *lo = (const char *)v;
    *hi = *lo + bytes;
}

static int overlaps(const char *lo, const char *hi, const char *lo2, const char *hi2)
{
    return lo && lo2 && lo < hi2 && lo2 < hi;
}

static void reuse_probe(const void *site, char trans, int m, int n, const double *a, int lda,
                        const double *x, int incx, const double *y, int incy)
{
    int tr = trans != 'N' && trans != 'n';
    const char *x_lo, *x_hi, *y_lo, *y_hi;
    span(x, tr ? m : n, incx, &x_lo, &x_hi);
    span(y, tr ? n : m, incy, &y_lo, &y_hi);
    uint64_t h = matrix_hash(a, m, n, lda);
    os_unfair_lock_lock(&lock);
    if (overlaps(x_lo, x_hi, prev_y_lo, prev_y_hi))
        feeds_from_previous_call++;
    prev_y_lo = y_lo;
    prev_y_hi = y_hi;
    uint32_t slot = (uint32_t)(((uintptr_t)site >> 2) * 2654435761u);
    struct site_state *s = NULL;
    for (uint32_t probe = 0; probe < SITES; probe++) {
        struct site_state *c = &sites[(slot + probe) & (SITES - 1)];
        if (!c->used || c->site == site) {
            s = c;
            break;
        }
    }
    if (!s) {
        sites_dropped++;
        goto out;
    }
    if (!s->used) {
        *s = (struct site_state){.site = site, .used = 1};
    } else {
        int same_dims = s->m == m && s->n == n && s->lda == lda;
        int dep = overlaps(x_lo, x_hi, s->y_lo, s->y_hi);
        if (dep)
            s->feeds_next++;
        if (same_dims && s->hash == h) {
            s->same_content++;
        } else if (s->a == (const char *)a) {
            s->same_pointer_changed++;
        }
        if (same_dims && s->hash == h && !dep) {
            s->run++;
            goto keep;
        }
        s->runs[bucket(s->run)]++;
    }
    s->run = 1;
keep:
    s->calls++;
    s->m = m;
    s->n = n;
    s->lda = lda;
    s->hash = h;
    s->a = (const char *)a;
    s->y_lo = y_lo;
    s->y_hi = y_hi;
out:
    os_unfair_lock_unlock(&lock);
}

/* ---- interposers ---------------------------------------------------------- */

void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, const double *x, const int *incx,
            const double *beta, double *y, const int *incy, size_t len_trans)
{
    pthread_once(&resolve_once, resolve);
    int level = vmb_profile_level();
    dgemv_fn f = pick_dgemv(m, n, incx, incy);
    /* The fast path takes only calls bound for Accelerate (v0.8d). */
    const int tiny = dgemv_tiny && f == cpu_dgemv;
    if (level == VMB_PROFILE_OFF) {
        if (!tiny || !tiny_dgemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy))
            f(trans, m, n, alpha, a, lda, x, incx, beta, y, incy, len_trans);
        return;
    }
    const void *site = __builtin_return_address(0);
    if (level == VMB_PROFILE_REUSE && *m > 0 && *n > 0)
        reuse_probe(site, *trans, *m, *n, a, *lda, x, *incx, y, *incy);
    struct key k = {.site = site, .op = OP_DGEMV, .m = *m, .n = *n, .lda = *lda,
                    .ldb = *incx, .ldc = *incy, .ta = *trans, .tb = ' ',
                    .alpha_class = scalar_class(*alpha), .beta_class = scalar_class(*beta)};
    uint64_t t0 = vmb_ticks();
    if (!tiny || !tiny_dgemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy))
        f(trans, m, n, alpha, a, lda, x, incx, beta, y, incy, len_trans);
    record(&k, vmb_ticks() - t0);
}

void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda, const double *b,
            const int *ldb, const double *beta, double *c, const int *ldc, size_t len_transa,
            size_t len_transb)
{
    pthread_once(&resolve_once, resolve);
    if (vmb_profile_level() == VMB_PROFILE_OFF) {
        cpu_dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, len_transa,
                  len_transb);
        return;
    }
    struct key key = {.site = __builtin_return_address(0), .op = OP_DGEMM, .m = *m, .n = *n,
                      .k = *k, .lda = *lda, .ldb = *ldb, .ldc = *ldc, .ta = *transa,
                      .tb = *transb, .alpha_class = scalar_class(*alpha),
                      .beta_class = scalar_class(*beta)};
    uint64_t t0 = vmb_ticks();
    cpu_dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, len_transa,
              len_transb);
    record(&key, vmb_ticks() - t0);
}

/* ---- report section ------------------------------------------------------- */

static const char *const class_names[3] = {"zero", "one", "other"};

uint64_t vmb_blas_write_json(FILE *out)
{
    os_unfair_lock_lock(&lock);
    const char *lib = strrchr(blas_library, '/');
    fprintf(out, "{\"cpu_library\": ");
    vmb_json_string(out, blas_library[0] ? (lib ? lib + 1 : blas_library) : NULL);
    fprintf(out, ", \"totals\": {\"dgemv\": {\"calls\": %llu, \"seconds\": %.9f}, "
                 "\"dgemm\": {\"calls\": %llu, \"seconds\": %.9f}},\n  \"dropped_keys\": %llu,"
                 " \"shapes\": [",
            (unsigned long long)total_calls[OP_DGEMV], vmb_ticks_to_s(total_ticks[OP_DGEMV]),
            (unsigned long long)total_calls[OP_DGEMM], vmb_ticks_to_s(total_ticks[OP_DGEMM]),
            (unsigned long long)dropped);
    int first = 1;
    for (int i = 0; i < SLOTS; i++) {
        const struct entry *e = &table[i];
        if (!e->used)
            continue;
        const struct key *k = &e->key;
        fprintf(out, "%s\n   {\"op\": \"%s\", \"m\": %d, \"n\": %d, ", first ? "" : ",",
                k->op == OP_DGEMV ? "dgemv" : "dgemm", k->m, k->n);
        if (k->op == OP_DGEMV)
            fprintf(out, "\"trans\": \"%c\", \"lda\": %d, \"incx\": %d, \"incy\": %d, ", k->ta,
                    k->lda, k->ldb, k->ldc);
        else
            fprintf(out, "\"k\": %d, \"transa\": \"%c\", \"transb\": \"%c\", \"lda\": %d, "
                         "\"ldb\": %d, \"ldc\": %d, ",
                    k->k, k->ta, k->tb, k->lda, k->ldb, k->ldc);
        fprintf(out, "\"alpha\": \"%s\", \"beta\": \"%s\", \"calls\": %llu, \"seconds\": %.9f, "
                     "\"max_seconds\": %.9f, \"site\": ",
                class_names[k->alpha_class], class_names[k->beta_class],
                (unsigned long long)e->calls, vmb_ticks_to_s(e->ticks),
                vmb_ticks_to_s(e->max_ticks));
        vmb_site_write_json(out, k->site);
        fputc('}', out);
        first = 0;
    }
    fprintf(out, "]");
    if (vmb_profile_level() == VMB_PROFILE_REUSE) {
        fprintf(out, ",\n  \"reuse\": {\"run_buckets\": [\"1\", \"2\", \"3-4\", \"5-8\", "
                     "\"9-16\", \"17-32\", \"33-64\", \">=65\"], \"sites_dropped\": %llu, "
                     "\"feeds_from_previous_call\": %llu, \"sites\": [",
                (unsigned long long)sites_dropped, (unsigned long long)feeds_from_previous_call);
        first = 1;
        for (int i = 0; i < SITES; i++) {
            struct site_state *s = &sites[i];
            if (!s->used)
                continue;
            uint64_t runs[RUN_BUCKETS];
            memcpy(runs, s->runs, sizeof runs);
            runs[bucket(s->run)]++;  /* the open run */
            fprintf(out, "%s\n   {\"calls\": %llu, \"same_content\": %llu, "
                         "\"same_pointer_changed\": %llu, \"feeds_next\": %llu, \"runs\": [",
                    first ? "" : ",", (unsigned long long)s->calls,
                    (unsigned long long)s->same_content,
                    (unsigned long long)s->same_pointer_changed,
                    (unsigned long long)s->feeds_next);
            for (int b = 0; b < RUN_BUCKETS; b++)
                fprintf(out, "%s%llu", b ? ", " : "", (unsigned long long)runs[b]);
            fprintf(out, "], \"site\": ");
            vmb_site_write_json(out, s->site);
            fputc('}', out);
            first = 0;
        }
        fprintf(out, "]}");
    }
    fputc('}', out);
    uint64_t n = dropped;
    os_unfair_lock_unlock(&lock);
    return n;
}
