/* v0.8 DGEMV route and DGEMM library choice (#39), linked like VASP (libvmb.a ahead of
 * OpenBLAS). make test runs it with VMB_DGEMV_ROUTE=stride+small, =stride and =all, with
 * VMB_DGEMM_LIBRARY=openblas, and with VMB_DBLAS_LIBRARY=openblas:
 * - each DGEMV result is bit-identical to the library the rule names: under "stride",
 *   Accelerate for incx or incy other than 1 and OpenBLAS for unit stride; under
 *   "stride+small", also Accelerate for unit-stride matrices of at most
 *   VMB_DGEMV_SMALL_BYTES (default 1 MiB); under "all", Accelerate; with OpenBLAS
 *   selected, OpenBLAS;
 * - each DGEMM result is bit-identical to the selected DGEMM library;
 * - the two libraries agree to 1e-12 relative, so either route is safe;
 * - the dblas_route declaration names the route and counts the stride route's calls. */
#define _DARWIN_C_SOURCE
#include "vmb.h"
#include "vmb_internal.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*dgemv_fn)(const char *, const int *, const int *, const double *,
                         const double *, const int *, const double *, const int *,
                         const double *, double *, const int *, size_t);
typedef void (*dgemm_fn)(const char *, const char *, const int *, const int *, const int *,
                         const double *, const double *, const int *, const double *,
                         const int *, const double *, double *, const int *, size_t, size_t);
void dgemv_(const char *, const int *, const int *, const double *, const double *,
            const int *, const double *, const int *, const double *, double *, const int *,
            size_t);
void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
            const double *, const int *, const double *, const int *, const double *, double *,
            const int *, size_t, size_t);

static int failures;
static void check(int ok, const char *what)
{
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

static void fill(double *x, size_t n, unsigned seed)
{
    for (size_t i = 0; i < n; i++)
        x[i] = sin(0.7071 * (double)(i + 1) * (double)(seed + 1)) * 0.999;
}

static const char *env(const char *name, const char *dflt)
{
    const char *v = getenv(name);
    return v ? v : dflt;
}

struct shape { char t; int m, n, incx, incy; };

int main(void)
{
    /* The build defaults this test is built with (Makefile): Accelerate, stride, DGEMM on
       Accelerate. The settings below override them as libvmb does. */
    int accelerate = strcmp(env("VMB_DBLAS_LIBRARY", "accelerate"), "accelerate") == 0;
    const char *route = env("VMB_DGEMV_ROUTE", "stride+small");
    int stride = accelerate && strncmp(route, "stride", 6) == 0;
    int small = accelerate && strcmp(route, "stride+small") == 0;
    unsigned long long small_bytes = strtoull(env("VMB_DGEMV_SMALL_BYTES", "1048576"), NULL, 10);
    int dgemm_acc = accelerate && strcmp(env("VMB_DGEMM_LIBRARY", "accelerate"), "accelerate") == 0;
    dgemv_fn ob_gemv = (dgemv_fn)vmb_find_symbol("libopenblas", "dgemv_", (const void *)dgemv_,
                                                 NULL, 0);
    dgemm_fn ob_gemm = (dgemm_fn)vmb_find_symbol("libopenblas", "dgemm_", (const void *)dgemm_,
                                                 NULL, 0);
    void *h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",
                     RTLD_NOW | RTLD_LOCAL);
    dgemv_fn acc_gemv = h ? (dgemv_fn)dlsym(h, "dgemv_") : NULL;
    dgemm_fn acc_gemm = h ? (dgemm_fn)dlsym(h, "dgemm_") : NULL;
    if (!ob_gemv || !ob_gemm || !acc_gemv || !acc_gemm) {
        printf("FAIL: OpenBLAS or Accelerate dgemv_/dgemm_ not found\n");
        return 1;
    }
    /* The HSE06 augmentation shapes (strided) and projector-like shapes (unit stride). */
    static const struct shape shapes[] = {
        {'N', 324, 25, 2, 2}, {'T', 324, 9, 2, 2},   {'N', 324, 25, 1, 2}, {'T', 324, 25, 2, 1},
        {'T', 4727, 18, 1, 1}, {'N', 4727, 8, 1, 1}, {'N', 648, 9, 1, 1},  {'T', 21, 3, -1, 1},
        {'T', 21108, 18, 1, 1}, {'N', 21108, 8, 1, 1},
    };
    const double alpha = 1.0, beta = 0.5;
    unsigned long long strided = 0, unit = 0, unit_small = 0;
    for (size_t i = 0; i < sizeof shapes / sizeof *shapes; i++) {
        const struct shape *s = &shapes[i];
        int lx = s->t == 'N' ? s->n : s->m, ly = s->t == 'N' ? s->m : s->n, lda = s->m;
        size_t na = (size_t)lda * s->n, nx = (size_t)lx * abs(s->incx), ny = (size_t)ly * abs(s->incy);
        double *a = malloc(na * 8), *x = malloc(nx * 8), *y0 = malloc(ny * 8);
        double *got = malloc(ny * 8), *viaob = malloc(ny * 8), *viaacc = malloc(ny * 8);
        fill(a, na, 1 + i), fill(x, nx, 2 + i), fill(y0, ny, 3 + i);
        memcpy(got, y0, ny * 8), memcpy(viaob, y0, ny * 8), memcpy(viaacc, y0, ny * 8);
        dgemv_(&s->t, &s->m, &s->n, &alpha, a, &lda, x, &s->incx, &beta, got, &s->incy, 1);
        ob_gemv(&s->t, &s->m, &s->n, &alpha, a, &lda, x, &s->incx, &beta, viaob, &s->incy, 1);
        acc_gemv(&s->t, &s->m, &s->n, &alpha, a, &lda, x, &s->incx, &beta, viaacc, &s->incy, 1);
        int is_strided = s->incx != 1 || s->incy != 1;
        int is_small = (unsigned long long)s->m * (unsigned long long)s->n * 8ull <= small_bytes;
        int want_acc = accelerate && (!stride || is_strided || (small && is_small));
        if (stride)
            is_strided ? strided++ : (small && is_small) ? unit_small++ : unit++;
        double diff = 0, mag = 0;
        for (size_t j = 0; j < ny; j++) {
            diff = fmax(diff, fabs(viaacc[j] - viaob[j]));
            mag = fmax(mag, fabs(viaob[j]));
        }
        char what[160];
        snprintf(what, sizeof what, "dgemv %c %dx%d incx %d incy %d: bit-identical to %s; "
                 "libraries agree (%.1e)", s->t, s->m, s->n, s->incx, s->incy,
                 want_acc ? "Accelerate" : "OpenBLAS", diff / mag);
        check(!memcmp(got, want_acc ? viaacc : viaob, ny * 8) && diff <= 1e-12 * mag, what);
        free(a), free(x), free(y0), free(got), free(viaob), free(viaacc);
    }
    {   /* DGEMM: one HSE06 census shape (T 25x88, k = 324) */
        int m = 25, n = 88, k = 324, lda = 324, ldb = 324, ldc = 25;
        size_t na = (size_t)lda * m, nb = (size_t)ldb * n, nc = (size_t)ldc * n;
        double *a = malloc(na * 8), *b = malloc(nb * 8), *c0 = malloc(nc * 8);
        double *got = malloc(nc * 8), *viaob = malloc(nc * 8), *viaacc = malloc(nc * 8);
        fill(a, na, 11), fill(b, nb, 12), fill(c0, nc, 13);
        memcpy(got, c0, nc * 8), memcpy(viaob, c0, nc * 8), memcpy(viaacc, c0, nc * 8);
        dgemm_("T", "N", &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, got, &ldc, 1, 1);
        ob_gemm("T", "N", &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, viaob, &ldc, 1, 1);
        acc_gemm("T", "N", &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, viaacc, &ldc, 1, 1);
        check(!memcmp(got, dgemm_acc ? viaacc : viaob, nc * 8),
              dgemm_acc ? "dgemm T 25x88x324: bit-identical to Accelerate"
                        : "dgemm T 25x88x324: bit-identical to OpenBLAS");
        free(a), free(b), free(c0), free(got), free(viaob), free(viaacc);
    }
    char json[512];
    FILE *f = fmemopen(json, sizeof json, "w");
    vmb_dblas_route_write_json(f);
    fclose(f);
    char want[512];
    snprintf(want, sizeof want, "{\"dgemv\": \"%s\", \"dgemm\": \"%s\", \"small_bytes\": %llu, "
             "\"dgemv_strided_calls\": %llu, \"dgemv_unit_small_calls\": %llu, "
             "\"dgemv_unit_stride_calls\": %llu, \"tiny\": \"off\", \"tiny_elements\": 0, "
             "\"dgemv_tiny_calls\": 0}",  /* the tiny fast path (v0.8d) is off in this test */
             !accelerate ? "off" : small ? "stride+small" : stride ? "stride" : "all",
             !accelerate ? "off" : dgemm_acc ? "accelerate" : "openblas",
             small ? small_bytes : 0ull, strided, unit_small, unit);
    printf("     dblas_route %s\n", json);
    check(strcmp(json, want) == 0, "dblas_route declaration names the route and counts its calls");
    printf("%s: %d failures (VMB_DBLAS_LIBRARY=%s VMB_DGEMV_ROUTE=%s VMB_DGEMM_LIBRARY=%s)\n",
           failures ? "FAIL" : "PASS", failures, env("VMB_DBLAS_LIBRARY", "unset"),
           env("VMB_DGEMV_ROUTE", "unset"), env("VMB_DGEMM_LIBRARY", "unset"));
    return failures != 0;
}
