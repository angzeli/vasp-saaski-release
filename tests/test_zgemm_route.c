/* v0.7 ZGEMM shape route (#21), linked like VASP (libvmb.a ahead of OpenBLAS).
 * Run with VMB_ZGEMM_ROUTE=shape and =off (make test does both):
 * - each call's result is bit-identical to the library the rule names, Accelerate
 *   for n >= 24, m >= 32, k >= 56 and OpenBLAS otherwise (always OpenBLAS when off);
 * - routed and unrouted results agree to 1e-12 relative, so either route is safe;
 * - the declaration counts the routed calls, and every call is still a CPU call. */
#define _DARWIN_C_SOURCE
#include "vmb.h"
#include "vmb_internal.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*zgemm_fn)(const char *, const char *, const int *, const int *, const int *,
                         const double *, const double *, const int *, const double *,
                         const int *, const double *, double *, const int *, size_t, size_t);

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

struct shape {
    char ta, tb;
    int m, n, k, routed;
};

int main(void)
{
    const char *setting = getenv("VMB_ZGEMM_ROUTE");
    int on = setting && strcmp(setting, "shape") == 0;
    zgemm_fn openblas = (zgemm_fn)vmb_find_symbol("libopenblas", "zgemm_", (const void *)zgemm_,
                                                  NULL, 0);
    void *h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",
                     RTLD_NOW | RTLD_LOCAL);
    zgemm_fn accelerate = h ? (zgemm_fn)dlsym(h, "zgemm_") : NULL;
    if (!openblas || !accelerate) {
        printf("FAIL: OpenBLAS or Accelerate zgemm_ not found\n");
        return 1;
    }
    /* Census shapes on both sides of the boundary (docs/RESULTS-v0.7.md, 2.3). */
    static const struct shape shapes[] = {
        {'N', 'N', 256, 56, 56, 1}, {'C', 'N', 56, 24, 592, 1}, {'C', 'N', 32, 32, 592, 1},
        {'N', 'N', 80, 56, 56, 1},  {'C', 'N', 56, 8, 592, 0},  {'N', 'N', 592, 8, 56, 0},
        {'N', 'N', 17, 56, 56, 0},  {'C', 'N', 56, 24, 17, 0},
    };
    const double alpha[2] = {1.0, 0.0}, beta[2] = {0.5, 0.0};
    uint64_t expect_routed = 0;
    for (size_t i = 0; i < sizeof shapes / sizeof *shapes; i++) {
        const struct shape *s = &shapes[i];
        int lda = s->ta == 'N' ? s->m : s->k, ldb = s->k, ldc = s->m;
        size_t na = 2 * (size_t)lda * (s->ta == 'N' ? s->k : s->m), nb = 2 * (size_t)ldb * s->n,
               nc = 2 * (size_t)ldc * s->n;
        double *a = malloc(na * 8), *b = malloc(nb * 8), *c0 = malloc(nc * 8);
        double *got = malloc(nc * 8), *viaob = malloc(nc * 8), *viaacc = malloc(nc * 8);
        fill(a, na, 1 + i), fill(b, nb, 2 + i), fill(c0, nc, 3 + i);
        memcpy(got, c0, nc * 8), memcpy(viaob, c0, nc * 8), memcpy(viaacc, c0, nc * 8);
        zgemm_(&s->ta, &s->tb, &s->m, &s->n, &s->k, alpha, a, &lda, b, &ldb, beta, got, &ldc, 1, 1);
        openblas(&s->ta, &s->tb, &s->m, &s->n, &s->k, alpha, a, &lda, b, &ldb, beta, viaob, &ldc,
                 1, 1);
        accelerate(&s->ta, &s->tb, &s->m, &s->n, &s->k, alpha, a, &lda, b, &ldb, beta, viaacc,
                   &ldc, 1, 1);
        int want_acc = on && s->routed;
        expect_routed += want_acc;
        double diff = 0, mag = 0;
        for (size_t j = 0; j < nc; j++) {
            diff = fmax(diff, fabs(viaacc[j] - viaob[j]));
            mag = fmax(mag, fabs(viaob[j]));
        }
        char what[128];
        snprintf(what, sizeof what, "%c%c %dx%dx%d: bit-identical to %s; libraries agree (%.1e)",
                 s->ta, s->tb, s->m, s->n, s->k, want_acc ? "Accelerate" : "OpenBLAS", diff / mag);
        check(!memcmp(got, want_acc ? viaacc : viaob, nc * 8) && diff <= 1e-12 * mag, what);
        free(a), free(b), free(c0), free(got), free(viaob), free(viaacc);
    }
    char json[256];
    FILE *f = fmemopen(json, sizeof json, "w");
    vmb_zgemm_route_write_json(f);
    fclose(f);
    char want[256];
    snprintf(want, sizeof want, "{\"rule\": \"%s\", \"accelerate_calls\": %llu}",
             on ? "n>=24,m>=32,k>=56" : "off", (unsigned long long)expect_routed);
    printf("     zgemm_route %s\n", json);
    check(strcmp(json, want) == 0, "zgemm_route declaration counts the routed calls");
    struct vmb_snapshot snap;
    vmb_snapshot_get(&snap);
    check(snap.stats[VMB_STAT_CPU_CALLS] == sizeof shapes / sizeof *shapes,
          "every call is counted as a CPU call");
    printf("%s: %d failures (VMB_ZGEMM_ROUTE=%s)\n", failures ? "FAIL" : "PASS", failures,
           setting ? setting : "unset");
    return failures != 0;
}
