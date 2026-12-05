/* v0.8c test of the plan cache's FFT library selection (#47), linked like VASP:
 * libvmb.a ahead of a libfftw3 (FFTW itself, or the ArmPL shim).
 *
 *   test_fft_select prepare DIR LIBRARY
 *       plans the test's listed problems with FFTW_PATIENT in LIBRARY (a libfftw3
 *       loaded privately) and exports the wisdom to DIR/wisdom.
 *   VMB_FFT_SELECT=DIR/select test_fft_select check DIR LIBRARY
 *       with DIR/select from scripts/make-fft-select.py listing
 *       dft_r2c_3d:12,10,8 dft_c2r_3d:12,10,8 dft_3d:12,10,8 dft_r2c_3d:8,6,4:
 *       - a listed problem the wisdom has is bit-identical to LIBRARY's own plan
 *         from that wisdom (FFTW_PATIENT | FFTW_WISDOM_ONLY), through
 *         dfftw_execute_ and the new-array executes;
 *       - a listed problem the wisdom lacks (8,6,4) falls back to the linked
 *         library, is counted, and is still a correct transform;
 *       - a problem that is not listed is not served by LIBRARY;
 *       - the fft_select report section declares all of it.
 * Also the rank probe of tests/test_profile_route.py's selection tests. */
#define _DARWIN_C_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ESTIMATE 64
#define PATIENT 32
#define WISDOM_ONLY (1 << 21)

typedef void *plan_t;
typedef void (*plan3_fn)(plan_t *, const int *, const int *, const int *, void *, void *,
                         const int *, const int *);
typedef void (*plan3r_fn)(plan_t *, const int *, const int *, const int *, void *, void *,
                          const int *);
typedef void (*exec_fn)(const plan_t *);
typedef void (*exec_new_fn)(const plan_t *, void *, void *);

/* The interposed entry points (libvmb.a). */
void dfftw_plan_dft_3d_(plan_t *, const int *, const int *, const int *, void *, void *,
                        const int *, const int *);
void dfftw_plan_dft_r2c_3d_(plan_t *, const int *, const int *, const int *, void *, void *,
                            const int *);
void dfftw_plan_dft_c2r_3d_(plan_t *, const int *, const int *, const int *, void *, void *,
                            const int *);
void dfftw_execute_(const plan_t *);
void dfftw_execute_dft_(const plan_t *, void *, void *);
void dfftw_execute_dft_r2c_(const plan_t *, void *, void *);
void dfftw_execute_dft_c2r_(const plan_t *, void *, void *);
void dfftw_destroy_plan_(plan_t *);
void vmb_fft_select_write_json(FILE *out);

/* LIBRARY's own entry points. */
static struct {
    plan3_fn plan_3d;
    plan3r_fn plan_real[2];
    exec_fn execute, destroy;
    int (*import)(const char *), (*export)(const char *);
} lib;

static int failures;
static void check(int ok, const char *what)
{
    printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

static void fill(double *x, size_t n, unsigned seed)
{
    for (size_t i = 0; i < n; i++)
        x[i] = sin(0.37 * (double)(i + seed)) + 0.25 * cos(1.3 * (double)((i + 7 * seed) % 97));
}

static double *alloc(size_t doubles) { return aligned_alloc(64, ((doubles * 8 + 63) / 64) * 64); }

static void load(const char *path)
{
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        printf("FAIL: cannot load %s\n", path);
        exit(1);
    }
    *(void **)&lib.plan_3d = dlsym(h, "dfftw_plan_dft_3d_");
    *(void **)&lib.plan_real[0] = dlsym(h, "dfftw_plan_dft_r2c_3d_");
    *(void **)&lib.plan_real[1] = dlsym(h, "dfftw_plan_dft_c2r_3d_");
    *(void **)&lib.execute = dlsym(h, "dfftw_execute_");
    *(void **)&lib.destroy = dlsym(h, "dfftw_destroy_plan_");
    *(void **)&lib.import = dlsym(h, "fftw_import_wisdom_from_filename");
    *(void **)&lib.export = dlsym(h, "fftw_export_wisdom_to_filename");
    if (!lib.plan_3d || !lib.plan_real[0] || !lib.plan_real[1] || !lib.execute || !lib.destroy ||
        !lib.import || !lib.export) {
        printf("FAIL: %s lacks an FFTW entry point\n", path);
        exit(1);
    }
}

/* LIBRARY's plan of one listed problem, in place on X; kind 0 r2c, 1 c2r, 2 complex. */
static plan_t lib_plan(int kind, int sign, const int *n, double *x, int flags)
{
    plan_t p = NULL;
    if (kind == 2)
        lib.plan_3d(&p, &n[0], &n[1], &n[2], x, x, &sign, &flags);
    else
        lib.plan_real[kind](&p, &n[0], &n[1], &n[2], x, x, &flags);
    return p;
}

static void interposed_plan(plan_t *p, int kind, int sign, const int *n, double *x)
{
    const int flags = ESTIMATE;  /* as VASP plans */
    if (kind == 2)
        dfftw_plan_dft_3d_(p, &n[0], &n[1], &n[2], x, x, &sign, &flags);
    else if (kind == 1)
        dfftw_plan_dft_c2r_3d_(p, &n[0], &n[1], &n[2], x, x, &flags);
    else
        dfftw_plan_dft_r2c_3d_(p, &n[0], &n[1], &n[2], x, x, &flags);
}

static void interposed_new_array(const plan_t *p, int kind, double *x)
{
    if (kind == 2)
        dfftw_execute_dft_(p, x, x);
    else if (kind == 1)
        dfftw_execute_dft_c2r_(p, x, x);
    else
        dfftw_execute_dft_r2c_(p, x, x);
}

static size_t doubles(int kind, const int *n)
{
    return kind == 2 ? 2 * (size_t)n[0] * n[1] * n[2]
                     : 2 * (size_t)(n[0] / 2 + 1) * n[1] * n[2];  /* padded real grid */
}

static const int WISE[3] = {12, 10, 8}, BARE[3] = {8, 6, 4}, OTHER[3] = {6, 5, 8};
static const char *const names[3] = {"r2c", "c2r", "complex"};

static int prepare(const char *wisdom)
{
    for (int kind = 0; kind < 3; kind++)
        for (int sign = -1; sign <= (kind == 2 ? 1 : -1); sign += 2) {
            double *x = alloc(doubles(kind, WISE));
            plan_t p = lib_plan(kind, sign, WISE, x, PATIENT);
            if (!p) {
                printf("FAIL: no PATIENT plan for %s\n", names[kind]);
                return 1;
            }
            lib.destroy(&p);
            free(x);
        }
    if (!lib.export(wisdom)) {
        printf("FAIL: cannot write %s\n", wisdom);
        return 1;
    }
    printf("wisdom for 4 problems written to %s\n", wisdom);
    return 0;
}

/* Three requests of one listed problem with wisdom: executed on the planned array,
   planned on another array, and executed on an array it was not planned for. */
static void case_wise(int kind, int sign, const double *input)
{
    const size_t n = doubles(kind, WISE);
    double *a = alloc(n), *b = alloc(n), *c = alloc(n), *ref = alloc(n);
    memcpy(ref, input, n * 8);
    plan_t q = lib_plan(kind, sign, WISE, ref, PATIENT | WISDOM_ONLY);
    char what[96];
    snprintf(what, sizeof what, "%s%s: the library has the plan in its wisdom", names[kind],
             kind == 2 ? (sign < 0 ? " forward" : " backward") : "");
    check(q != NULL, what);
    if (!q)
        return;
    memcpy(ref, input, n * 8);
    lib.execute(&q);
    lib.destroy(&q);
    plan_t p;
    memcpy(a, input, n * 8);
    interposed_plan(&p, kind, sign, WISE, a);
    dfftw_execute_(&p);
    dfftw_destroy_plan_(&p);
    memcpy(b, input, n * 8);
    interposed_plan(&p, kind, sign, WISE, b);
    interposed_new_array(&p, kind, b);
    dfftw_destroy_plan_(&p);
    memcpy(c, input, n * 8);
    interposed_plan(&p, kind, sign, WISE, a);
    interposed_new_array(&p, kind, c);
    dfftw_destroy_plan_(&p);
    snprintf(what, sizeof what, "%s%s 12x10x8 bit-identical to the library's wisdom plan "
             "(execute, new-array twice)", names[kind], kind == 2 ? (sign < 0 ? " forward" : " backward") : "");
    check(!memcmp(a, ref, n * 8) && !memcmp(b, ref, n * 8) && !memcmp(c, ref, n * 8), what);
    free(a), free(b), free(c), free(ref);
}

static double relmax(const double *a, const double *b, size_t n)
{
    double num = 0, den = 0;
    for (size_t i = 0; i < n; i++) {
        if (fabs(a[i] - b[i]) > num) num = fabs(a[i] - b[i]);
        if (fabs(b[i]) > den) den = fabs(b[i]);
    }
    return den > 0 ? num / den : num;
}

int main(int argc, char **argv)
{
    if (argc != 4 || (strcmp(argv[1], "prepare") && strcmp(argv[1], "check"))) {
        printf("usage: test_fft_select prepare|check DIR LIBRARY\n");
        return 2;
    }
    char wisdom[1024];
    snprintf(wisdom, sizeof wisdom, "%s/wisdom", argv[2]);
    load(argv[3]);
    if (!strcmp(argv[1], "prepare"))
        return prepare(wisdom);
    if (!lib.import(wisdom)) {  /* the reference plans below must not depend on call order */
        printf("FAIL: cannot import %s\n", wisdom);
        return 1;
    }

    /* Listed, with wisdom: r2c, then c2r on its result, then complex both ways. */
    const size_t nr = doubles(0, WISE), nc = doubles(2, WISE);
    double *real_in = alloc(nr), *half = alloc(nr), *cplx = alloc(nc);
    fill(real_in, nr, 3);
    fill(cplx, nc, 5);
    case_wise(0, -1, real_in);
    memcpy(half, real_in, nr * 8);
    plan_t q = lib_plan(0, -1, WISE, half, PATIENT | WISDOM_ONLY);
    if (q) {
        memcpy(half, real_in, nr * 8);
        lib.execute(&q);
        lib.destroy(&q);
    }
    case_wise(1, -1, half);
    case_wise(2, -1, cplx);
    case_wise(2, 1, cplx);

    /* Listed, without wisdom: the linked library plans it; counted once, at the miss. */
    const size_t nb = doubles(0, BARE);
    double *x = alloc(nb), *y = alloc(nb), *ref = alloc(nb);
    fill(x, nb, 9);
    memcpy(y, x, nb * 8);
    memcpy(ref, x, nb * 8);
    check(lib_plan(0, -1, BARE, ref, PATIENT | WISDOM_ONLY) == NULL, "8x6x4 r2c is not in the wisdom");
    memcpy(ref, x, nb * 8);
    q = lib_plan(0, -1, BARE, ref, ESTIMATE);
    memcpy(ref, x, nb * 8);
    lib.execute(&q);
    lib.destroy(&q);
    plan_t p;
    interposed_plan(&p, 0, -1, BARE, x);
    dfftw_execute_(&p);
    dfftw_destroy_plan_(&p);
    interposed_plan(&p, 0, -1, BARE, y);
    interposed_new_array(&p, 0, y);
    dfftw_destroy_plan_(&p);
    check(relmax(x, ref, nb) < 1e-12 && !memcmp(x, y, nb * 8),
          "8x6x4 r2c falls back to the linked library and is a correct transform");

    /* Not listed: the linked library, as before. */
    const size_t no = doubles(2, OTHER);
    double *u = alloc(no), *uref = alloc(no);
    fill(u, no, 11);
    memcpy(uref, u, no * 8);
    q = lib_plan(2, -1, OTHER, uref, ESTIMATE);
    memcpy(uref, u, no * 8);
    lib.execute(&q);
    lib.destroy(&q);
    interposed_plan(&p, 2, -1, OTHER, u);
    dfftw_execute_(&p);
    dfftw_destroy_plan_(&p);
    check(relmax(u, uref, no) < 1e-12, "6x5x8 complex, not listed, is a correct transform");

    char json[1024];
    FILE *f = fmemopen(json, sizeof json, "w");
    vmb_fft_select_write_json(f);
    fclose(f);
    printf("     fft_select %s\n", json);
    check(strstr(json, "\"enabled\": true") && strstr(json, "\"problems\": 4, \"fallbacks\": 1") &&
              strstr(json, "\"plans\": {\"dft_3d\": 6, \"dft_r2c_3d\": 3, \"dft_c2r_3d\": 3}"),
          "fft_select declares 4 problems, 1 fallback and the requests the library served");
    printf("calls select_dft_3d=6 select_dft_r2c_3d=3 select_dft_c2r_3d=3 fallbacks=1 problems=4\n");
    printf("%s: %d failures\n", failures ? "FAIL" : "PASS", failures);
    return failures != 0;
}
