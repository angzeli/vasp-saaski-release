/* v0.7 ArmPL libfftw3 shim test (#24), linked like VASP: libvmb.a ahead of
 * OpenBLAS and the shim's libfftw3 (make test-armpl ARMPL=...).
 *
 * 1. No BLAS or LAPACK symbol a process looks up globally comes from ArmPL:
 *    the shim loads it privately, so it cannot bind VASP's calls under Open
 *    MPI's flat namespace.
 * 2. VASP's transforms through libvmb's interposer (plan cache on, its default)
 *    and the shim are bit-identical to ArmPL's own dfftw_* called directly: the
 *    3D shapes of the HSE06 and PBE censuses in both directions, a batched 1D
 *    transform, and batched real-to-complex and back.
 * 3. Since v0.8 (#40): vasp_gam's 3D real-to-complex transforms in place, on the
 *    108-atom cell's orbital and exact-exchange grids, through the cache (a new
 *    entry, then a hit on other arrays, and dfftw_execute_ on a handle) are
 *    bit-identical to ArmPL's own plans, both ways; the cache declares them.
 * 4. The rank report's fft_library names the shim's libfftw3 and ArmPL. */
#define _DARWIN_C_SOURCE
#include <complex.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef VMB_ARMPL_LIBRARY
#error "define VMB_ARMPL_LIBRARY"
#endif

typedef void *plan_t;
void dfftw_plan_dft_3d_(plan_t *, const int *, const int *, const int *, void *, void *,
                        const int *, const int *);
void dfftw_plan_many_dft_(plan_t *, const int *, const int *, const int *, void *, const int *,
                          const int *, const int *, void *, const int *, const int *,
                          const int *, const int *, const int *);
void dfftw_plan_many_dft_r2c_(plan_t *, const int *, const int *, const int *, void *,
                              const int *, const int *, const int *, void *, const int *,
                              const int *, const int *, const int *);
void dfftw_plan_many_dft_c2r_(plan_t *, const int *, const int *, const int *, void *,
                              const int *, const int *, const int *, void *, const int *,
                              const int *, const int *, const int *);
void dfftw_plan_dft_r2c_3d_(plan_t *, const int *, const int *, const int *, void *, void *,
                            const int *);
void dfftw_plan_dft_c2r_3d_(plan_t *, const int *, const int *, const int *, void *, void *,
                            const int *);
void dfftw_execute_(const plan_t *);
void dfftw_execute_dft_(const plan_t *, void *, void *);
void dfftw_execute_dft_r2c_(const plan_t *, void *, void *);
void dfftw_execute_dft_c2r_(const plan_t *, void *, void *);
void dfftw_destroy_plan_(const plan_t *);
void vmb_fftw_library_write_json(FILE *out);
void vmb_fftw_cache_write_json(FILE *out);

static int failures;
static void check(int ok, const char *what)
{
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

static void fill(double *x, size_t n, unsigned seed)
{
    for (size_t i = 0; i < n; i++)
        x[i] = sin(0.37 * (double)(i + seed)) + 0.25 * cos(1.3 * (double)((i + seed) % 97));
}

static double *alloc(size_t doubles) { return aligned_alloc(64, ((doubles * 8 + 63) / 64) * 64); }

/* ArmPL's own entry points, loaded privately, as the reference. */
static struct {
    void (*plan_3d)(plan_t *, const int *, const int *, const int *, void *, void *, const int *,
                    const int *);
    void (*plan_many)(plan_t *, const int *, const int *, const int *, void *, const int *,
                      const int *, const int *, void *, const int *, const int *, const int *,
                      const int *, const int *);
    void (*plan_many_r)(plan_t *, const int *, const int *, const int *, void *, const int *,
                        const int *, const int *, void *, const int *, const int *, const int *,
                        const int *);
    void (*plan_many_c)(plan_t *, const int *, const int *, const int *, void *, const int *,
                        const int *, const int *, void *, const int *, const int *, const int *,
                        const int *);
    void (*plan_real[2])(plan_t *, const int *, const int *, const int *, void *, void *,
                         const int *);  /* r2c, c2r */
    void (*execute)(const plan_t *);
    void (*destroy)(const plan_t *);
} ref;

static void blas_not_from_armpl(void)
{
    static const char *const symbols[] = {"dgemv_", "dgemm_", "zgemm_", "zgemv_", "ddot_",
                                          "zdotc_", "daxpy_", "dgetrf_", "zheevd_", "zpotrf_",
                                          "dsyev_", "cblas_zgemm"};
    int clean = 1;
    for (size_t i = 0; i < sizeof symbols / sizeof *symbols; i++) {
        void *p = dlsym(RTLD_DEFAULT, symbols[i]);
        Dl_info info;
        if (p && dladdr(p, &info) && strstr(info.dli_fname, "armpl")) {
            printf("     %s binds to %s\n", symbols[i], info.dli_fname);
            clean = 0;
        }
    }
    check(clean, "no BLAS/LAPACK symbol binds to ArmPL");
}

static void case_3d(int nx, int ny, int nz, int sign)
{
    const int flags = 64;  /* FFTW_ESTIMATE, as VASP plans */
    size_t n = 2 * (size_t)nx * ny * nz;
    double *pristine = alloc(n), *a = alloc(n), *b = alloc(n), *c = alloc(n);
    fill(pristine, n, nx + sign + 3);
    /* Through the interposer: two plans of one shape (the second a cache hit),
       executed through dfftw_execute_ and through the new-array execute. */
    plan_t p, q;
    memcpy(a, pristine, n * 8);
    dfftw_plan_dft_3d_(&p, &nx, &ny, &nz, a, a, &sign, &flags);
    memcpy(a, pristine, n * 8);
    dfftw_execute_(&p);
    dfftw_plan_dft_3d_(&q, &nx, &ny, &nz, b, b, &sign, &flags);
    memcpy(b, pristine, n * 8);
    dfftw_execute_dft_(&q, b, b);
    dfftw_destroy_plan_(&p);
    dfftw_destroy_plan_(&q);
    /* ArmPL directly. */
    memcpy(c, pristine, n * 8);
    ref.plan_3d(&p, &nx, &ny, &nz, c, c, &sign, &flags);
    memcpy(c, pristine, n * 8);
    ref.execute(&p);
    ref.destroy(&p);
    char what[96];
    snprintf(what, sizeof what, "3D %dx%dx%d sign %+d bit-identical (execute, new-array execute)",
             nx, ny, nz, sign);
    check(!memcmp(a, c, n * 8) && !memcmp(b, c, n * 8), what);
    free(pristine), free(a), free(b), free(c);
}

static void case_many_1d(void)
{
    const int rank = 1, len = 60, howmany = 567, stride = 567, dist = 1, sign = -1, flags = 64;
    size_t n = 2 * (size_t)len * howmany;
    double *pristine = alloc(n), *a = alloc(n), *c = alloc(n);
    fill(pristine, n, 7);
    plan_t p;
    memcpy(a, pristine, n * 8);
    dfftw_plan_many_dft_(&p, &rank, &len, &howmany, a, &len, &stride, &dist, a, &len, &stride,
                         &dist, &sign, &flags);
    dfftw_execute_(&p);
    dfftw_destroy_plan_(&p);
    memcpy(c, pristine, n * 8);
    ref.plan_many(&p, &rank, &len, &howmany, c, &len, &stride, &dist, c, &len, &stride, &dist,
                  &sign, &flags);
    ref.execute(&p);
    ref.destroy(&p);
    check(!memcmp(a, c, n * 8), "batched 1D 60 x 567 bit-identical");
    free(pristine), free(a), free(c);
}

static void case_many_real(void)
{
    const int rank = 1, len = 160, howmany = 480, one = 1, rdist = 162, cdist = 81, flags = 64;
    const int nembed = 160;
    size_t n = (size_t)rdist * howmany;  /* in place: 162 doubles = 81 complex per transform */
    double *pristine = alloc(n), *a = alloc(n), *c = alloc(n);
    fill(pristine, n, 11);
    plan_t pr, pc;
    memcpy(a, pristine, n * 8);
    dfftw_plan_many_dft_r2c_(&pr, &rank, &len, &howmany, a, &nembed, &one, &rdist, a, &nembed,
                             &one, &cdist, &flags);
    dfftw_plan_many_dft_c2r_(&pc, &rank, &len, &howmany, a, &nembed, &one, &cdist, a, &nembed,
                             &one, &rdist, &flags);
    memcpy(a, pristine, n * 8);
    dfftw_execute_(&pr);
    dfftw_execute_(&pc);
    dfftw_destroy_plan_(&pr);
    dfftw_destroy_plan_(&pc);
    memcpy(c, pristine, n * 8);
    ref.plan_many_r(&pr, &rank, &len, &howmany, c, &nembed, &one, &rdist, c, &nembed, &one,
                    &cdist, &flags);
    ref.plan_many_c(&pc, &rank, &len, &howmany, c, &nembed, &one, &cdist, c, &nembed, &one,
                    &rdist, &flags);
    memcpy(c, pristine, n * 8);
    ref.execute(&pr);
    ref.execute(&pc);
    ref.destroy(&pr);
    ref.destroy(&pc);
    check(!memcmp(a, c, n * 8), "batched r2c then c2r, 160 x 480, bit-identical");
    free(pristine), free(a), free(c);
}

/* In place, as vasp_gam's FFTBRC_PLAN: r2c on real data, then c2r on its result. */
static void case_real_3d(int nx, int ny, int nz)
{
    typedef void (*plan_fn)(plan_t *, const int *, const int *, const int *, void *, void *,
                            const int *);
    typedef void (*exec_fn)(const plan_t *, void *, void *);
    static const plan_fn plan[2] = {dfftw_plan_dft_r2c_3d_, dfftw_plan_dft_c2r_3d_};
    static const exec_fn exec[2] = {dfftw_execute_dft_r2c_, dfftw_execute_dft_c2r_};
    static const char *const name[2] = {"r2c", "c2r"};
    const int flags = 64;  /* FFTW_ESTIMATE, as VASP plans */
    size_t n = 2 * (size_t)(nx / 2 + 1) * ny * nz;  /* padded real grid = complex half grid */
    double *pristine = alloc(n), *a = alloc(n), *b = alloc(n), *c = alloc(n);
    fill(pristine, n, nx + 5);
    for (int d = 0; d < 2; d++) {
        /* A new entry executed through dfftw_execute_ on its own arrays, then a hit
           planned on other arrays and run through the new-array execute. */
        plan_t p, q;
        plan[d](&p, &nx, &ny, &nz, a, a, &flags);
        memcpy(a, pristine, n * 8);
        dfftw_execute_(&p);
        plan[d](&q, &nx, &ny, &nz, b, b, &flags);
        memcpy(b, pristine, n * 8);
        exec[d](&q, b, b);
        dfftw_destroy_plan_(&p);
        dfftw_destroy_plan_(&q);
        memcpy(c, pristine, n * 8);
        ref.plan_real[d](&p, &nx, &ny, &nz, c, c, &flags);
        memcpy(c, pristine, n * 8);
        ref.execute(&p);
        ref.destroy(&p);
        char what[112];
        snprintf(what, sizeof what, "%s 3D %dx%dx%d in place bit-identical (cached: execute, "
                 "new-array execute)", name[d], nx, ny, nz);
        check(!memcmp(a, c, n * 8) && !memcmp(b, c, n * 8), what);
        memcpy(pristine, c, n * 8);  /* c2r runs on the r2c result */
    }
    free(pristine), free(a), free(b), free(c);
}

int main(void)
{
    blas_not_from_armpl();  /* before this test loads ArmPL itself */
    void *h = dlopen(VMB_ARMPL_LIBRARY, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        printf("FAIL: cannot load %s\n", VMB_ARMPL_LIBRARY);
        return 1;
    }
    *(void **)&ref.plan_3d = dlsym(h, "dfftw_plan_dft_3d_");
    *(void **)&ref.plan_many = dlsym(h, "dfftw_plan_many_dft_");
    *(void **)&ref.plan_many_r = dlsym(h, "dfftw_plan_many_dft_r2c_");
    *(void **)&ref.plan_many_c = dlsym(h, "dfftw_plan_many_dft_c2r_");
    *(void **)&ref.plan_real[0] = dlsym(h, "dfftw_plan_dft_r2c_3d_");
    *(void **)&ref.plan_real[1] = dlsym(h, "dfftw_plan_dft_c2r_3d_");
    *(void **)&ref.execute = dlsym(h, "dfftw_execute_");
    *(void **)&ref.destroy = dlsym(h, "dfftw_destroy_plan_");
    case_3d(24, 24, 60, 1);
    case_3d(24, 24, 60, -1);
    case_3d(30, 30, 80, 1);
    case_3d(30, 30, 80, -1);
    case_many_1d();
    case_many_real();
    case_real_3d(90, 90, 80);  /* g331g orbitals */
    case_real_3d(70, 70, 60);  /* g331g exact exchange */

    char cache[1024];
    FILE *fc = fmemopen(cache, sizeof cache, "w");
    vmb_fftw_cache_write_json(fc);
    fclose(fc);
    printf("     fftw_plan_cache %s\n", cache);
    check(strstr(cache, "\"dft_r2c_3d\": {\"hits\": 2, \"misses\": 2, \"bypassed\": 0}") &&
              strstr(cache, "\"dft_c2r_3d\": {\"hits\": 2, \"misses\": 2, \"bypassed\": 0}"),
          "fftw_plan_cache declares the real-to-complex hits and misses");

    char json[2048];
    FILE *f = fmemopen(json, sizeof json, "w");
    vmb_fftw_library_write_json(f);
    fclose(f);
    printf("     fft_library %s\n", json);
    check(strstr(json, "\"image\": \"libfftw3") && strstr(json, "\"backend\": \"libarmpl_lp64.dylib\""),
          "fft_library names the shim's libfftw3 and ArmPL");
    printf("%s: %d failures\n", failures ? "FAIL" : "PASS", failures);
    return failures != 0;
}
