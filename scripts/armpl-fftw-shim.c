/* v0.7: a libfftw3 that runs Arm Performance Libraries' FFT (#24).
 *
 * Built as PREFIX/lib/libfftw3.dylib and linked with scripts/relink-vasp.sh
 * --fftw-prefix PREFIX. ArmPL is loaded here privately (RTLD_LOCAL), never
 * linked: it also exports a full BLAS and LAPACK, and with Open MPI's flat
 * namespace any image VASP loads globally could bind VASP's BLAS calls. Only
 * the FFTW entry points libvmb's FFTW interposer forwards to (the legacy
 * Fortran dfftw_* VASP calls, and fftw_alignment_of for the plan cache) are
 * defined, each a plain forward to ArmPL's own. The ArmPL image is fixed at
 * build time (VMB_ARMPL_LIBRARY), and vmb_fftw_backend() names it for the
 * rank reports. */
#define _DARWIN_C_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef VMB_ARMPL_LIBRARY
#error "define VMB_ARMPL_LIBRARY as the path of libarmpl_lp64.dylib"
#endif
#define CONFIG_ERROR 78

typedef void *plan_t;
typedef void (*plan3_fn)(plan_t *, const int *, const int *, const int *, void *, void *,
                         const int *, const int *);
typedef void (*plan3r_fn)(plan_t *, const int *, const int *, const int *, void *, void *,
                          const int *);
typedef void (*plan1_fn)(plan_t *, const int *, void *, void *, const int *, const int *);
typedef void (*many_fn)(plan_t *, const int *, const int *, const int *, void *, const int *,
                        const int *, const int *, void *, const int *, const int *,
                        const int *, const int *, const int *);
typedef void (*manyr_fn)(plan_t *, const int *, const int *, const int *, void *, const int *,
                         const int *, const int *, void *, const int *, const int *,
                         const int *, const int *);
typedef void (*exec_fn)(const plan_t *);
typedef void (*exec_new_fn)(const plan_t *, void *, void *);

static plan1_fn a_plan_1d;
static plan3_fn a_plan_3d;
static plan3r_fn a_plan_r2c_3d, a_plan_c2r_3d;
static many_fn a_plan_many;
static manyr_fn a_plan_many_r2c, a_plan_many_c2r;
static exec_fn a_execute, a_destroy;
static exec_new_fn a_execute_dft, a_execute_r2c, a_execute_c2r;
static int (*a_alignment_of)(double *);

static void *need(void *h, const char *name)
{
    void *p = dlsym(h, name);
    if (!p) {
        fprintf(stderr, "vmb armpl-fftw shim: %s missing from %s\n", name, VMB_ARMPL_LIBRARY);
        exit(CONFIG_ERROR);
    }
    return p;
}

__attribute__((constructor)) static void load_armpl(void)
{
    void *h = dlopen(VMB_ARMPL_LIBRARY, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "vmb armpl-fftw shim: cannot load %s: %s\n", VMB_ARMPL_LIBRARY, dlerror());
        exit(CONFIG_ERROR);
    }
    *(void **)&a_plan_1d = need(h, "dfftw_plan_dft_1d_");
    *(void **)&a_plan_3d = need(h, "dfftw_plan_dft_3d_");
    *(void **)&a_plan_r2c_3d = need(h, "dfftw_plan_dft_r2c_3d_");
    *(void **)&a_plan_c2r_3d = need(h, "dfftw_plan_dft_c2r_3d_");
    *(void **)&a_plan_many = need(h, "dfftw_plan_many_dft_");
    *(void **)&a_plan_many_r2c = need(h, "dfftw_plan_many_dft_r2c_");
    *(void **)&a_plan_many_c2r = need(h, "dfftw_plan_many_dft_c2r_");
    *(void **)&a_execute = need(h, "dfftw_execute_");
    *(void **)&a_execute_dft = need(h, "dfftw_execute_dft_");
    *(void **)&a_execute_r2c = need(h, "dfftw_execute_dft_r2c_");
    *(void **)&a_execute_c2r = need(h, "dfftw_execute_dft_c2r_");
    *(void **)&a_destroy = need(h, "dfftw_destroy_plan_");
    *(void **)&a_alignment_of = need(h, "fftw_alignment_of");
}

const char *vmb_fftw_backend(void) { return VMB_ARMPL_LIBRARY; }

void dfftw_plan_dft_1d_(plan_t *p, const int *n, void *in, void *out, const int *sign,
                        const int *flags)
{
    a_plan_1d(p, n, in, out, sign, flags);
}

void dfftw_plan_dft_3d_(plan_t *p, const int *nx, const int *ny, const int *nz, void *in,
                        void *out, const int *sign, const int *flags)
{
    a_plan_3d(p, nx, ny, nz, in, out, sign, flags);
}

void dfftw_plan_dft_r2c_3d_(plan_t *p, const int *nx, const int *ny, const int *nz, void *in,
                            void *out, const int *flags)
{
    a_plan_r2c_3d(p, nx, ny, nz, in, out, flags);
}

void dfftw_plan_dft_c2r_3d_(plan_t *p, const int *nx, const int *ny, const int *nz, void *in,
                            void *out, const int *flags)
{
    a_plan_c2r_3d(p, nx, ny, nz, in, out, flags);
}

void dfftw_plan_many_dft_(plan_t *p, const int *rank, const int *n, const int *howmany, void *in,
                          const int *inembed, const int *istride, const int *idist, void *out,
                          const int *onembed, const int *ostride, const int *odist,
                          const int *sign, const int *flags)
{
    a_plan_many(p, rank, n, howmany, in, inembed, istride, idist, out, onembed, ostride, odist,
                sign, flags);
}

void dfftw_plan_many_dft_r2c_(plan_t *p, const int *rank, const int *n, const int *howmany,
                              void *in, const int *inembed, const int *istride, const int *idist,
                              void *out, const int *onembed, const int *ostride,
                              const int *odist, const int *flags)
{
    a_plan_many_r2c(p, rank, n, howmany, in, inembed, istride, idist, out, onembed, ostride,
                    odist, flags);
}

void dfftw_plan_many_dft_c2r_(plan_t *p, const int *rank, const int *n, const int *howmany,
                              void *in, const int *inembed, const int *istride, const int *idist,
                              void *out, const int *onembed, const int *ostride,
                              const int *odist, const int *flags)
{
    a_plan_many_c2r(p, rank, n, howmany, in, inembed, istride, idist, out, onembed, ostride,
                    odist, flags);
}

void dfftw_execute_(const plan_t *p) { a_execute(p); }
void dfftw_execute_dft_(const plan_t *p, void *in, void *out) { a_execute_dft(p, in, out); }
void dfftw_execute_dft_r2c_(const plan_t *p, void *in, void *out) { a_execute_r2c(p, in, out); }
void dfftw_execute_dft_c2r_(const plan_t *p, void *in, void *out) { a_execute_c2r(p, in, out); }
void dfftw_destroy_plan_(const plan_t *p) { a_destroy(p); }
int fftw_alignment_of(double *p) { return a_alignment_of(p); }
