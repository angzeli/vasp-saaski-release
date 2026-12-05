/* v0.8d test of the tiny DGEMV fast path (#48), linked like VASP (libvmb.a ahead of
 * OpenBLAS). make test runs it with VMB_DGEMV_TINY=off, destride, kernel-strided and
 * kernel.
 *
 * Inputs are multiples of 2^-15 in [-1, 1), and alpha and beta are dyadic, so every
 * product and partial sum is exact in double: any correct DGEMV returns the same bits
 * whatever its summation order. Every case is compared with a plain reference loop:
 * - y is bit-identical;
 * - the elements between the strides of y, and a guard after its last element, are
 *   untouched, and A and x are unchanged;
 * - with beta zero, y is not read (it starts as NaN).
 * The cases cover both transposes, increments 1 and 2, sizes around the kernel's blocks
 * of 8, 4 and 1 columns and 4 rows, lda > m, the VASP shapes (324 x 9 and 324 x 25), and
 * calls the path must leave to the library (too large, other increments, alpha zero,
 * trans C). The dblas_route declaration must name the mode and count exactly the calls
 * the path served. */
#define _DARWIN_C_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void dgemv_(const char *, const int *, const int *, const double *, const double *,
            const int *, const double *, const int *, const double *, double *, const int *,
            size_t);
void vmb_dblas_route_write_json(FILE *out);

#define TINY_ELEMENTS 16384  /* as src/vmb_blas.c */
#define SENTINEL 0.123456789

static int failures, cases;
static unsigned long long expected_tiny;
static int mode;  /* 0 off, 1 destride, 2 kernel-strided, 3 kernel */

static unsigned state = 12345;
static double dyadic(void)  /* a multiple of 2^-15 in [-1, 1) */
{
    state = state * 1103515245u + 12345u;
    return (double)((int)((state >> 8) & 0xffff) - 32768) / 32768.0;
}

static int absi(int v) { return v < 0 ? -v : v; }

static void one_case(char trans, int m, int n, int lda, int incx, int incy, double alpha,
                     double beta)
{
    const int upper = trans & ~0x20, transposed = upper != 'N';
    const int lenx = transposed ? m : n, leny = transposed ? n : m;
    const int ax = absi(incx), ay = absi(incy);
    const size_t nx = (size_t)(lenx - 1) * ax + 1, ny = (size_t)(leny - 1) * ay + 1;
    double *a = malloc((size_t)lda * n * sizeof(double)), *a0 = malloc((size_t)lda * n * sizeof(double));
    double *x = malloc((nx + 1) * sizeof(double)), *x0 = malloc((nx + 1) * sizeof(double));
    double *y = malloc((ny + 1) * sizeof(double)), *want = malloc((ny + 1) * sizeof(double));
    for (size_t i = 0; i < (size_t)lda * n; i++)
        a[i] = a0[i] = dyadic();
    for (size_t i = 0; i <= nx; i++)
        x[i] = x0[i] = i % ax == 0 && i < nx ? dyadic() : SENTINEL;
    for (size_t i = 0; i <= ny; i++)
        y[i] = want[i] = i % ay == 0 && i < ny ? (beta == 0.0 ? NAN : dyadic()) : SENTINEL;
    /* Reference: BLAS runs a negative increment backwards from the far end. */
    for (int k = 0; k < leny; k++) {
        double sum = 0.0;
        for (int l = 0; l < lenx; l++) {
            const size_t xi = (size_t)(incx > 0 ? l : lenx - 1 - l) * ax;
            sum += (transposed ? a[(size_t)k * lda + l] : a[(size_t)l * lda + k]) * x[xi];
        }
        const size_t yi = (size_t)(incy > 0 ? k : leny - 1 - k) * ay;
        want[yi] = (beta == 0.0 ? 0.0 : beta * want[yi]) + alpha * sum;
    }
    dgemv_(&trans, &m, &n, &alpha, a, &lda, x, &incx, &beta, y, &incy, 1);
    cases++;
    const int ok = !memcmp(y, want, (ny + 1) * sizeof(double)) &&
                   !memcmp(x, x0, (nx + 1) * sizeof(double)) &&
                   !memcmp(a, a0, (size_t)lda * n * sizeof(double));
    if (!ok) {
        failures++;
        if (failures <= 10)
            printf("FAIL: trans %c m %d n %d lda %d incx %d incy %d alpha %g beta %g\n", trans, m,
                   n, lda, incx, incy, alpha, beta);
    }
    /* What the fast path must have served (the default route sends all of these to
       Accelerate: strided, or unit stride and at most 1 MiB). */
    const int eligible = (size_t)m * n <= TINY_ELEMENTS && (incx == 1 || incx == 2) &&
                         (incy == 1 || incy == 2) && (upper == 'N' || upper == 'T') && alpha != 0.0;
    const int strided = incx != 1 || incy != 1;
    if (eligible && mode && (strided || mode == 3))
        expected_tiny++;
    free(a), free(a0), free(x), free(x0), free(y), free(want);
}

int main(void)
{
    static const char *const names[] = {"off", "destride", "kernel-strided", "kernel"};
    const char *setting = getenv("VMB_DGEMV_TINY");
    if (!setting)
        setting = "off";
    for (mode = 0; mode < 4 && strcmp(setting, names[mode]); mode++)
        ;
    if (mode == 4) {
        printf("FAIL: unknown VMB_DGEMV_TINY=%s\n", setting);
        return 1;
    }
    static const int ms[] = {1, 2, 3, 4, 5, 7, 8, 9, 31, 324}, ns[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 16, 17, 25};
    static const double ab[][2] = {{1.0, 1.0}, {-0.5, 0.0}, {2.0, 0.75}, {1.0, 0.0}};
    for (int t = 0; t < 2; t++)
        for (size_t i = 0; i < sizeof ms / sizeof *ms; i++)
            for (size_t j = 0; j < sizeof ns / sizeof *ns; j++)
                for (int incx = 1; incx <= 2; incx++)
                    for (int incy = 1; incy <= 2; incy++)
                        for (size_t k = 0; k < sizeof ab / sizeof *ab; k++)
                            for (int pad = 0; pad <= 3; pad += 3)
                                one_case("NT"[t], ms[i], ns[j], ms[i] + pad, incx, incy, ab[k][0], ab[k][1]);
    /* Lower-case trans is served like upper case. */
    one_case('n', 324, 9, 324, 2, 2, 1.0, 1.0);
    one_case('t', 324, 25, 324, 2, 2, 1.0, 1.0);
    /* Left to the library: too large, other increments, alpha zero, trans C. */
    one_case('N', 200, 100, 200, 2, 2, 1.0, 1.0);
    one_case('T', 200, 100, 200, 1, 1, 1.0, 1.0);
    one_case('N', 324, 9, 324, 3, 1, 1.0, 1.0);
    one_case('T', 324, 9, 324, 2, -1, 1.0, 1.0);
    one_case('N', 324, 9, 324, -2, 2, 1.0, 1.0);
    one_case('N', 324, 9, 324, 2, 2, 0.0, 0.75);
    one_case('C', 324, 9, 324, 2, 2, 1.0, 1.0);

    char json[512], want[96];
    FILE *f = fmemopen(json, sizeof json, "w");
    vmb_dblas_route_write_json(f);
    fclose(f);
    printf("     dblas_route %s\n", json);
    snprintf(want, sizeof want, "\"tiny\": \"%s\", \"tiny_elements\": %d, \"dgemv_tiny_calls\": %llu}",
             names[mode], mode ? TINY_ELEMENTS : 0, expected_tiny);
    if (!strstr(json, want)) {
        failures++;
        printf("FAIL: dblas_route should end with %s\n", want);
    }
    printf("%s: %d failures in %d cases (VMB_DGEMV_TINY=%s, %llu served by the fast path)\n",
           failures ? "FAIL" : "PASS", failures, cases, names[mode], expected_tiny);
    return failures != 0;
}
