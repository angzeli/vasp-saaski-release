/* One call in each routing class (#38), for tests/test_routing_table.py. No MPI library:
 * run with the per-rank report route (VMB_REPORT_DIR) as a singleton, then read the
 * report's dblas_route, zgemm_route and routing_table sections.
 *   DGEMV strided (incx = incy = 2, 16 x 16); DGEMV unit stride, small (16 x 16, 2 KiB);
 *   DGEMV unit stride, large (512 x 512, 2 MiB); DGEMM 16 x 16 x 16;
 *   ZGEMM 32 x 32 x 64 (inside v0.7's rule) and 32 x 8 x 64 (n = 8: outside it). */
#include "vmb.h"

#include <stdio.h>
#include <stdlib.h>

void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, const double *x, const int *incx,
            const double *beta, double *y, const int *incy, size_t len_trans);
void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda, const double *b,
            const int *ldb, const double *beta, double *c, const int *ldc, size_t len_transa,
            size_t len_transb);

int main(void)
{
    enum { BIG = 512 };
    double *a = calloc((size_t)BIG * BIG, sizeof(double));
    double *x = calloc(2 * BIG, sizeof(double)), *y = calloc(2 * BIG, sizeof(double));
    double *z = calloc(2 * 32 * 64 * 3, sizeof(double));
    if (!a || !x || !y || !z)
        return 2;
    for (int i = 0; i < BIG * BIG; i++)
        a[i] = (double)(i % 7) - 3.0;
    for (int i = 0; i < 2 * BIG; i++)
        x[i] = (double)(i % 5) - 2.0;
    const double one = 1.0, zero = 0.0;
    int small = 16, big = BIG, unit = 1, two = 2;
    dgemv_("N", &small, &small, &one, a, &small, x, &two, &zero, y, &two, 1);   /* strided */
    dgemv_("N", &small, &small, &one, a, &small, x, &unit, &zero, y, &unit, 1); /* unit, small */
    dgemv_("N", &big, &big, &one, a, &big, x, &unit, &zero, y, &unit, 1);       /* unit, large */
    dgemm_("N", "N", &small, &small, &small, &one, a, &small, a, &small, &zero, x, &small, 1, 1);
    const double alpha[2] = {1, 0}, beta[2] = {0, 0};
    int m = 32, n = 32, k = 64, thin = 8;
    double *zb = z + 2 * 32 * 64, *zc = zb + 2 * 32 * 64;
    zgemm_("N", "N", &m, &n, &k, alpha, z, &m, zb, &k, beta, zc, &m, 1, 1);
    zgemm_("N", "N", &m, &thin, &k, alpha, z, &m, zb, &k, beta, zc, &m, 1, 1);
    printf("routing probe done\n");
    return 0;
}
