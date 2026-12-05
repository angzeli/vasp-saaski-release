/* A zgemm_ that faults on a store, as #41's crash did inside Accelerate. Loaded through
 * VMB_TEST_ROUTE_LIBRARY by tests/test_rank_reports.py, so the crash record is checked
 * for a fault inside a routed call. Never used outside the tests. */
#include <stddef.h>

void zgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda, const double *b,
            const int *ldb, const double *beta, double *c, const int *ldc, size_t l1, size_t l2)
{
    (void)ta, (void)tb, (void)m, (void)n, (void)k, (void)alpha, (void)a, (void)lda;
    (void)b, (void)ldb, (void)beta, (void)c, (void)ldc, (void)l1, (void)l2;
    *(volatile double *)16 = 0.0;
}
