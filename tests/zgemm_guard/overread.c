/* Self-check for zgemm_guard: a zgemm_ that reads one element past A, B or C (OVER=A|B|C),
 * or one element before A (OVER=a). It must be caught and attributed. */
#include <stdlib.h>
#include <stddef.h>
#include <ctype.h>
void zgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k, const double *alpha,
            const double *a, const int *lda, const double *b, const int *ldb, const double *beta, double *c,
            const int *ldc, size_t l1, size_t l2)
{
    (void)alpha; (void)beta; (void)l1; (void)l2;
    int at = toupper((unsigned char)*ta) != 'N', bt = toupper((unsigned char)*tb) != 'N';
    size_t ea = (size_t)*lda * (size_t)((at ? *m : *k) - 1) + (size_t)(at ? *k : *m);
    size_t eb = (size_t)*ldb * (size_t)((bt ? *k : *n) - 1) + (size_t)(bt ? *n : *k);
    size_t ec = (size_t)*ldc * (size_t)(*n - 1) + (size_t)*m;
    const char *which = getenv("OVER");
    volatile double x = 0;
    if (!which || *which == 'A') x = a[2 * ea];
    else if (*which == 'B') x = b[2 * eb];
    else if (*which == 'C') x = c[2 * ec];
    else if (*which == 'a') x = a[-1];
    (void)x;
}
