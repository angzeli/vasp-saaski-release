/* v0.6 standalone FFTW benchmark on observed VASP transform shapes (no VASP).
 *
 *   fftw_replay replay SHAPES.tsv --lib PATH/libfftw3.dylib [--reps R] [--calls N]
 *                      --output NEW.tsv [--dump PREFIX] [--flags estimate|measure|patient]
 *                      [--wisdom-in FILE] [--wisdom-out FILE] [--start-at EPOCH_S]
 *                      [--arrays K] [--cold] [--fixed]
 *   fftw_replay compare A.bin B.bin
 *
 * replay loads the given libfftw3 and, for each shape, repeats what VASP does
 * per transform: plan with FFTW_ESTIMATE, execute once, destroy. It times the
 * planning and the execution of N such calls, R times, and reports per-call
 * medians and quartiles. The input is restored before each execute (not timed),
 * so in-place transforms see the same data every time. One thread.
 *
 * With --flags (v0.7), each shape is instead planned once, as the backend's plan
 * cache does: on a scratch array of the same size and alignment (MEASURE and
 * PATIENT overwrite the arrays they plan on), then executed on the real array
 * through FFTW's new-array interface. plan_us is then that one planning time.
 * --wisdom-in imports FFTW wisdom first; the wisdom column records whether the
 * plan came from it (FFTW_WISDOM_ONLY succeeded: 1) or was planned afresh (0),
 * and is -1 without wisdom. --wisdom-out exports the wisdom after the last shape.
 * --start-at waits until that wall-clock time, so several replicas start together.
 * --arrays K (v0.8b) rotates the timed calls through K arrays of the shape, so each
 * call works on a different address, as VASP's transforms may. The input is still
 * restored just before each execute, so it is warm in cache. With --cold it is
 * restored just after instead (not timed), so each execute reads an array last
 * written K calls earlier: with K arrays larger than the caches, from memory.
 * --fixed (with --flags) keeps the plan on its own array and, per call, copies the
 * caller's array in, executes the plan there and copies the result back, all timed:
 * a candidate for the backend's plan cache, which today runs the plan on the caller's
 * array through the new-array interface.
 *
 * Accuracy: each complex transform's result is checked against an independent
 * separable DFT computed here (relative max error, reported per shape). With
 * --dump, the first result of every shape is written to PREFIX.ID.bin; compare
 * prints the relative max difference of two dumps, for cross-library agreement
 * (this covers the real-to-complex shapes, which have no reference here).
 *
 * SHAPES.tsv: id kind rank n0 n1 n2 howmany istride idist ostride odist sign weight
 * kind dft_3d|many_dft|many_dft_r2c|many_dft_c2r|dft_r2c_3d|dft_c2r_3d; n0..n2 as
 * VASP passed them to the Fortran interface (Fortran order: reversed here into
 * FFTW's C order); weight is VASP's execute time for the shape (any unit), used by
 * the analysis. dft_r2c_3d and dft_c2r_3d (v0.8, #40) are vasp_gam's 3D transforms,
 * in place on the padded real grid as FFTBRC_PLAN plans them (rank 3; the stride,
 * dist and sign columns are ignored). */
#define _DARWIN_C_SOURCE
#include <complex.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define FFTW_MEASURE 0U
#define FFTW_PATIENT (1U << 5)
#define FFTW_ESTIMATE (1U << 6)
#define FFTW_WISDOM_ONLY (1U << 21)
typedef void *plan_t;
typedef plan_t (*many_dft_fn)(int, const int *, int, double complex *, const int *, int, int,
                              double complex *, const int *, int, int, int, unsigned);
typedef plan_t (*many_r2c_fn)(int, const int *, int, double *, const int *, int, int,
                              double complex *, const int *, int, int, unsigned);
typedef plan_t (*many_c2r_fn)(int, const int *, int, double complex *, const int *, int, int,
                              double *, const int *, int, int, unsigned);
typedef plan_t (*r2c_3d_fn)(int, int, int, double *, double complex *, unsigned);
typedef plan_t (*c2r_3d_fn)(int, int, int, double complex *, double *, unsigned);
static r2c_3d_fn plan_r2c_3d;
static c2r_3d_fn plan_c2r_3d;
static many_dft_fn plan_many_dft;
static many_r2c_fn plan_many_r2c;
static many_c2r_fn plan_many_c2r;
static void (*execute)(plan_t);
static void (*destroy)(plan_t);
static void (*execute_dft)(plan_t, double complex *, double complex *);
static void (*execute_r2c)(plan_t, double *, double complex *);
static void (*execute_c2r)(plan_t, double complex *, double *);
static int (*import_wisdom)(const char *);
static int (*export_wisdom)(const char *);

struct shape {
    char id[32], kind[16];
    int rank, n[3], howmany, istride, idist, ostride, odist, sign;
    double weight;
};

__attribute__((noreturn)) static void die(const char *msg)
{
    fprintf(stderr, "fftw_replay: %s\n", msg);
    exit(2);
}

static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static void *need(void *h, const char *name)
{
    void *p = dlsym(h, name);
    if (!p)
        die(name);
    return p;
}

static void load(const char *path)
{
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h)
        die("cannot load --lib");
    plan_many_dft = (many_dft_fn)need(h, "fftw_plan_many_dft");
    plan_many_r2c = (many_r2c_fn)need(h, "fftw_plan_many_dft_r2c");
    plan_many_c2r = (many_c2r_fn)need(h, "fftw_plan_many_dft_c2r");
    *(void **)&execute = need(h, "fftw_execute");
    *(void **)&destroy = need(h, "fftw_destroy_plan");
    /* Needed only by --flags and the wisdom options; checked there. */
    *(void **)&plan_r2c_3d = dlsym(h, "fftw_plan_dft_r2c_3d");  /* checked where used */
    *(void **)&plan_c2r_3d = dlsym(h, "fftw_plan_dft_c2r_3d");
    *(void **)&execute_dft = dlsym(h, "fftw_execute_dft");
    *(void **)&execute_r2c = dlsym(h, "fftw_execute_dft_r2c");
    *(void **)&execute_c2r = dlsym(h, "fftw_execute_dft_c2r");
    *(void **)&import_wisdom = dlsym(h, "fftw_import_wisdom_from_filename");
    *(void **)&export_wisdom = dlsym(h, "fftw_export_wisdom_to_filename");
}

static void wait_until(double start_at)
{
    if (start_at <= 0)
        return;
    for (;;) {
        struct timeval tv;
        gettimeofday(&tv, NULL);
        double left = start_at - (tv.tv_sec + tv.tv_usec * 1e-6);
        if (left <= 0)
            return;
        usleep(left > 0.01 ? 5000 : 100);
    }
}

static int read_shapes(const char *path, struct shape **out)
{
    FILE *f = fopen(path, "r");
    if (!f)
        die("cannot read SHAPES.tsv");
    int cap = 64, n = 0;
    struct shape *s = malloc(cap * sizeof *s);
    char line[512];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n' || !strncmp(line, "id\t", 3))
            continue;
        if (n == cap)
            s = realloc(s, (cap *= 2) * sizeof *s);
        struct shape *x = &s[n];
        if (sscanf(line, "%31s %15s %d %d %d %d %d %d %d %d %d %d %lf", x->id, x->kind, &x->rank,
                   &x->n[0], &x->n[1], &x->n[2], &x->howmany, &x->istride, &x->idist,
                   &x->ostride, &x->odist, &x->sign, &x->weight) != 13 || x->rank < 1 || x->rank > 3)
            die("malformed shape line");
        n++;
    }
    fclose(f);
    *out = s;
    return n;
}

/* Transform length in FFTW's C order, and the buffer size (in doubles) covering
   input and output of an in-place transform. */
static void c_dims(const struct shape *s, int *d)
{
    for (int i = 0; i < s->rank; i++)
        d[i] = s->n[s->rank - 1 - i];
}

static long points(const struct shape *s)
{
    long p = 1;
    for (int i = 0; i < s->rank; i++)
        p *= s->n[i];
    return p;
}

static size_t buffer_doubles(const struct shape *s)
{
    long p = points(s), last = s->n[0];  /* the contiguous (C-last) dimension */
    long span = p / last;
    if (!strcmp(s->kind, "dft_3d"))
        return 2 * (size_t)p;
    if (!strcmp(s->kind, "dft_r2c_3d") || !strcmp(s->kind, "dft_c2r_3d"))
        return 2 * (size_t)span * (last / 2 + 1);  /* padded real = complex half grid */
    if (!strcmp(s->kind, "many_dft")) {
        long in = (long)(s->howmany - 1) * s->idist + (p - 1) * s->istride + 1;
        long out = (long)(s->howmany - 1) * s->odist + (p - 1) * s->ostride + 1;
        return 2 * (size_t)(in > out ? in : out);
    }
    /* r2c: real input in units of doubles, complex output in units of complex. */
    long half = span * (last / 2 + 1);
    long r = (long)(s->howmany - 1) * (strcmp(s->kind, "many_dft_r2c") ? s->odist : s->idist)
             + (p - 1) + 1;
    long c = (long)(s->howmany - 1) * (strcmp(s->kind, "many_dft_r2c") ? s->idist : s->odist)
             + (half - 1) + 1;
    return (size_t)(r > 2 * c ? r : 2 * c);
}

static plan_t make_plan(const struct shape *s, double *buf, unsigned flags)
{
    int d[3];
    c_dims(s, d);
    if (!strcmp(s->kind, "dft_3d"))
        return plan_many_dft(s->rank, d, 1, (double complex *)buf, NULL, 1, 0,
                             (double complex *)buf, NULL, 1, 0, s->sign, flags);
    if (!strcmp(s->kind, "many_dft"))
        return plan_many_dft(s->rank, d, s->howmany, (double complex *)buf, NULL, s->istride,
                             s->idist, (double complex *)buf, NULL, s->ostride, s->odist,
                             s->sign, flags);
    if (!strcmp(s->kind, "many_dft_r2c"))
        return plan_many_r2c(s->rank, d, s->howmany, buf, NULL, s->istride, s->idist,
                             (double complex *)buf, NULL, s->ostride, s->odist, flags);
    if (!strcmp(s->kind, "many_dft_c2r"))
        return plan_many_c2r(s->rank, d, s->howmany, (double complex *)buf, NULL, s->istride,
                             s->idist, buf, NULL, s->ostride, s->odist, flags);
    if (!strcmp(s->kind, "dft_r2c_3d") || !strcmp(s->kind, "dft_c2r_3d")) {
        if (s->rank != 3 || !plan_r2c_3d || !plan_c2r_3d)
            die("dft_r2c_3d/dft_c2r_3d need rank 3 and fftw_plan_dft_r2c_3d/c2r_3d");
        return s->kind[4] == 'r' ? plan_r2c_3d(d[0], d[1], d[2], buf, (double complex *)buf, flags)
                                 : plan_c2r_3d(d[0], d[1], d[2], (double complex *)buf, buf, flags);
    }
    die("unknown kind");
}

/* Execute a reused plan on buf (in place), through the new-array interface. */
static void execute_on(const struct shape *s, plan_t p, double *buf)
{
    if (!strcmp(s->kind, "many_dft_r2c") || !strcmp(s->kind, "dft_r2c_3d"))
        execute_r2c(p, buf, (double complex *)buf);
    else if (!strcmp(s->kind, "many_dft_c2r") || !strcmp(s->kind, "dft_c2r_3d"))
        execute_c2r(p, (double complex *)buf, buf);
    else
        execute_dft(p, (double complex *)buf, (double complex *)buf);
}

/* Independent reference for complex transforms: a direct DFT along each
   dimension in turn (separable), with exact-angle twiddles. */
static void dft_axis(double complex *x, long count, long len, long stride, long dist,
                     long inner, long inner_stride, int sign)
{
    double complex *w = malloc(len * sizeof *w), *t = malloc(len * sizeof *t);
    for (long k = 0; k < len; k++)
        w[k] = cexp(sign * 2 * M_PI * I * (double)k / (double)len);
    for (long b = 0; b < count; b++)
        for (long q = 0; q < inner; q++) {
            double complex *v = x + b * dist + q * inner_stride;
            for (long k = 0; k < len; k++) {
                double complex acc = 0;
                for (long j = 0; j < len; j++)
                    acc += v[j * stride] * w[(j * k) % len];
                t[k] = acc;
            }
            for (long k = 0; k < len; k++)
                v[k * stride] = t[k];
        }
    free(w);
    free(t);
}

static void reference(const struct shape *s, double complex *x)
{
    int d[3];
    c_dims(s, d);
    if (!strcmp(s->kind, "dft_3d")) {  /* C order d0 x d1 x d2, d2 contiguous */
        dft_axis(x, d[0] * d[1], d[2], 1, d[2], 1, 0, s->sign);
        dft_axis(x, d[0], d[1], d[2], (long)d[1] * d[2], d[2], 1, s->sign);
        dft_axis(x, 1, d[0], (long)d[1] * d[2], 0, (long)d[1] * d[2], 1, s->sign);
    } else {  /* rank-1 many_dft */
        dft_axis(x, s->howmany, d[0], s->istride, s->idist, 1, 0, s->sign);
    }
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double relmax(const double *a, const double *b, size_t n)
{
    double num = 0, den = 0;
    for (size_t i = 0; i < n; i++) {
        double e = fabs(a[i] - b[i]), m = fabs(b[i]);
        if (e > num) num = e;
        if (m > den) den = m;
    }
    return den > 0 ? num / den : num;
}

/* reuse: plan once with these flags (the plan cache's way); otherwise plan per call. */
static void replay(const struct shape *s, int reps, int calls, FILE *out, const char *dump,
                   int reuse, unsigned flags, int have_wisdom, int arrays, int cold, int fixed)
{
    size_t nd = buffer_doubles(s), bytes = ((nd * sizeof(double) + 63) / 64) * 64;
    double **bufs = malloc(arrays * sizeof *bufs);
    for (int k = 0; k < arrays; k++)
        if (!(bufs[k] = aligned_alloc(64, bytes)))
            die("out of memory for --arrays");
    double *buf = bufs[0];
    double *pristine = malloc(nd * sizeof(double));
    for (size_t i = 0; i < nd; i++)  /* deterministic, O(1) values */
        pristine[i] = sin(0.37 * (double)i) + 0.25 * cos(1.3 * (double)(i % 97));
    double *tp = malloc(reps * sizeof(double)), *te = malloc(reps * sizeof(double));
    plan_t p = NULL;
    int wisdom = -1;
    double reuse_plan_us = NAN, *own = NULL;

    if (reuse) {
        double *scratch = aligned_alloc(64, bytes);
        memcpy(scratch, pristine, nd * sizeof(double));
        uint64_t t0 = now_ns();
        if (have_wisdom) {
            p = make_plan(s, scratch, flags | FFTW_WISDOM_ONLY);
            wisdom = p != NULL;
        }
        if (!p)
            p = make_plan(s, scratch, flags);
        reuse_plan_us = (now_ns() - t0) / 1e3;
        if (fixed)
            own = scratch;  /* the plan's own array */
        else
            free(scratch);
    }

    /* First call: result for the accuracy check and the dump. */
    memcpy(buf, pristine, nd * sizeof(double));
    if (!reuse)
        p = make_plan(s, buf, FFTW_ESTIMATE);
    if (!p)
        die("FFTW returned no plan");
    memcpy(buf, pristine, nd * sizeof(double));
    if (own) {  /* as the timed calls do, so the dump checks this path */
        memcpy(own, buf, nd * sizeof(double));
        execute(p);
        memcpy(buf, own, nd * sizeof(double));
    } else if (reuse) {
        execute_on(s, p, buf);
    } else {
        execute(p);
        destroy(p);
    }
    double err = NAN;
    if (!strcmp(s->kind, "dft_3d") || (!strcmp(s->kind, "many_dft") && s->rank == 1)) {
        double *ref = malloc(nd * sizeof(double));
        memcpy(ref, pristine, nd * sizeof(double));
        reference(s, (double complex *)ref);
        err = relmax(buf, ref, nd);
        free(ref);
    }
    if (dump) {
        char path[512];
        snprintf(path, sizeof path, "%s.%s.bin", dump, s->id);
        FILE *f = fopen(path, "wbx");
        if (!f || fwrite(buf, sizeof(double), nd, f) != nd || fclose(f))
            die("cannot write dump");
    }

    if (cold)
        for (int k = 0; k < arrays; k++)
            memcpy(bufs[k], pristine, nd * sizeof(double));
    long call = 0;
    for (int r = 0; r < reps; r++) {
        uint64_t plan_ns = 0, exec_ns = 0;
        for (int c = 0; c < calls; c++) {
            double *b = bufs[call++ % arrays];
            if (!cold)
                memcpy(b, pristine, nd * sizeof(double));
            uint64_t t0 = now_ns();
            if (!reuse)
                p = make_plan(s, b, FFTW_ESTIMATE);
            uint64_t t1 = now_ns();
            if (own) {
                memcpy(own, b, nd * sizeof(double));
                execute(p);
                memcpy(b, own, nd * sizeof(double));
            } else if (reuse) {
                execute_on(s, p, b);
            } else {
                execute(p);
            }
            uint64_t t2 = now_ns();
            if (!reuse)
                destroy(p);
            if (cold)
                memcpy(b, pristine, nd * sizeof(double));
            plan_ns += t1 - t0;
            exec_ns += t2 - t1;
        }
        tp[r] = plan_ns / 1e3 / calls;
        te[r] = exec_ns / 1e3 / calls;
    }
    if (reuse)
        destroy(p);
    free(own);
    qsort(tp, reps, sizeof(double), cmp_double);
    qsort(te, reps, sizeof(double), cmp_double);
    fprintf(out, "%s\t%s\t%d\t%d\t%d\t%d\t%d\t%.6g\t%.3f\t%.3f\t%.3f\t%.3f\t%.3e\t%d\n", s->id,
            s->kind, s->n[0], s->n[1], s->n[2], s->howmany, s->sign, s->weight,
            reuse ? reuse_plan_us : tp[reps / 2], te[reps / 4], te[reps / 2], te[3 * reps / 4], err,
            wisdom);
    fflush(out);
    for (int k = 0; k < arrays; k++)
        free(bufs[k]);
    free(bufs);
    free(pristine);
    free(tp);
    free(te);
}

static double *read_all(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f || fseek(f, 0, SEEK_END))
        die("cannot read dump");
    long bytes = ftell(f);
    rewind(f);
    double *x = malloc(bytes);
    *n = bytes / sizeof(double);
    if (fread(x, sizeof(double), *n, f) != *n)
        die("short dump");
    fclose(f);
    return x;
}

int main(int argc, char **argv)
{
    if (argc == 4 && !strcmp(argv[1], "compare")) {
        size_t na, nb;
        double *a = read_all(argv[2], &na), *b = read_all(argv[3], &nb);
        if (na != nb)
            die("dumps differ in size");
        printf("%.3e\n", relmax(a, b, na));
        return 0;
    }
    if (argc < 3 || strcmp(argv[1], "replay"))
        die("usage: fftw_replay replay SHAPES.tsv --lib PATH --output NEW.tsv [options] | compare A B");
    const char *lib = NULL, *output = NULL, *dump = NULL, *flag_name = NULL;
    const char *wisdom_in = NULL, *wisdom_out = NULL;
    int reps = 11, calls = 200, arrays = 1, cold = 0, fixed = 0;
    double start_at = 0;
    for (int i = 3; i < argc; i += 2) {
        if (!strcmp(argv[i], "--cold") || !strcmp(argv[i], "--fixed")) {  /* no value */
            *(argv[i][2] == 'c' ? &cold : &fixed) = 1;
            i--;
            continue;
        }
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v)
            die("option without a value");
        if (!strcmp(argv[i], "--lib")) lib = v;
        else if (!strcmp(argv[i], "--output")) output = v;
        else if (!strcmp(argv[i], "--dump")) dump = v;
        else if (!strcmp(argv[i], "--reps")) reps = atoi(v);
        else if (!strcmp(argv[i], "--calls")) calls = atoi(v);
        else if (!strcmp(argv[i], "--flags")) flag_name = v;
        else if (!strcmp(argv[i], "--wisdom-in")) wisdom_in = v;
        else if (!strcmp(argv[i], "--wisdom-out")) wisdom_out = v;
        else if (!strcmp(argv[i], "--start-at")) start_at = atof(v);
        else if (!strcmp(argv[i], "--arrays")) arrays = atoi(v);
        else die("unknown option");
    }
    if (!lib || !output || reps < 3 || calls < 1 || arrays < 1)
        die("--lib and --output are required; --reps >= 3, --calls >= 1, --arrays >= 1");
    unsigned flags = FFTW_ESTIMATE;
    int reuse = flag_name != NULL;
    if (!flag_name || !strcmp(flag_name, "estimate")) flags = FFTW_ESTIMATE;
    else if (!strcmp(flag_name, "measure")) flags = FFTW_MEASURE;
    else if (!strcmp(flag_name, "patient")) flags = FFTW_PATIENT;
    else die("--flags must be estimate, measure or patient");
    if ((wisdom_in || wisdom_out) && !reuse)
        die("--wisdom-in and --wisdom-out need --flags");
    if (fixed && !reuse)
        die("--fixed needs --flags");
    load(lib);
    if (reuse && (!execute_dft || !execute_r2c || !execute_c2r))
        die("--flags needs FFTW's new-array execute functions");
    if ((wisdom_in && !import_wisdom) || (wisdom_out && !export_wisdom))
        die("this library has no wisdom file functions");
    if (wisdom_in && !import_wisdom(wisdom_in))
        die("cannot import --wisdom-in");
    struct shape *s;
    int ns = read_shapes(argv[2], &s);
    FILE *out = fopen(output, "wx");
    if (!out)
        die("cannot create --output (it must not exist)");
    fprintf(out, "# lib=%s reps=%d calls=%d mode=%s wisdom_in=%s arrays=%d cold=%d fixed=%d\n", lib,
            reps, calls, reuse ? flag_name : "per-call-estimate", wisdom_in ? wisdom_in : "-", arrays,
            cold, fixed);
    fprintf(out, "id\tkind\tn0\tn1\tn2\thowmany\tsign\tweight\tplan_us\texec_q1_us\texec_us"
                 "\texec_q3_us\tref_relmax\twisdom\n");
    wait_until(start_at);
    for (int i = 0; i < ns; i++)
        replay(&s[i], reps, calls, out, dump, reuse, flags, wisdom_in != NULL, arrays, cold, fixed);
    fclose(out);
    if (wisdom_out && !export_wisdom(wisdom_out))
        die("cannot write --wisdom-out");
    return 0;
}
