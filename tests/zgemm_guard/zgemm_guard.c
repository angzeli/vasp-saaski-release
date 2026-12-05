/* zgemm_guard: does a library's zgemm_ touch memory outside its operands? (#41)
 *
 * Each operand (A, B, C) is placed in its own mapping between two inaccessible guard
 * pages, with its last byte right before the trailing guard page (--align end) or its
 * first byte right after the leading one (--align start). Its size is what the BLAS
 * contract lets the routine touch (--extent exact: ld x (cols - 1) + rows elements) or
 * the whole array (--extent full: ld x cols). A read or write past an operand then
 * faults at once, wherever the allocator would have put it.
 *
 * Every case runs in a child process. A fault is reported with its address relative to
 * the operands, and the next case still runs.
 *
 *   zgemm_guard [--align end|start] [--extent exact|full] [--lib PATH] [-v] SHAPES.tsv
 *
 * SHAPES.tsv: one case per line, "transa transb m n k lda ldb ldc" (# starts a comment;
 * a leading dimension of 0 means the smallest the contract allows). alpha = beta = 1, as
 * VASP's ORTH1 calls. --lib names the library holding zgemm_ (default: Accelerate, the
 * symbol libvmb's shape route calls); e.g. an OpenBLAS dylib for comparison.
 *
 * Exit status: 0 when no case faulted, 1 when one did, 2 on a usage or setup error.
 *
 * build: cc -O2 -Wall -Wextra -o zgemm_guard zgemm_guard.c
 */
#include <ctype.h>
#include <dlfcn.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

typedef void (*zgemm_fn)(const char *, const char *, const int *, const int *, const int *,
                         const double *, const double *, const int *, const double *, const int *,
                         const double *, double *, const int *, size_t, size_t);

#define ACCELERATE "/System/Library/Frameworks/Accelerate.framework/Accelerate"

struct operand {
    const char *name;
    char *map, *data;      /* the mapping, and the operand inside it */
    size_t map_bytes, bytes;
};

static struct operand ops[3] = {{"A", 0, 0, 0, 0}, {"B", 0, 0, 0, 0}, {"C", 0, 0, 0, 0}};
static size_t page;
static int report_fd = 1;

/* Async-signal-safe output: text and signed decimal numbers. */
static void put(const char *s) { (void)!write(report_fd, s, strlen(s)); }
static void put_num(long long v)
{
    char buf[24];
    int i = sizeof buf;
    unsigned long long u = v < 0 ? -(unsigned long long)v : (unsigned long long)v;
    do
        buf[--i] = (char)('0' + u % 10);
    while (u /= 10);
    if (v < 0)
        buf[--i] = '-';
    (void)!write(report_fd, buf + i, sizeof buf - (size_t)i);
}

static void on_fault(int sig, siginfo_t *info, void *context)
{
    (void)context;
    const char *addr = (const char *)info->si_addr;
    put(sig == SIGBUS ? "FAULT SIGBUS" : "FAULT SIGSEGV");
    for (int i = 0; i < 3; i++) {
        const struct operand *o = &ops[i];
        if (addr >= o->map && addr < o->map + o->map_bytes) {
            put(" in "); put(o->name); put("'s mapping: ");
            if (addr >= o->data + o->bytes) {
                put_num((long long)(addr - (o->data + o->bytes))); put(" bytes past its end");
            } else if (addr < o->data) {
                put_num((long long)(o->data - addr)); put(" bytes before its start");
            } else {
                put("inside the operand");
            }
            put("\n");
            _exit(3);
        }
    }
    put(" outside the operands' mappings (the library's own memory)\n");
    _exit(4);
}

/* Map `bytes` between two guard pages; end-aligned or start-aligned. */
static void place(struct operand *o, size_t bytes, int at_end)
{
    size_t body = (bytes + page - 1) / page * page;
    if (!body)
        body = page;
    o->map_bytes = body + 2 * page;
    o->map = mmap(NULL, o->map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (o->map == MAP_FAILED) {
        perror("mmap");
        _exit(2);
    }
    if (mprotect(o->map, page, PROT_NONE) || mprotect(o->map + page + body, page, PROT_NONE)) {
        perror("mprotect");
        _exit(2);
    }
    o->bytes = bytes;
    o->data = at_end ? o->map + page + body - bytes : o->map + page;
}

static void fill(struct operand *o, uint64_t seed)
{
    double *x = (double *)o->data;
    size_t n = o->bytes / sizeof(double);
    for (size_t i = 0; i < n; i++) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        x[i] = (double)(int64_t)(seed >> 11) / 9007199254740992.0 - 0.5;
    }
}

static size_t extent(int ld, int cols, int rows, int full)
{
    if (cols <= 0 || rows <= 0)
        return 0;
    return 16 * (full ? (size_t)ld * (size_t)cols : (size_t)ld * (size_t)(cols - 1) + (size_t)rows);
}

static int transposed(char t) { return toupper((unsigned char)t) != 'N'; }

static void run_case(zgemm_fn zgemm, char ta, char tb, int m, int n, int k, int lda, int ldb, int ldc,
                     int at_end, int full)
{
    int rows_a = transposed(ta) ? k : m, cols_a = transposed(ta) ? m : k;
    int rows_b = transposed(tb) ? n : k, cols_b = transposed(tb) ? k : n;
    place(&ops[0], extent(lda, cols_a, rows_a, full), at_end);
    place(&ops[1], extent(ldb, cols_b, rows_b, full), at_end);
    place(&ops[2], extent(ldc, n, m, full), at_end);
    fill(&ops[0], 1);
    fill(&ops[1], 2);
    fill(&ops[2], 3);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    const double one[2] = {1.0, 0.0};
    zgemm(&ta, &tb, &m, &n, &k, one, (const double *)ops[0].data, &lda, (const double *)ops[1].data, &ldb,
          one, (double *)ops[2].data, &ldc, 1, 1);
    _exit(0);
}

int main(int argc, char **argv)
{
    int at_end = 1, full = 0, verbose = 0;
    const char *lib = ACCELERATE, *path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--align") && i + 1 < argc)
            at_end = strcmp(argv[++i], "start") != 0;
        else if (!strcmp(argv[i], "--extent") && i + 1 < argc)
            full = strcmp(argv[++i], "full") == 0;
        else if (!strcmp(argv[i], "--lib") && i + 1 < argc)
            lib = argv[++i];
        else if (!strcmp(argv[i], "-v"))
            verbose = 1;
        else if (argv[i][0] != '-' && !path)
            path = argv[i];
        else
            path = NULL, i = argc;
    }
    if (!path) {
        fprintf(stderr, "usage: zgemm_guard [--align end|start] [--extent exact|full] [--lib PATH] [-v] SHAPES.tsv\n");
        return 2;
    }
    page = (size_t)sysconf(_SC_PAGESIZE);
    void *handle = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    zgemm_fn zgemm = handle ? (zgemm_fn)dlsym(handle, "zgemm_") : NULL;
    if (!zgemm) {
        fprintf(stderr, "zgemm_guard: no zgemm_ in %s\n", lib);
        return 2;
    }
    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        return 2;
    }
    printf("# zgemm_guard: lib=%s align=%s extent=%s page=%zu VECLIB_MAXIMUM_THREADS=%s\n", lib,
           at_end ? "end" : "start", full ? "full" : "exact", page,
           getenv("VECLIB_MAXIMUM_THREADS") ? getenv("VECLIB_MAXIMUM_THREADS") : "unset");
    char line[256];
    int cases = 0, faults = 0, skipped = 0;
    while (fgets(line, sizeof line, f)) {
        char ta, tb;
        int m, n, k, lda, ldb, ldc;
        if (line[0] == '#' || sscanf(line, " %c %c %d %d %d %d %d %d", &ta, &tb, &m, &n, &k, &lda, &ldb, &ldc) != 8)
            continue;
        int min_a = transposed(ta) ? k : m, min_b = transposed(tb) ? n : k;
        if (lda <= 0) lda = min_a > 1 ? min_a : 1;
        if (ldb <= 0) ldb = min_b > 1 ? min_b : 1;
        if (ldc <= 0) ldc = m > 1 ? m : 1;
        if (m < 1 || n < 1 || k < 1 || lda < min_a || ldb < min_b || ldc < m) {
            skipped++;
            continue;
        }
        fflush(stdout);
        int fd[2];
        if (pipe(fd)) {
            perror("pipe");
            return 2;
        }
        pid_t pid = fork();
        if (pid < 0) {
            perror("fork");
            return 2;
        }
        if (pid == 0) {
            close(fd[0]);
            report_fd = fd[1];
            run_case(zgemm, ta, tb, m, n, k, lda, ldb, ldc, at_end, full);
        }
        close(fd[1]);
        char msg[200];
        ssize_t got = read(fd[0], msg, sizeof msg - 1);
        msg[got > 0 ? got : 0] = 0;
        close(fd[0]);
        int status = 0;
        waitpid(pid, &status, 0);
        cases++;
        int bad = !(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        faults += bad;
        if (bad || verbose) {
            printf("%c %c m=%d n=%d k=%d lda=%d ldb=%d ldc=%d: ", ta, tb, m, n, k, lda, ldb, ldc);
            if (!bad)
                printf("ok\n");
            else if (got > 0)
                printf("%s", msg);
            else if (WIFSIGNALED(status))
                printf("killed by signal %d\n", WTERMSIG(status));
            else
                printf("exit %d\n", WEXITSTATUS(status));
        }
    }
    fclose(f);
    printf("# %d cases, %d faulted, %d lines skipped as invalid\n", cases, faults, skipped);
    return faults ? 1 : 0;
}
