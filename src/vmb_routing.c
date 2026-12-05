/* Per-machine BLAS routing table (#38): vmb.routing_table.v1.
 *
 * The routing choices of v0.5-v0.8 (DGEMV and DGEMM on Accelerate, the DGEMV stride
 * route and its small-matrix boundary, the ZGEMM shape rule) were measured on one
 * machine. A table written by scripts/vmb_calibrate.py on the host that runs VASP
 * replaces them. It is a text file of four decisions, each exactly once:
 *
 *   vmb.routing_table.v1
 *   dgemv strided accelerate          # incx or incy other than 1: accelerate or openblas
 *   dgemv unit_max_bytes 1048576      # unit stride: matrices up to N bytes to Accelerate,
 *                                     #   larger ones to OpenBLAS; "all" sends every one
 *   dgemm accelerate                  # accelerate or openblas
 *   zgemm n>=24,m>=32,k>=56           # calls the CPU serves inside the rule to Accelerate,
 *                                     #   the rest to OpenBLAS; "off" sends all to OpenBLAS
 *   host M5 Pro, ...                  # optional, free text, not read
 *
 * A '#' starts a comment; blank lines are ignored. The table is VMB_ROUTING_TABLE=PATH,
 * or the build default ROUTING_TABLE_DEFAULT (the VASP runner strips VMB_* settings);
 * VMB_ROUTING_TABLE=off uses none. A missing or malformed table is not fatal: the
 * built-in rule (the build defaults, T's choices) stays, and the rank report records
 * why. A per-routine setting in the environment (VMB_DBLAS_LIBRARY, VMB_DGEMV_ROUTE,
 * VMB_DGEMV_SMALL_BYTES, VMB_DGEMM_LIBRARY, VMB_ZGEMM_ROUTE) still wins for its own
 * routine; the report lists the routines it overrode. */
#define _DARWIN_C_SOURCE
#include "vmb.h"
#include "vmb_internal.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef VMB_ROUTING_TABLE_DEFAULT
#define VMB_ROUTING_TABLE_DEFAULT ""  /* build-time default for VMB_ROUTING_TABLE: a path, or empty */
#endif
#define MAX_TABLE_BYTES 65536

static struct vmb_routing table;
static int parsed;
static char path_used[1024], sha_hex[2 * CC_SHA256_DIGEST_LENGTH + 1], reason[160];
static const char *status = "builtin";  /* builtin, loaded or fallback */

static void fall_back(const char *why, int line)
{
    if (line > 0)
        snprintf(reason, sizeof reason, "%s (line %d)", why, line);
    else
        snprintf(reason, sizeof reason, "%s", why);
    status = "fallback";
    memset(&table, 0, sizeof table);
}

/* "n>=A,m>=B,k>=C" with each value 0..1000000; 0 on success. */
static int parse_rule(const char *s, int *n, int *m, int *k)
{
    char extra;
    if (sscanf(s, "n>=%d,m>=%d,k>=%d%c", n, m, k, &extra) != 3)
        return -1;
    if (*n < 0 || *m < 0 || *k < 0 || *n > 1000000 || *m > 1000000 || *k > 1000000)
        return -1;
    char canonical[64];
    snprintf(canonical, sizeof canonical, "n>=%d,m>=%d,k>=%d", *n, *m, *k);
    return strcmp(canonical, s) == 0 ? 0 : -1;  /* no signs, spaces or leading zeros */
}

static int library(const char *s)
{
    return strcmp(s, "accelerate") == 0 ? 1 : strcmp(s, "openblas") == 0 ? 0 : -1;
}

#define FAIL(why, line) do { fall_back(why, line); return; } while (0)

static void parse(char *text)
{
    enum { STRIDED, UNIT, DGEMM, ZGEMM, NDECISIONS };
    int seen[NDECISIONS] = {0}, lineno = 0;
    char *rest = text, *line;
    while ((line = strsep(&rest, "\n")) != NULL) {
        lineno++;
        char *hash = strchr(line, '#');
        if (hash)
            *hash = 0;
        char *wsave = NULL, *first = strtok_r(line, " \t\r", &wsave);
        if (lineno == 1) {
            if (!first || strcmp(first, "vmb.routing_table.v1") != 0 || strtok_r(NULL, " \t\r", &wsave))
                FAIL("not a vmb.routing_table.v1 file", 0);
            continue;
        }
        if (!first || strcmp(first, "host") == 0)
            continue;  /* blank, or the host line: free text, not read */
        char *word[4] = {first, NULL, NULL, NULL};
        int nw = 1;
        for (char *w = strtok_r(NULL, " \t\r", &wsave); w; w = strtok_r(NULL, " \t\r", &wsave)) {
            if (nw == 4)
                FAIL("too many words", lineno);
            word[nw++] = w;
        }
        int which = -1;
        if (nw == 3 && strcmp(word[0], "dgemv") == 0 && strcmp(word[1], "strided") == 0) {
            which = STRIDED;
            if ((table.dgemv_strided_accelerate = library(word[2])) < 0)
                FAIL("dgemv strided: library must be accelerate or openblas", lineno);
        } else if (nw == 3 && strcmp(word[0], "dgemv") == 0 && strcmp(word[1], "unit_max_bytes") == 0) {
            which = UNIT;
            if (strcmp(word[2], "all") == 0) {
                table.dgemv_unit_max_bytes = SIZE_MAX;
            } else {
                char *end;
                errno = 0;
                unsigned long long v = strtoull(word[2], &end, 10);
                if (errno || *end || word[2][0] < '0' || word[2][0] > '9' ||
                    (word[2][0] == '0' && word[2][1]) || v >= SIZE_MAX)
                    FAIL("dgemv unit_max_bytes: a byte count or all", lineno);
                table.dgemv_unit_max_bytes = (size_t)v;
            }
        } else if (nw == 2 && strcmp(word[0], "dgemm") == 0) {
            which = DGEMM;
            if ((table.dgemm_accelerate = library(word[1])) < 0)
                FAIL("dgemm: library must be accelerate or openblas", lineno);
        } else if (nw == 2 && strcmp(word[0], "zgemm") == 0) {
            which = ZGEMM;
            if (strcmp(word[1], "off") == 0)
                table.zgemm_on = 0;
            else if (parse_rule(word[1], &table.zgemm_n, &table.zgemm_m, &table.zgemm_k) == 0)
                table.zgemm_on = 1;
            else
                FAIL("zgemm: off or n>=A,m>=B,k>=C", lineno);
        } else {
            FAIL("unknown line", lineno);
        }
        if (seen[which]++)
            FAIL("decision given twice", lineno);
    }
    for (int i = 0; i < NDECISIONS; i++)
        if (!seen[i])
            FAIL("a decision is missing (dgemv strided, dgemv unit_max_bytes, dgemm, zgemm)", 0);
    table.loaded = 1;
    status = "loaded";
}

const struct vmb_routing *vmb_routing(void)
{
    if (parsed)
        return &table;
    parsed = 1;  /* constructors run on one thread, before the program */
    const char *path = getenv("VMB_ROUTING_TABLE");
    if (!path)
        path = VMB_ROUTING_TABLE_DEFAULT;
    if (!path[0] || strcmp(path, "off") == 0)
        return &table;
    snprintf(path_used, sizeof path_used, "%s", path);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fall_back("cannot open the table", 0);
        return &table;
    }
    char *text = malloc(MAX_TABLE_BYTES + 1);
    size_t size = text ? fread(text, 1, MAX_TABLE_BYTES + 1, f) : 0;
    int err = !text || ferror(f);
    fclose(f);
    if (err || size > MAX_TABLE_BYTES) {
        fall_back(err ? "cannot read the table" : "table larger than 64 KiB", 0);
        free(text);
        return &table;
    }
    unsigned char md[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(text, (CC_LONG)size, md);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++)
        snprintf(sha_hex + 2 * i, 3, "%02x", md[i]);
    text[size] = 0;
    if (memchr(text, 0, size))
        fall_back("the table holds a NUL byte", 0);
    else
        parse(text);
    free(text);
    return &table;
}

/* Routines whose environment setting overrode the table, for the report. */
static const char *overridden[5];
static int n_overridden;

void vmb_routing_overridden(const char *routine)
{
    for (int i = 0; i < n_overridden; i++)
        if (strcmp(overridden[i], routine) == 0)
            return;
    if (n_overridden < 5)
        overridden[n_overridden++] = routine;
}

void vmb_routing_write_json(FILE *out)
{
    vmb_routing();
    fprintf(out, "{\"status\": \"%s\", \"path\": ", status);
    vmb_json_string(out, path_used[0] ? path_used : NULL);
    fprintf(out, ", \"sha256\": ");
    vmb_json_string(out, sha_hex[0] ? sha_hex : NULL);
    fprintf(out, ", \"reason\": ");
    vmb_json_string(out, reason[0] ? reason : NULL);
    fprintf(out, ", \"overridden\": [");
    for (int i = 0; i < n_overridden; i++)
        fprintf(out, "%s\"%s\"", i ? ", " : "", overridden[i]);
    fprintf(out, "]}");
}
