#!/bin/bash
# #41's regression test: does Accelerate's zgemm_ touch memory outside its operands, or
# outside its own malloc'ed buffers, on this host? Needs only cc. Run as `make test-zgemm-guard`.
#
#   tests/zgemm_guard/run_guard.sh            about 4 minutes and 2 GB at its peak
#   LIGHT=1 tests/zgemm_guard/run_guard.sh    skips slab-large-k (the 64 cases with k near
#                                             66,000): the peak is then about 110 MB
#   OUT=DIR                                   where the binaries and the log go
#                                             (default: build/zgemm-guard)
#
# 1. a self-check: a deliberate one-element over-read past A, B and C must be caught and
#    attributed;
# 2. operand guards: every operand between inaccessible pages, end- and start-aligned;
# 3. Guard Malloc (libgmalloc): every malloc'ed block of the library against a guard page,
#    with and without MALLOC_STRICT_SIZE (the latter catches over-reads under 16 bytes).
# Shapes: series-routed.tsv and series-all.tsv (the ZGEMM calls of the v0.8 series'
# vasp_std runs, from their telemetry) and slab-*.tsv (ORTH1's C,N calls for a 320-atom
# slab: n = 32, m = 32 ... 1692, k from 56 to 66,015). One thread, as VASP's ranks run
# Accelerate.
# What it cannot catch: #41's fault was a store into Accelerate's own buffer that libmalloc
# had handed back partly unmapped, under memory pressure. Guard Malloc replaces libmalloc,
# and each case runs in a fresh process, so that path is not exercised (#41, 23 Nov 2026).
#
# Exit status: 0 when the self-check passes and no case faults, 1 otherwise, 2 on a build error.
src=$(cd "$(dirname "$0")" && pwd) || exit 2
out=${OUT:-$src/../../build/zgemm-guard}
mkdir -p "$out" && out=$(cd "$out" && pwd) || exit 2
export VECLIB_MAXIMUM_THREADS=1
log=$out/result-$(hostname -s).log
LARGE="slab-large-k"
[ "${LIGHT:-0}" = 1 ] && LARGE=""
cc -O2 -Wall -Wextra -o "$out/zgemm_guard" "$src/zgemm_guard.c" || exit 2
cc -O1 -dynamiclib -o "$out/liboverread.dylib" "$src/overread.c" || exit 2
g=$out/zgemm_guard
{
    echo "host: $(sysctl -n machdep.cpu.brand_string), macOS $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
    echo "libBLAS: $(dyld_info -uuid /System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/libBLAS.dylib 2>/dev/null | tail -1 | tr -d ' ')"
    echo "SME: $(sysctl -n hw.optional.arm.FEAT_SME 2>/dev/null), SME2: $(sysctl -n hw.optional.arm.FEAT_SME2 2>/dev/null)"
    echo "start $(date -u +%FT%TZ)$([ -z "$LARGE" ] && echo ' (light pass: slab-large-k skipped)')"
    echo "== self-check (each line must report a fault past the named operand)"
    for w in A B C; do
        OVER=$w "$g" --lib "$out/liboverread.dylib" "$src/one.tsv" | grep -v '^#'
    done
    for set in series-routed series-all slab-small-k; do
        for align in end start; do
            for extent in exact full; do
                echo "== operand guards: $set align=$align extent=$extent"
                "$g" --align $align --extent $extent "$src/$set.tsv" | grep -v '^# zgemm_guard'
            done
        done
    done
    for set in slab-mid-k $LARGE; do
        for align in end start; do
            echo "== operand guards: $set align=$align extent=exact"
            "$g" --align $align --extent exact "$src/$set.tsv" | grep -v '^# zgemm_guard'
        done
    done
    for strict in 0 1; do
        for set in series-routed slab-small-k slab-mid-k $LARGE; do
            echo "== Guard Malloc (strict size $strict): $set"
            if [ $strict = 1 ]; then export MALLOC_STRICT_SIZE=1; else unset MALLOC_STRICT_SIZE; fi
            DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib "$g" --align end --extent exact "$src/$set.tsv" 2>&1 \
                | grep -E 'FAULT|killed|exit [0-9]|^# [0-9]+ cases'
        done
    done
    unset MALLOC_STRICT_SIZE
    echo "done $(date -u +%FT%TZ)"
} > "$log" 2>&1
grep -E '^host|^libBLAS|^SME' "$log"
self=$(grep -cE "FAULT .* in [ABC]'s mapping: 0 bytes past its end" "$log")
totals=$(awk '/^# [0-9]+ cases/ { c += $2; x += $4 } END { printf "%d %d", c, x }' "$log")
cases=${totals% *} faulted=${totals#* }
echo "self-check: $self of 3 over-reads caught; $cases cases, $faulted faulted"
grep -E 'FAULT|killed' "$log" | grep -v 'mapping: 0 bytes past its end' | head -20
echo "full log: $log"
[ "$self" = 3 ] && [ "$cases" -gt 0 ] && [ "$faulted" = 0 ]
