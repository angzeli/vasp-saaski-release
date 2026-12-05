# Serial build of libvmb.a and its standalone tests. Run with -j1.
.NOTPARALLEL:

# Toolchain versions follow the VASP port's convention (PORT_* keys). Defaults
# are the original M3 Max port; `make PORT_ROOT=/path/to/port` reads that
# checkout's config/toolchain-defaults.txt plus its host-local
# private/toolchain.env through the port's own scripts/toolchain.py.
PORT_GCC_VERSION      ?= 16.1.0
PORT_OPENBLAS_VERSION ?= 0.3.34
PORT_FFTW_VERSION     ?= 3.3.11
ifdef PORT_ROOT
PORT_TOOLCHAIN := $(shell /usr/bin/python3 -I -B $(PORT_ROOT)/scripts/toolchain.py)
ifeq ($(PORT_TOOLCHAIN),)
$(error cannot read the toolchain of PORT_ROOT=$(PORT_ROOT))
endif
PORT_GCC_VERSION      := $(patsubst PORT_GCC_VERSION=%,%,$(filter PORT_GCC_VERSION=%,$(PORT_TOOLCHAIN)))
PORT_OPENBLAS_VERSION := $(patsubst PORT_OPENBLAS_VERSION=%,%,$(filter PORT_OPENBLAS_VERSION=%,$(PORT_TOOLCHAIN)))
PORT_FFTW_VERSION     := $(patsubst PORT_FFTW_VERSION=%,%,$(filter PORT_FFTW_VERSION=%,$(PORT_TOOLCHAIN)))
endif

CC       = clang
FC       = /opt/homebrew/Cellar/gcc/$(PORT_GCC_VERSION)/bin/gfortran
OPENBLAS = /opt/homebrew/Cellar/openblas/$(PORT_OPENBLAS_VERSION)
FFTW     = /opt/homebrew/Cellar/fftw/$(PORT_FFTW_VERSION)
BUILD    = build

# Build provenance embedded in rank reports. The digest covers the library's
# source files, so an uncommitted tree is still identified exactly.
SOURCE_COMMIT ?= $(shell git rev-parse HEAD 2>/dev/null || echo unknown)
SOURCE_DIGEST := $(shell scripts/source-digest.sh)
SOURCE_DIRTY  ?= $(shell test -z "$$(git status --porcelain -- src include Makefile scripts/source-digest.sh 2>/dev/null)" && git rev-parse HEAD >/dev/null 2>&1 && echo 0 || echo 1)
# Build-time default of VMB_PROFILE (0 off, 1 profile, 2 reuse probe). The VASP
# port runner passes no VMB_PROFILE, so profiled VASP runs use a binary built
# with PROFILE_DEFAULT=1 (or 2), selected by its own reviewed manifest.
PROFILE_DEFAULT ?= 0
# Build-time default of VMB_FFTW_PLAN_CACHE (0 off, 1 on), for the same reason.
# On since v0.6: 1.12x on HSE06, 1.05x on PBE, results unchanged (docs/RESULTS-v0.6.md).
PLAN_CACHE_DEFAULT ?= 1
# Build-time default of VMB_DBLAS_LIBRARY (0 openblas, 1 accelerate), likewise.
# Accelerate since v0.6: converged TiO2 HSE06 1.51x faster, same result (docs/RESULTS-v0.6.md).
DBLAS_ACCELERATE_DEFAULT ?= 1
# Build-time default of VMB_ZGEMM_ROUTE (0 off, 1 shape), likewise. Shape since v0.7:
# no slower on the TiO2 PBE single point in either order (docs/RESULTS-v0.7.md).
ZGEMM_ROUTE_DEFAULT ?= 1
# v0.8 (#39), active with Accelerate: DGEMV route 2 = stride+small (strided and small
# unit-stride DGEMV to Accelerate, large unit-stride to OpenBLAS), 1 = stride, 0 = all to
# Accelerate (v0.5-v0.7); DGEMV_SMALL_BYTES bounds "small"; DGEMM on Accelerate (0: OpenBLAS).
DGEMV_ROUTE_DEFAULT ?= 2
DGEMV_SMALL_BYTES ?= 1048576
DGEMM_ACCELERATE_DEFAULT ?= 1
# v0.8d (#48): build-time default of VMB_DGEMV_TINY, the fast path for tiny DGEMV calls:
# 0 off, 1 destride, 2 kernel-strided, 3 kernel.
DGEMV_TINY_DEFAULT ?= 0
# Build-time default of VMB_FFT_SELECT (v0.8c, #47): the absolute path of a selection
# file from scripts/make-fft-select.py, or empty for no selection.
FFT_SELECT_DEFAULT ?=
# Build-time default of VMB_ROUTING_TABLE (v0.9, #38): the absolute path of a routing table
# from scripts/vmb_calibrate.py, or empty for the built-in rule (the defaults above).
ROUTING_TABLE_DEFAULT ?=
# v0.8f (#61): auto mode's GPU region, m*n >= AUTO_MIN_MN and m*n*k >= AUTO_MIN_MNK. Empty
# (both 0) by default, so auto serves every call on the CPU. Build G sets v0.4's region:
# AUTO_MIN_MN=16384 AUTO_MIN_MNK=1.5e7.
AUTO_MIN_MN ?= 0
AUTO_MIN_MNK ?= 0
IDENTITY  = -DVMB_PROFILE_DEFAULT=$(PROFILE_DEFAULT) -DVMB_SOURCE_COMMIT='"$(SOURCE_COMMIT)"' -DVMB_SOURCE_DIGEST='"$(SOURCE_DIGEST)"' \
            -DVMB_SOURCE_DIRTY=$(SOURCE_DIRTY)

MACOS_MIN = 26.0
CFLAGS    = -O2 -Wall -Wextra -std=c11 -mmacosx-version-min=$(MACOS_MIN) -Iinclude -I$(BUILD)
OBJCFLAGS = -O2 -Wall -Wextra -fobjc-arc -mmacosx-version-min=$(MACOS_MIN) -Iinclude -I$(BUILD)
FFLAGS    = -O1 -Wall
# Link order matters: libvmb.a must precede OpenBLAS so zgemm_ resolves here.
LIBS      = $(BUILD)/libvmb.a -framework Metal -framework Foundation -lobjc \
            -L$(OPENBLAS)/lib -lopenblas

.PHONY: all test test-python test-zgemm-guard bench clean FORCE
all: $(BUILD)/libvmb.a $(BUILD)/test_zgemm $(BUILD)/test_fortran_abi $(BUILD)/shape_replay \
     $(BUILD)/rank_probe $(BUILD)/test_blas_fftw $(BUILD)/blas_replay \
     $(BUILD)/test_accelerate_abi $(BUILD)/fftw_replay $(BUILD)/blas_replay_vmb \
     $(BUILD)/test_zgemm_route $(BUILD)/test_dgemv_route $(BUILD)/test_fft_select \
     $(BUILD)/test_dgemv_tiny $(BUILD)/libcrash_zgemm.dylib $(BUILD)/routing_probe

$(BUILD):
	mkdir -p $@

$(BUILD)/zgemm_df64_metal.h: src/zgemm_df64.metal | $(BUILD)
	xxd -i -n vmb_kernel_source $< > $@

$(BUILD)/vmb_dispatch.o: src/vmb_dispatch.c include/vmb.h src/vmb_internal.h $(BUILD)/source-identity | $(BUILD)
	$(CC) $(CFLAGS) -DVMB_ZGEMM_ROUTE_DEFAULT=$(ZGEMM_ROUTE_DEFAULT) \
	    -DVMB_AUTO_MIN_MN=$(AUTO_MIN_MN) -DVMB_AUTO_MIN_MNK=$(AUTO_MIN_MNK) -c $< -o $@

$(BUILD)/vmb_metal.o: src/vmb_metal.m src/vmb_internal.h $(BUILD)/zgemm_df64_metal.h
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(BUILD)/vmb_telemetry.o: src/vmb_telemetry.c include/vmb.h src/vmb_internal.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/vmb_blas.o: src/vmb_blas.c include/vmb.h src/vmb_internal.h $(BUILD)/source-identity | $(BUILD)
	$(CC) $(CFLAGS) -DVMB_DBLAS_ACCELERATE_DEFAULT=$(DBLAS_ACCELERATE_DEFAULT) \
	    -DVMB_DGEMV_ROUTE_DEFAULT=$(DGEMV_ROUTE_DEFAULT) -DVMB_DGEMV_SMALL_BYTES=$(DGEMV_SMALL_BYTES) \
	    -DVMB_DGEMM_ACCELERATE_DEFAULT=$(DGEMM_ACCELERATE_DEFAULT) \
	    -DVMB_DGEMV_TINY_DEFAULT=$(DGEMV_TINY_DEFAULT) -c $< -o $@

$(BUILD)/vmb_fftw.o: src/vmb_fftw.c include/vmb.h src/vmb_internal.h $(BUILD)/source-identity | $(BUILD)
	$(CC) $(CFLAGS) -DVMB_PLAN_CACHE_DEFAULT=$(PLAN_CACHE_DEFAULT) \
	    -DVMB_FFT_SELECT_DEFAULT='"$(FFT_SELECT_DEFAULT)"' -c $< -o $@

$(BUILD)/vmb_rank_report.o: src/vmb_rank_report.c include/vmb.h src/vmb_internal.h $(BUILD)/source-identity | $(BUILD)
	$(CC) $(CFLAGS) $(IDENTITY) -c $< -o $@

$(BUILD)/vmb_routing.o: src/vmb_routing.c include/vmb.h src/vmb_internal.h $(BUILD)/source-identity | $(BUILD)
	$(CC) $(CFLAGS) -DVMB_ROUTING_TABLE_DEFAULT='"$(ROUTING_TABLE_DEFAULT)"' -c $< -o $@

# Rebuilt only when the embedded identity changes. The objects are also removed,
# because make 3.81 compares whole-second times and could keep a stale one.
$(BUILD)/source-identity: FORCE | $(BUILD)
	@echo '$(SOURCE_COMMIT) $(SOURCE_DIGEST) $(SOURCE_DIRTY) $(PROFILE_DEFAULT) $(PLAN_CACHE_DEFAULT) $(DBLAS_ACCELERATE_DEFAULT) $(ZGEMM_ROUTE_DEFAULT) $(DGEMV_ROUTE_DEFAULT) $(DGEMV_SMALL_BYTES) $(DGEMM_ACCELERATE_DEFAULT) $(DGEMV_TINY_DEFAULT) $(FFT_SELECT_DEFAULT) $(AUTO_MIN_MN) $(AUTO_MIN_MNK) $(ROUTING_TABLE_DEFAULT)' | cmp -s - $@ || \
	    { echo '$(SOURCE_COMMIT) $(SOURCE_DIGEST) $(SOURCE_DIRTY) $(PROFILE_DEFAULT) $(PLAN_CACHE_DEFAULT) $(DBLAS_ACCELERATE_DEFAULT) $(ZGEMM_ROUTE_DEFAULT) $(DGEMV_ROUTE_DEFAULT) $(DGEMV_SMALL_BYTES) $(DGEMM_ACCELERATE_DEFAULT) $(DGEMV_TINY_DEFAULT) $(FFT_SELECT_DEFAULT) $(AUTO_MIN_MN) $(AUTO_MIN_MNK) $(ROUTING_TABLE_DEFAULT)' > $@; \
	      rm -f $(BUILD)/vmb_rank_report.o $(BUILD)/vmb_fftw.o $(BUILD)/vmb_blas.o $(BUILD)/vmb_dispatch.o \
	          $(BUILD)/vmb_routing.o; }

$(BUILD)/libvmb.a: $(BUILD)/vmb_dispatch.o $(BUILD)/vmb_metal.o $(BUILD)/vmb_telemetry.o \
                   $(BUILD)/vmb_rank_report.o $(BUILD)/vmb_blas.o $(BUILD)/vmb_fftw.o \
                   $(BUILD)/vmb_routing.o
	rm -f $@
	ar rcs $@ $^

$(BUILD)/test_zgemm: tests/test_zgemm.c tests/oracle.c tests/oracle.h $(BUILD)/libvmb.a
	$(CC) $(CFLAGS) -Itests tests/test_zgemm.c tests/oracle.c $(LIBS) -o $@

# ZGEMM shape route (v0.7), linked like VASP.
$(BUILD)/test_zgemm_route: tests/test_zgemm_route.c $(BUILD)/libvmb.a
	$(CC) $(CFLAGS) -Isrc $< $(LIBS) -o $@

# DGEMV stride route and DGEMM library choice (v0.8, #39), linked like VASP.
$(BUILD)/test_dgemv_route: tests/test_dgemv_route.c $(BUILD)/libvmb.a
	$(CC) $(CFLAGS) -Isrc $< $(LIBS) -o $@

# The tiny DGEMV fast path (v0.8d, #48), linked like VASP.
$(BUILD)/test_dgemv_tiny: tests/test_dgemv_tiny.c $(BUILD)/libvmb.a
	$(CC) $(CFLAGS) -Isrc $< $(LIBS) -o $@

$(BUILD)/test_fortran_abi: tests/test_fortran_abi.f90 $(BUILD)/libvmb.a
	$(FC) $(FFLAGS) -J$(BUILD) $< $(LIBS) -o $@

$(BUILD)/shape_replay: bench/shape_replay.c $(BUILD)/libvmb.a
	$(CC) $(CFLAGS) $< $(LIBS) -o $@

# DGEMV/DGEMM replay, OpenBLAS against Accelerate: linked to OpenBLAS directly,
# without libvmb.a, so the measured calls do not pass through the interposer.
$(BUILD)/blas_replay: bench/blas_replay.c | $(BUILD)
	$(CC) $(CFLAGS) $< -L$(OPENBLAS)/lib -lopenblas -o $@

# The same replay through the interposer (#22): linked like VASP, libvmb.a ahead
# of OpenBLAS, so --lib interposer measures libvmb's own per-call cost.
$(BUILD)/blas_replay_vmb: bench/blas_replay.c $(BUILD)/libvmb.a
	$(CC) $(CFLAGS) -DVMB_INTERPOSED $< $(LIBS) -o $@

# ABI of the value-returning BLAS/LAPACK functions VASP imports, against
# Accelerate as a directly linked VASP sees it (#9): Accelerate first, with the
# complex-dot shim. Each function runs as its own process; see the test.
ABI_FUNCTIONS = ddot dasum dnrm2 dzasum zlange idamax izamax ilaenv zdotc cdotc
$(BUILD)/accelerate-shim.o: scripts/accelerate-shim.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/test_accelerate_abi: tests/test_accelerate_abi.f90 $(BUILD)/accelerate-shim.o
	$(FC) $(FFLAGS) -J$(BUILD) -Wl,-framework,Accelerate $< $(BUILD)/accelerate-shim.o -o $@

# FFT replay on VASP's shapes: loads the libfftw3 under test by path, so one
# binary compares builds (v0.6, NEON against Homebrew's scalar build).
$(BUILD)/fftw_replay: bench/fftw_replay.c | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@

# Harmless per-rank report fixture: calls zgemm_ only on chosen ranks.
$(BUILD)/rank_probe: tests/rank_probe.c $(BUILD)/libvmb.a
	$(CC) $(CFLAGS) $< $(LIBS) -o $@

# One call per routing class (#38), for tests/test_routing_table.py.
$(BUILD)/routing_probe: tests/routing_probe.c $(BUILD)/libvmb.a
	$(CC) $(CFLAGS) $< $(LIBS) -o $@

# A zgemm_ that faults, loaded through VMB_TEST_ROUTE_LIBRARY by tests/test_rank_reports.py,
# so the crash record (#41) is checked inside a routed call.
$(BUILD)/libcrash_zgemm.dylib: tests/crash_zgemm.c | $(BUILD)
	$(CC) $(CFLAGS) -O0 -dynamiclib $< -o $@

# Forwarding of the v0.5 interposers, linked like VASP: libvmb.a ahead of
# OpenBLAS and FFTW.
$(BUILD)/test_blas_fftw: tests/test_blas_fftw.c $(BUILD)/libvmb.a
	$(CC) $(CFLAGS) -DVMB_DBLAS_ACCELERATE_DEFAULT=$(DBLAS_ACCELERATE_DEFAULT) -I$(FFTW)/include $< $(LIBS) \
	    -L$(FFTW)/lib -lfftw3 -o $@

# The plan cache's FFT library selection (v0.8c, #47). FFT_ALT is the libfftw3 the test
# selects: Homebrew's by default (then the linked and the selected library are one
# image, and the test checks the route and its accounting); `make test-armpl FFT_ALT=...`
# runs it with ArmPL linked and a real FFTW selected.
FFT_ALT ?= $(FFTW)/lib/libfftw3.3.dylib
FFT_SELECT_TEST = dft_r2c_3d:12,10,8 dft_c2r_3d:12,10,8 dft_3d:12,10,8 dft_r2c_3d:8,6,4
# $(1) the test binary, $(2) its scratch directory
define run_fft_select
	rm -rf $(2) && mkdir -p $(2)
	$(1) prepare $(2) $(FFT_ALT)
	python3 -B scripts/make-fft-select.py --library $(FFT_ALT) --wisdom $(2)/wisdom \
	    $(addprefix --problem ,$(FFT_SELECT_TEST)) --output $(2)/select
	VMB_FFT_SELECT=$(2)/select $(1) check $(2) $(FFT_ALT)
endef
$(BUILD)/test_fft_select: tests/test_fft_select.c $(BUILD)/libvmb.a
	$(CC) $(CFLAGS) $< $(LIBS) -L$(FFTW)/lib -lfftw3 -o $@

# ArmPL's FFT behind a libfftw3 shim (v0.7, #24). Not part of `all`: it needs
# Arm Performance Libraries, which are not in Homebrew's formulae.
#   make armpl-fftw test-armpl ARMPL=/path/to/libarmpl_lp64.dylib [ARMPL_PREFIX=DIR]
# VASP then relinks with scripts/relink-vasp.sh --fftw-prefix $(ARMPL_PREFIX).
# The shim's install name is absolute, so keep ARMPL_PREFIX outside build/ for
# binaries that must outlive `make clean`.
ARMPL        ?=
ARMPL_PREFIX ?= $(abspath $(BUILD))/armpl-fftw
.PHONY: armpl-fftw test-armpl
armpl-fftw: $(ARMPL_PREFIX)/lib/libfftw3.dylib

$(ARMPL_PREFIX)/lib/libfftw3.dylib: scripts/armpl-fftw-shim.c
	@test -f "$(ARMPL)" || { echo "set ARMPL to the path of libarmpl_lp64.dylib" >&2; exit 2; }
	mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -dynamiclib -install_name $@ -DVMB_ARMPL_LIBRARY='"$(ARMPL)"' $< -o $@
	printf 'backend=%s\nbackend_sha256=%s\nshim_source_sha256=%s\n' "$(ARMPL)" \
	    "$$(shasum -a 256 '$(ARMPL)' | cut -d' ' -f1)" "$$(shasum -a 256 $< | cut -d' ' -f1)" \
	    > $(dir $@)fftw-backend.txt

$(BUILD)/test_fftw_shim: tests/test_fftw_shim.c $(BUILD)/libvmb.a $(ARMPL_PREFIX)/lib/libfftw3.dylib
	$(CC) $(CFLAGS) -DVMB_ARMPL_LIBRARY='"$(ARMPL)"' $< $(LIBS) -L$(ARMPL_PREFIX)/lib -lfftw3 -o $@

$(BUILD)/test_fft_select_armpl: tests/test_fft_select.c $(BUILD)/libvmb.a $(ARMPL_PREFIX)/lib/libfftw3.dylib
	$(CC) $(CFLAGS) $< $(LIBS) -L$(ARMPL_PREFIX)/lib -lfftw3 -o $@

test-armpl: $(BUILD)/test_fftw_shim $(BUILD)/test_fft_select_armpl
	$(BUILD)/test_fftw_shim
	$(call run_fft_select,$(BUILD)/test_fft_select_armpl,$(BUILD)/fft-select-armpl)

test: all
	@# The GPU safety suite's CPU reference is OpenBLAS; test_zgemm_route covers the route.
	VMB_ZGEMM_ROUTE=off $(BUILD)/test_zgemm
	VMB_ZGEMM_ROUTE=shape $(BUILD)/test_zgemm_route
	VMB_ZGEMM_ROUTE=off $(BUILD)/test_zgemm_route
	VMB_DGEMV_ROUTE=stride+small $(BUILD)/test_dgemv_route
	VMB_DGEMV_ROUTE=stride+small VMB_DGEMV_SMALL_BYTES=0 $(BUILD)/test_dgemv_route
	VMB_DGEMV_ROUTE=stride $(BUILD)/test_dgemv_route
	VMB_DGEMV_ROUTE=all $(BUILD)/test_dgemv_route
	VMB_DGEMM_LIBRARY=openblas $(BUILD)/test_dgemv_route
	VMB_DBLAS_LIBRARY=openblas $(BUILD)/test_dgemv_route
	VMB_DGEMV_TINY=off $(BUILD)/test_dgemv_tiny
	VMB_DGEMV_TINY=destride $(BUILD)/test_dgemv_tiny
	VMB_DGEMV_TINY=kernel-strided $(BUILD)/test_dgemv_tiny
	VMB_DGEMV_TINY=kernel $(BUILD)/test_dgemv_tiny
	$(BUILD)/test_fortran_abi
	$(BUILD)/test_blas_fftw
	$(call run_fft_select,$(BUILD)/test_fft_select,$(BUILD)/fft-select-test)
	@for f in $(ABI_FUNCTIONS); do $(BUILD)/test_accelerate_abi $$f | grep -q ' ok' \
	    || { echo "Accelerate ABI: $$f failed"; exit 1; }; done; echo "Accelerate ABI: all ok"
	python3 -B tests/test_profile_route.py
	python3 -B tests/test_rank_reports.py
	python3 -B tests/test_vmb_shapes.py
	python3 -B tests/test_vmb_profile.py
	python3 -B tests/test_routing_table.py

test-python:
	python3 -B tests/test_rank_reports.py
	python3 -B tests/test_profile_route.py
	python3 -B tests/test_compare_runs.py
	python3 -B tests/test_compare_observables.py
	python3 -B tests/test_make_binary_manifest.py
	python3 -B tests/test_vmb_shapes.py
	python3 -B tests/test_vmb_profile.py
	python3 -B tests/test_vmb_calibrate.py

# #41s regression test: Accelerates zgemm_ under operand guards and Guard Malloc, on the
# v0.8 series ZGEMM shapes and a 320-atom slabs ORTH1 shapes (tests/zgemm_guard/run_guard.sh).
# About 4 minutes and 2 GB at its peak; LIGHT=1 skips the 64 cases with k near 66,000.
LIGHT ?= 0
test-zgemm-guard:
	LIGHT=$(LIGHT) OUT=$(abspath $(BUILD))/zgemm-guard tests/zgemm_guard/run_guard.sh

clean:
	rm -rf $(BUILD)
