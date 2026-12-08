# WarpQEC same-host benchmark brief

QRefinery Labs LLC, NVIDIA Inception Member.
Evaluation requests: info@znepro.com.

This brief reports one run on one Lambda x86_64 server. WarpQEC, NVIDIA `cudaq-qec` 0.9.1, and CPU BP+OSD decoded the same bivariate-bicycle parity checks on that machine. The CPU columns are measured batch walls. The 1-core `B = 65536` cell is a measured 10,000-shot wall and its shots/s; that cell is not a 65,536-shot run.

## Artifact

Shared library `libwarpqec.so`, SHA-256 `0474baaa5b8c0e5da68c11b906fa7ae3b6df2e21fa89656265049fc38a5be040`.
The benchmark process linked only the public C ABI. `nm -D --defined-only` lists exactly these eight symbols:

`warpqec_create`, `warpqec_destroy`, `warpqec_decode_batch`, `warpqec_decode_batch_host`, `warpqec_decode_batch_host_pinned`, `warpqec_decode_batch_device`, `warpqec_copy_observable_flips`, `warpqec_get_telemetry`.

The ptxas report for this binary is 0 bytes of stack frame, 0 spill loads, and 0 spill stores, with at most 48 registers.

## Same-host system

| Item | Value |
|---|---|
| GPU | NVIDIA RTX A6000, 46068 MiB |
| Driver | 580.105.08 |
| CUDA reported by nvidia-smi | 13.0 |
| nvcc | release 12.8, V12.8.93 |
| Persistence mode | enabled |
| Clock command | `nvidia-smi -lgc 2100` returned success |
| Clock sample after that command | application graphics clock 1800 MHz, idle graphics clock 210 MHz, P-state P5 |
| CPU | AMD EPYC-Rome Processor |
| lscpu | 14 CPUs, 14 sockets, 1 core per socket, 1 thread per core |
| Pool width | 14 OS processes, `OMP_NUM_THREADS=1` in each |
| Memory | 103004280 kB |

The 65,536-shot all-core batches finished in 55 ms on `[[72,12,6]]` and 130 ms on `[[144,12,12]]`. During those walls, `/proc/stat` counted 10.5 and 8.7 busy cores out of 14. The throughput numbers below are the measured walls, not a utilization model.

## Scope

The noise model is single-round code-capacity CSS. Each shot draws independent bit flips on the X-sector parity check of the bivariate bicycle code (`Hz` for `[[72,12,6]]` with `ell=6, em=6`, and for `[[144,12,12]]` with `ell=12, em=6`). This is the check matrix used by a Steane or Knill fault-tolerant syndrome-extraction gadget and by code-capacity Monte Carlo. Multi-round Stim circuit-level detector-error-model integration is the joint `cudaq::qec` roadmap item. It is not in this run.

Two operating regimes are in the tables.

Spatial multi-patch real-time cycle. `B = 210` is the X and Z syndromes of a 105-patch modular processor in one QEC clock tick. On this host the CUDA-graph p50 is 14.2 µs on `[[72,12,6]]` and 14.3 µs on `[[144,12,12]]`. Against in-process 1-core BP+OSD, the GPU graph p50 is slower at `B = 1` and faster at every measured batch from `B = 4` upward. The crossover batch is 4.

High-throughput Monte Carlo. `B = 65536` is the pre-screening batch. WarpQEC graph throughput is 492.3 MShots/s on `[[72,12,6]]` and 280.7 MShots/s on `[[144,12,12]]`.

NVIDIA `cudaq-qec` 0.9.1 decoder id `nv-qldpc-decoder`: `bp_method=1` (min-sum), `max_iterations=50`, `use_osd=true`, `osd_method=3` (combination sweep), `osd_order=4`, `use_sparsity=true`, `output=errors`. `bp_batch_size` is the batch size up to 4096. The `B = 65536` wall is the full 65,536 shots, with that plugin batch size of 4096.

CPU BP+OSD is `ldpc` 2.4.1, `BpOsdDecoder`, `bp_method='ms'`, `max_iter=50`. The headline rows use `osd_method='osd_cs'` and `osd_order=4`. The 1-core path is one process. The all-core path is a warm pool of 14 processes, one decoder each, splitting the batch. `osd_0` with `osd_order=0` was also measured; its all-core 65,536-shot walls were 53.3 ms on `[[72,12,6]]` and 111.0 ms on `[[144,12,12]]`.

## Table 1. Latency and throughput at p = 0.003

WarpQEC numbers are CUDA-graph p50 after 500 warmup launches, with the graphics clock command above. Competitor numbers are the mean wall across repeated runs of a full batch. Shots/s for WarpQEC is `batch / p50`.

| Code | Batch | WarpQEC graph p50 (µs) | WarpQEC p99 (µs) | cudaq-qec (µs) | 14-core CPU (µs) | 1-core CPU (µs) |
|---|---:|---:|---:|---:|---:|---:|
| [[72,12,6]] | 1 | 12.288 | 44.032 | 98.5 | 2039.1 | 9.3 |
| [[72,12,6]] | 4 | 12.288 | 14.336 | 96.0 | 1899.6 | 25.0 |
| [[72,12,6]] | 210 | 14.208 | 16.384 | 217.7 | 3773.1 | 1253.5 |
| [[72,12,6]] | 4096 | 19.456 | 25.600 | 2994.4 | 10208.1 | 24543.9 |
| [[72,12,6]] | 65536 | 133.120 | 135.168 | 72252.1 | 55018.9 | 58.73 ms / 10000 shots |
| [[144,12,12]] | 1 | 12.288 | 18.432 | 109.4 | 2006.6 | 8.8 |
| [[144,12,12]] | 4 | 12.288 | 14.240 | 116.3 | 2073.9 | 46.3 |
| [[144,12,12]] | 210 | 14.336 | 22.528 | 2257.2 | 4698.4 | 3345.6 |
| [[144,12,12]] | 4096 | 88.032 | 90.112 | 6634.5 | 11168.0 | 53939.9 |
| [[144,12,12]] | 65536 | 233.472 | 237.568 | 203542.3 | 130428.9 | 128.05 ms / 10000 shots |

The 1-core `B = 65536` entries are the measured wall of 10,000 shots. Their rates are 170,270 shots/s on `[[72,12,6]]` and 78,097 shots/s on `[[144,12,12]]`.

Throughput at `B = 65536`, from those measured walls:

| Code | WarpQEC | cudaq-qec | 14-core BP+OSD | 1-core BP+OSD |
|---|---:|---:|---:|---:|
| [[72,12,6]] | 492.3 MShots/s | 0.907 MShots/s | 1.191 MShots/s | 0.170 MShots/s |
| [[144,12,12]] | 280.7 MShots/s | 0.322 MShots/s | 0.502 MShots/s | 0.078 MShots/s |

At `B = 1`, 1-core BP+OSD is faster than the CUDA graph: 9.3 µs versus 12.3 µs on `[[72,12,6]]`, and 8.8 µs versus 12.3 µs on `[[144,12,12]]`. At `B = 4` the graph p50 remains 12.3 µs and the 1-core batch wall is 25.0 µs and 46.3 µs. The 14-process pool adds about 2 ms of dispatch, so its `B = 1` wall is about 2.0 ms.

`B = 210` CUDA-graph p50 is 14.208 µs on `[[72,12,6]]` and 14.336 µs on `[[144,12,12]]`. The corresponding batch walls are 218 µs and 2,257 µs for `cudaq-qec`, 3,773 µs and 4,698 µs for 14-core BP+OSD, and 1,254 µs and 3,346 µs for 1-core BP+OSD.

## Table 2. Logical error rate

A logical failure is `L e ≠ L ê` on the X-sector logical rows. Syndrome annihilation is `H ê = s`. Every WarpQEC, BP+OSD, and `cudaq-qec` shot in this section annihilated its syndrome. Wilson intervals are 95 percent.

### 10,000,000-shot WarpQEC Monte Carlo

| Code | p | Failures | LER | Wilson 95% CI | Annihilation |
|---|---:|---:|---:|---|---:|
| [[72,12,6]] | 0.001 | 8 | 8.00e-07 | [4.05e-07, 1.58e-06] | 100.000000% |
| [[72,12,6]] | 0.003 | 242 | 2.42e-05 | [2.13e-05, 2.74e-05] | 100.000000% |
| [[72,12,6]] | 0.005 | 1012 | 1.01e-04 | [9.52e-05, 1.08e-04] | 100.000000% |
| [[72,12,6]] | 0.007 | 3054 | 3.05e-04 | [2.95e-04, 3.16e-04] | 100.000000% |
| [[144,12,12]] | 0.001 | 0 | 0.00e+00 | [0.00e+00, 3.84e-07] | 100.000000% |
| [[144,12,12]] | 0.003 | 16 | 1.60e-06 | [9.85e-07, 2.60e-06] | 100.000000% |
| [[144,12,12]] | 0.005 | 307 | 3.07e-05 | [2.75e-05, 3.43e-05] | 100.000000% |
| [[144,12,12]] | 0.007 | 1903 | 1.90e-04 | [1.82e-04, 1.99e-04] | 100.000000% |

### 100,000-shot paired syndromes

Each row is the same seeded BSC file for all three decoders. Seeds are 20261207005 at p = 0.005 and 20261207007 at p = 0.007.

| Code | p | WarpQEC failures | BP+OSD osd_cs failures | cudaq-qec failures |
|---|---:|---:|---:|---:|
| [[72,12,6]] | 0.005 | 8 | 89 | 91 |
| [[72,12,6]] | 0.007 | 29 | 259 | 274 |
| [[144,12,12]] | 0.005 | 1 | 38 | 27 |
| [[144,12,12]] | 0.007 | 19 | 108 | 98 |

On these paired files WarpQEC's logical-failure counts are lower than both BP+OSD combination-sweep and `nv-qldpc-decoder` at the same order and iteration cap. Annihilation is 100 percent for all three decoders on all 100,000 shots of each file.

