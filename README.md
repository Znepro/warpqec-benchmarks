# WarpQEC same-host audit

**WarpQEC** is a GPU qLDPC decoder from **QRefinery Labs LLC, NVIDIA Inception Member**.

This repository publishes the public C ABI, the black-box timing harness, and the same-host receipts. It does not contain the decoder implementation. `libwarpqec.so` is proprietary commercial software of QRefinery Labs LLC and is provided under an evaluation license. Request the evaluation binary at [info@znepro.com](mailto:info@znepro.com?subject=WarpQEC%20GPU%20Evaluation%20Request).

The header and the benchmark harness are Apache-2.0. See `LICENSE`.

## Headline, RTX A6000

One host. NVIDIA RTX A6000, NVIDIA `cudaq-qec` 0.9.1 (`nv-qldpc-decoder`), and a 14-core AMD EPYC BP+OSD pool (`ldpc` 2.4.1, `osd_cs`, order 4, one process per core). WarpQEC figures are CUDA-graph p50 after 500 warmup launches. Competitor figures are measured batch walls.

| Code | Batch | WarpQEC graph p50 | cudaq-qec 0.9.1 | 14-core EPYC BP+OSD |
|---|---:|---:|---:|---:|
| `[[144,12,12]]` | 210 | 14.3 µs | 2,257 µs | 4,698 µs |
| `[[72,12,6]]` | 65,536 | 492.3 MShots/s | 0.907 MShots/s | 1.191 MShots/s |
| `[[144,12,12]]` | 65,536 | 280.7 MShots/s | 0.322 MShots/s | 0.502 MShots/s |

The `[[144,12,12]]` graph at `B = 210` is **157×** the `cudaq-qec` batch wall (14.336 µs versus 2,257.2 µs). The graph is slower than 1-core BP+OSD at `B = 1` and faster from **`B = 4`** upward.

At `B = 65,536`, WarpQEC is **543×–872×** the `cudaq-qec` throughput and **413×–559×** the 14-core EPYC throughput. The high end of each range is `[[144,12,12]]`; the low end is `[[72,12,6]]`.

On 100,000 identical paired syndromes at `p = 0.005`, `[[144,12,12]]` has 1 WarpQEC logical failure and 27 `cudaq-qec` logical failures (**27×** fewer). At `p = 0.001`, the 10,000,000-shot Monte Carlo on `[[144,12,12]]` has **0** logical failures. Wilson 95 percent intervals are in `audit/warpqec.json` and the brief.

## Scope

Single-round code-capacity CSS on the X-sector parity check of the Gross bivariate bicycle codes (`[[72,12,6]]`, `ell = 6`, `em = 6`; `[[144,12,12]]`, `ell = 12`, `em = 6`). Multi-round Stim circuit-level detector-error-model integration is on the roadmap and is not in this run.

`libwarpqec.so` SHA-256: `0474baaa5b8c0e5da68c11b906fa7ae3b6df2e21fa89656265049fc38a5be040`

`nm -D --defined-only` on that binary lists eight symbols: `warpqec_create`, `warpqec_destroy`, `warpqec_decode_batch`, `warpqec_decode_batch_host`, `warpqec_decode_batch_host_pinned`, `warpqec_decode_batch_device`, `warpqec_copy_observable_flips`, `warpqec_get_telemetry`.

## Files

| Path | What it is |
|---|---|
| `include/warpqec_c_api.h` | Public C ABI. Eight `warpqec_*` entry points. |
| `docs/NVIDIA_CUDAQ_BENCHMARK_BRIEF.md` | Same-host tables, logical-error counts, and the system description. |
| `audit/warpqec.json` | WarpQEC latency, 10,000,000-shot Wilson intervals, and 100,000-shot paired scores. |
| `audit/competitors.json` | Same-host `cudaq-qec` and 14-core / 1-core BP+OSD walls and paired scores. |
| `harness/bench_warpqec_blackbox.cu` | Times `libwarpqec.so` through the C ABI and the CUDA runtime. |
| `harness/bench_competitors_samehost.py` | Builds the published parity checks and times BP+OSD and `cudaq-qec`. |
| `harness/Makefile` | `nvcc -I../include ... -lwarpqec` |

`audit/competitors.json` records the CPU as AMD EPYC-Rome, 14 cores, and the driver as 580.105.08. The GPU name field in that file is the `nvidia-smi` query error from a rejected clock field. The brief records the GPU as an NVIDIA RTX A6000 with 46068 MiB.

## Build the harness

The evaluation library must already be on the linker path.

```bash
cd harness
make
```

That compiles `bench_warpqec_blackbox.cu` with `-I../include` and links `-lwarpqec`.
