#pragma once

/**
 * WarpQEC C ABI. A plugin loads libwarpqec.so and includes only this header.
 *
 * Bit packing is little-endian: bit i lives in word[i / 64] at shift (i % 64).
 * Syndrome stride is ceil(num_checks / 64) words. Correction stride is
 * ceil(num_vars / 64) words. Observable-flip stride is ceil(k / 64) words.
 *
 * Host pointers and device pointers are different entry points. A null
 * `cudaStream_t` is the default GPU stream, never a request to decode on the CPU.
 */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define WARPQEC_API __declspec(dllexport)
#else
#define WARPQEC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct warpqec_decoder warpqec_decoder;

typedef struct warpqec_config {
    int32_t num_checks;
    int32_t num_vars;
    const int32_t* row_ptr; /* length num_checks + 1 */
    const int32_t* col_idx; /* length row_ptr[num_checks] */
    const float* priors;    /* channel probability per variable, (0, 0.5) */
    int32_t max_shots;
    int32_t max_iters;   /* 0 selects 50 */
    int32_t top_k;       /* 0 selects min(n, max(64, 2 * checks)) */
    int32_t beam_cutoff; /* 0 selects the library default; accepted values are 0 through 4 */
    int32_t num_observables;
    const uint8_t* logical_row_major; /* nullable, k * num_vars bytes of 0/1 */
} warpqec_config;

typedef struct warpqec_telemetry {
    uint64_t total_shots;
    uint64_t annihilated_shots;
    uint64_t sample_count;
    double min_ns;
    double p50_ns;
    double p99_ns;
    double p999_ns;
} warpqec_telemetry;

/** Null when the config is rejected. */
WARPQEC_API warpqec_decoder* warpqec_create(const warpqec_config* config);

/**
 * Host pointers only. Runs the persistent CPU context. Returns 0, 422, or 4.
 * Does not allocate. `warpqec_decode_batch_host` is the same function.
 */
WARPQEC_API int32_t warpqec_decode_batch(warpqec_decoder* decoder, const uint64_t* syndromes, uint64_t* corrections,
                                         uint64_t* observable_flips, size_t num_shots);

WARPQEC_API int32_t warpqec_decode_batch_host(warpqec_decoder* decoder, const uint64_t* syndromes, uint64_t* corrections,
                                              uint64_t* observable_flips, size_t num_shots);

/**
 * Device pointers when built with WARPQEC_USE_CUDA. `stream == nullptr` launches
 * on the default stream `(cudaStream_t)0`. Without CUDA the same pointers are
 * host memory and the portable device core runs; the stream pointer is not read.
 * observable_flips may be null. Does not synchronize and does not allocate.
 */
WARPQEC_API int32_t warpqec_decode_batch_device(warpqec_decoder* decoder, const uint64_t* d_syndromes,
                                                uint64_t* d_corrections, uint64_t* d_observables, size_t num_shots,
                                                void* stream);

/**
 * Async host-to-device, kernel, device-to-host on `stream`. `stream == nullptr`
 * is the default stream. Does not synchronize. Without CUDA this is the
 * portable device core on the host pointers.
 */
WARPQEC_API int32_t warpqec_decode_batch_host_pinned(warpqec_decoder* decoder, const uint64_t* h_syndromes,
                                                     uint64_t* h_corrections, uint64_t* h_observables, size_t num_shots,
                                                     void* stream);

/** Copies the observable flips from the last successful batch. */
WARPQEC_API int32_t warpqec_copy_observable_flips(const warpqec_decoder* decoder, uint64_t* out, size_t num_shots);

WARPQEC_API int32_t warpqec_get_telemetry(const warpqec_decoder* decoder, warpqec_telemetry* out);

WARPQEC_API void warpqec_destroy(warpqec_decoder* decoder);

#ifdef __cplusplus
}
#endif
