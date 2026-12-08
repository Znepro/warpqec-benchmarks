// Black-box consumer of libwarpqec.so. This file includes only the public
// C ABI header and the CUDA runtime used to time launches. It does not
// include a solver source file.

#include "warpqec_c_api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kCodeMagic = 0x31304242u;  // BB01
constexpr uint32_t kPairMagic = 0x31525057u;  // WPR1
constexpr int kWarmup = 500;
constexpr int kMaxBatch = 65536;
constexpr double kWilsonZ = 1.959963984540054;

struct Code {
    std::string name;
    int32_t nvars = 0;
    int32_t nchecks = 0;
    int32_t nobs = 0;
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;
    std::vector<uint8_t> logicals;
    std::vector<uint64_t> logical_words;
    int err_words = 0;
    int syn_words = 0;
    int obs_words = 0;
};

struct PairFile {
    std::string name;
    std::string path;
    float probability = 0.0f;
    uint64_t seed = 0;
    uint32_t shots = 0;
    std::vector<uint64_t> syndromes;
    std::vector<uint64_t> errors;
};

struct Stats {
    double p50 = 0;
    double mean = 0;
    double p99 = 0;
    double p999 = 0;
    double mshots = 0;
    int samples = 0;
};

int words_for(int bits) { return (bits + 63) >> 6; }

void fail(const std::string& message) {
    std::cerr << "bench_warpqec: " << message << "\n";
    std::exit(1);
}

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        fail(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
T read_pod(std::ifstream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        fail("truncated input file");
    }
    return value;
}

Code load_code(const std::string& name, const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        fail("cannot open " + path);
    }
    Code code;
    code.name = name;
    if (read_pod<uint32_t>(in) != kCodeMagic) {
        fail("bad code magic in " + path);
    }
    code.nvars = static_cast<int32_t>(read_pod<uint32_t>(in));
    code.nchecks = static_cast<int32_t>(read_pod<uint32_t>(in));
    code.nobs = static_cast<int32_t>(read_pod<uint32_t>(in));
    const auto nnz = read_pod<uint32_t>(in);
    if (code.nvars < 1 || code.nvars > 256 || code.nchecks < 1 || code.nchecks > 256 || code.nobs < 1) {
        fail("code dimensions are outside the public ABI limits");
    }
    code.row_ptr.resize(static_cast<size_t>(code.nchecks) + 1);
    code.col_idx.resize(nnz);
    code.logicals.resize(static_cast<size_t>(code.nobs) * static_cast<size_t>(code.nvars));
    in.read(reinterpret_cast<char*>(code.row_ptr.data()), static_cast<std::streamsize>(code.row_ptr.size() * sizeof(int32_t)));
    in.read(reinterpret_cast<char*>(code.col_idx.data()), static_cast<std::streamsize>(code.col_idx.size() * sizeof(int32_t)));
    in.read(reinterpret_cast<char*>(code.logicals.data()), static_cast<std::streamsize>(code.logicals.size()));
    if (!in) {
        fail("truncated code file " + path);
    }
    code.err_words = words_for(code.nvars);
    code.syn_words = words_for(code.nchecks);
    code.obs_words = words_for(code.nobs);
    code.logical_words.assign(static_cast<size_t>(code.nobs) * static_cast<size_t>(code.err_words), 0);
    for (int obs = 0; obs < code.nobs; ++obs) {
        for (int var = 0; var < code.nvars; ++var) {
            if (code.logicals[static_cast<size_t>(obs) * static_cast<size_t>(code.nvars) + static_cast<size_t>(var)] & 1) {
                code.logical_words[static_cast<size_t>(obs) * static_cast<size_t>(code.err_words) + static_cast<size_t>(var >> 6)] |=
                    1ull << (var & 63);
            }
        }
    }
    return code;
}

PairFile load_pair(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        fail("cannot open " + path);
    }
    PairFile pair;
    pair.path = path;
    if (read_pod<uint32_t>(in) != kPairMagic) {
        fail("bad paired-syndrome magic");
    }
    const auto name_len = read_pod<uint32_t>(in);
    pair.name.assign(name_len, '\0');
    in.read(pair.name.data(), name_len);
    const auto nvars = read_pod<uint32_t>(in);
    const auto nchecks = read_pod<uint32_t>(in);
    read_pod<uint32_t>(in);
    pair.shots = read_pod<uint32_t>(in);
    pair.probability = read_pod<float>(in);
    pair.seed = read_pod<uint64_t>(in);
    const int syn_words = words_for(static_cast<int>(nchecks));
    const int err_words = words_for(static_cast<int>(nvars));
    pair.syndromes.resize(static_cast<size_t>(pair.shots) * static_cast<size_t>(syn_words));
    pair.errors.resize(static_cast<size_t>(pair.shots) * static_cast<size_t>(err_words));
    in.read(reinterpret_cast<char*>(pair.syndromes.data()), static_cast<std::streamsize>(pair.syndromes.size() * sizeof(uint64_t)));
    in.read(reinterpret_cast<char*>(pair.errors.data()), static_cast<std::streamsize>(pair.errors.size() * sizeof(uint64_t)));
    if (!in) {
        fail("truncated paired-syndrome file");
    }
    return pair;
}

struct Decoder {
    warpqec_decoder* handle = nullptr;
    explicit Decoder(const Code& code, float prior) : owned_priors(static_cast<size_t>(code.nvars), prior) {
        warpqec_config config{};
        config.num_checks = code.nchecks;
        config.num_vars = code.nvars;
        config.row_ptr = code.row_ptr.data();
        config.col_idx = code.col_idx.data();
        config.priors = owned_priors.data();
        config.max_shots = kMaxBatch;
        config.max_iters = 50;
        config.top_k = 0;
        config.beam_cutoff = 4;
        config.num_observables = code.nobs;
        config.logical_row_major = code.logicals.data();
        handle = warpqec_create(&config);
        if (handle == nullptr) {
            fail("warpqec_create returned null for " + code.name);
        }
    }
    ~Decoder() {
        if (handle != nullptr) {
            warpqec_destroy(handle);
        }
    }
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;
    std::vector<float> owned_priors;
};

int bit_of(const uint64_t* words, int index) { return static_cast<int>((words[index >> 6] >> (index & 63)) & 1ull); }

void set_bit(uint64_t* words, int index) { words[index >> 6] |= 1ull << (index & 63); }

int parity_words(const uint64_t* left, const uint64_t* right, int words) {
    int bit = 0;
    for (int word = 0; word < words; ++word) {
        bit ^= __builtin_popcountll(left[word] & right[word]);
    }
    return bit & 1;
}

bool syndrome_matches(const Code& code, const uint64_t* correction, const uint64_t* syndrome) {
    for (int row = 0; row < code.nchecks; ++row) {
        int bit = 0;
        for (int pointer = code.row_ptr[static_cast<size_t>(row)]; pointer < code.row_ptr[static_cast<size_t>(row) + 1]; ++pointer) {
            bit ^= bit_of(correction, code.col_idx[static_cast<size_t>(pointer)]);
        }
        if (bit != bit_of(syndrome, row)) {
            return false;
        }
    }
    return true;
}

bool logical_mismatch(const Code& code, const uint64_t* correction_obs, const uint64_t* planted) {
    for (int obs = 0; obs < code.nobs; ++obs) {
        const uint64_t* row = code.logical_words.data() + static_cast<size_t>(obs) * static_cast<size_t>(code.err_words);
        const int truth = parity_words(row, planted, code.err_words);
        if (truth != bit_of(correction_obs, obs)) {
            return true;
        }
    }
    return false;
}

Stats summarize(std::vector<float> samples, int batch) {
    std::sort(samples.begin(), samples.end());
    Stats stats;
    stats.samples = static_cast<int>(samples.size());
    double sum = 0.0;
    for (float sample : samples) {
        sum += sample;
    }
    const auto at = [&](double quantile) {
        const auto index = static_cast<size_t>(std::ceil(quantile * static_cast<double>(samples.size()))) - 1;
        return static_cast<double>(samples[std::min(index, samples.size() - 1)]);
    };
    stats.mean = sum / static_cast<double>(samples.size());
    stats.p50 = at(0.50);
    stats.p99 = at(0.99);
    stats.p999 = at(0.999);
    stats.mshots = stats.p50 > 0.0 ? static_cast<double>(batch) / stats.p50 : 0.0;
    return stats;
}

void wilson(uint64_t fails, uint64_t shots, double& low, double& high, double& rate) {
    const double n = static_cast<double>(shots);
    const double phat = static_cast<double>(fails) / n;
    const double z2 = kWilsonZ * kWilsonZ;
    const double den = 1.0 + z2 / n;
    const double center = (phat + z2 / (2.0 * n)) / den;
    const double margin = kWilsonZ * std::sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n)) / den;
    rate = phat;
    low = std::max(0.0, center - margin);
    high = std::min(1.0, center + margin);
}

struct Buffers {
    uint64_t* syn = nullptr;
    uint64_t* corr = nullptr;
    uint64_t* obs = nullptr;
    uint64_t* d_syn = nullptr;
    uint64_t* d_corr = nullptr;
    uint64_t* d_obs = nullptr;
    cudaStream_t stream{};
    explicit Buffers(const Code& code) {
        const size_t syn_bytes = static_cast<size_t>(kMaxBatch) * static_cast<size_t>(code.syn_words) * sizeof(uint64_t);
        const size_t corr_bytes = static_cast<size_t>(kMaxBatch) * static_cast<size_t>(code.err_words) * sizeof(uint64_t);
        const size_t obs_bytes = static_cast<size_t>(kMaxBatch) * static_cast<size_t>(code.obs_words) * sizeof(uint64_t);
        check_cuda(cudaMallocHost(&syn, syn_bytes), "pinned syndrome");
        check_cuda(cudaMallocHost(&corr, corr_bytes), "pinned correction");
        check_cuda(cudaMallocHost(&obs, obs_bytes), "pinned observable");
        check_cuda(cudaMalloc(&d_syn, syn_bytes), "device syndrome");
        check_cuda(cudaMalloc(&d_corr, corr_bytes), "device correction");
        check_cuda(cudaMalloc(&d_obs, obs_bytes), "device observable");
        check_cuda(cudaStreamCreate(&stream), "stream");
    }
    ~Buffers() {
        cudaFreeHost(syn);
        cudaFreeHost(corr);
        cudaFreeHost(obs);
        cudaFree(d_syn);
        cudaFree(d_corr);
        cudaFree(d_obs);
        cudaStreamDestroy(stream);
    }
};

void fill_bsc(const Code& code, uint64_t* syndromes, int shots, float probability, uint64_t seed) {
    uint64_t state = seed ? seed : 1;
    auto next = [&state]() {
        state = state * 6364136223846793005ull + 1ull;
        return state;
    };
    for (int shot = 0; shot < shots; ++shot) {
        uint64_t* error = syndromes;  // temporary reuse is not possible; generate into the syndrome slot after building locally
        (void)error;
        std::vector<uint64_t> planted(static_cast<size_t>(code.err_words), 0);
        for (int var = 0; var < code.nvars; ++var) {
            const double draw = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
            if (draw < probability) {
                set_bit(planted.data(), var);
            }
        }
        uint64_t* syn = syndromes + static_cast<size_t>(shot) * static_cast<size_t>(code.syn_words);
        std::fill(syn, syn + code.syn_words, 0);
        for (int row = 0; row < code.nchecks; ++row) {
            int bit = 0;
            for (int pointer = code.row_ptr[static_cast<size_t>(row)]; pointer < code.row_ptr[static_cast<size_t>(row) + 1]; ++pointer) {
                bit ^= bit_of(planted.data(), code.col_idx[static_cast<size_t>(pointer)]);
            }
            if (bit) {
                set_bit(syn, row);
            }
        }
    }
}

enum class Path { Device, Graph, Pinned };

const char* path_name(Path path) {
    if (path == Path::Device) {
        return "device";
    }
    if (path == Path::Graph) {
        return "cuda_graph";
    }
    return "host_pinned";
}

int launch_once(warpqec_decoder* decoder, Path path, Buffers& buffers, int shots, const Code& code) {
    if (path == Path::Pinned) {
        return warpqec_decode_batch_host_pinned(decoder, buffers.syn, buffers.corr, buffers.obs, static_cast<size_t>(shots),
                                                buffers.stream);
    }
    const size_t syn_bytes = static_cast<size_t>(shots) * static_cast<size_t>(code.syn_words) * sizeof(uint64_t);
    check_cuda(cudaMemcpyAsync(buffers.d_syn, buffers.syn, syn_bytes, cudaMemcpyHostToDevice, buffers.stream), "H2D");
    check_cuda(cudaStreamSynchronize(buffers.stream), "H2D sync");
    return warpqec_decode_batch_device(decoder, buffers.d_syn, buffers.d_corr, buffers.d_obs, static_cast<size_t>(shots),
                                       buffers.stream);
}

struct Timed {
    Stats stats;
    std::string error;
};

Timed time_path(warpqec_decoder* decoder, const Code& code, Buffers& buffers, Path path, int batch) {
    const int status = launch_once(decoder, path, buffers, batch, code);
    if (status != 0) {
        return {{}, code.name + " launch returned " + std::to_string(status)};
    }
    cudaError_t synced = cudaStreamSynchronize(buffers.stream);
    if (synced != cudaSuccess) {
        return {{}, std::string("warmup sync: ") + cudaGetErrorString(synced)};
    }
    cudaGraphExec_t exec{};
    cudaGraph_t graph{};
    bool have_graph = false;
    if (path == Path::Graph) {
        cudaError_t begin = cudaStreamBeginCapture(buffers.stream, cudaStreamCaptureModeGlobal);
        const int captured = begin == cudaSuccess ? warpqec_decode_batch_device(decoder, buffers.d_syn, buffers.d_corr, buffers.d_obs,
                                                                               static_cast<size_t>(batch), buffers.stream)
                                                  : -1;
        cudaError_t end = begin == cudaSuccess ? cudaStreamEndCapture(buffers.stream, &graph) : begin;
        cudaError_t made = cudaSuccess;
        if (captured == 0 && end == cudaSuccess) {
            made = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            have_graph = made == cudaSuccess;
        }
        if (!have_graph) {
            cudaGetLastError();
            std::string why = begin != cudaSuccess ? cudaGetErrorString(begin) : cudaGetErrorString(end != cudaSuccess ? end : made);
            if (captured != 0) {
                why = "decode returned " + std::to_string(captured);
            }
            return {{}, why};
        }
    }
    for (int warm = 0; warm < kWarmup; ++warm) {
        if (path == Path::Graph) {
            check_cuda(cudaGraphLaunch(exec, buffers.stream), "graph warmup");
        } else if (path == Path::Pinned) {
            if (warpqec_decode_batch_host_pinned(decoder, buffers.syn, buffers.corr, buffers.obs, static_cast<size_t>(batch),
                                                 buffers.stream) != 0) {
                fail("pinned warmup failed");
            }
        } else if (warpqec_decode_batch_device(decoder, buffers.d_syn, buffers.d_corr, buffers.d_obs, static_cast<size_t>(batch),
                                               buffers.stream) != 0) {
            fail("device warmup failed");
        }
    }
    check_cuda(cudaStreamSynchronize(buffers.stream), "warmup batch sync");
    const int samples = batch >= 65536 ? 200 : (batch >= 4096 ? 300 : 1000);
    std::vector<float> elapsed(static_cast<size_t>(samples));
    cudaEvent_t start{};
    cudaEvent_t stop{};
    check_cuda(cudaEventCreate(&start), "event");
    check_cuda(cudaEventCreate(&stop), "event");
    for (int sample = 0; sample < samples; ++sample) {
        check_cuda(cudaEventRecord(start, buffers.stream), "record");
        if (path == Path::Graph) {
            check_cuda(cudaGraphLaunch(exec, buffers.stream), "graph launch");
        } else if (path == Path::Pinned) {
            if (warpqec_decode_batch_host_pinned(decoder, buffers.syn, buffers.corr, buffers.obs, static_cast<size_t>(batch),
                                                 buffers.stream) != 0) {
                fail("pinned sample failed");
            }
        } else if (warpqec_decode_batch_device(decoder, buffers.d_syn, buffers.d_corr, buffers.d_obs, static_cast<size_t>(batch),
                                               buffers.stream) != 0) {
            fail("device sample failed");
        }
        check_cuda(cudaEventRecord(stop, buffers.stream), "record");
        check_cuda(cudaEventSynchronize(stop), "sample sync");
        check_cuda(cudaEventElapsedTime(&elapsed[static_cast<size_t>(sample)], start, stop), "elapsed");
        elapsed[static_cast<size_t>(sample)] *= 1000.0f;
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (have_graph) {
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    return {summarize(std::move(elapsed), batch), {}};
}

struct Score {
    uint64_t shots = 0;
    uint64_t logical_failures = 0;
    uint64_t annihilated = 0;
};

Score score_batch(const Code& code, const uint64_t* syndromes, const uint64_t* planted, const uint64_t* corrections,
                  const uint64_t* observables, int shots) {
    Score score;
    score.shots = static_cast<uint64_t>(shots);
    for (int shot = 0; shot < shots; ++shot) {
        const uint64_t* syn = syndromes + static_cast<size_t>(shot) * static_cast<size_t>(code.syn_words);
        const uint64_t* err = planted + static_cast<size_t>(shot) * static_cast<size_t>(code.err_words);
        const uint64_t* corr = corrections + static_cast<size_t>(shot) * static_cast<size_t>(code.err_words);
        const uint64_t* obs = observables + static_cast<size_t>(shot) * static_cast<size_t>(code.obs_words);
        if (syndrome_matches(code, corr, syn)) {
            score.annihilated += 1;
        }
        if (logical_mismatch(code, obs, err)) {
            score.logical_failures += 1;
        }
    }
    return score;
}

Score decode_host_batch(warpqec_decoder* decoder, const Code& code, Buffers& buffers, const uint64_t* syndromes,
                        const uint64_t* planted, int shots) {
    std::memcpy(buffers.syn, syndromes, static_cast<size_t>(shots) * static_cast<size_t>(code.syn_words) * sizeof(uint64_t));
    const int status = warpqec_decode_batch_host_pinned(decoder, buffers.syn, buffers.corr, buffers.obs, static_cast<size_t>(shots),
                                                        buffers.stream);
    if (status != 0) {
        fail("pinned decode returned " + std::to_string(status));
    }
    check_cuda(cudaStreamSynchronize(buffers.stream), "score sync");
    return score_batch(code, syndromes, planted, buffers.corr, buffers.obs, shots);
}

void generate_shot(const Code& code, uint64_t& state, float probability, uint64_t* planted, uint64_t* syndrome) {
    auto next = [&state]() {
        state = state * 6364136223846793005ull + 1ull;
        return state;
    };
    std::fill(planted, planted + code.err_words, 0);
    for (int var = 0; var < code.nvars; ++var) {
        const double draw = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        if (draw < probability) {
            set_bit(planted, var);
        }
    }
    std::fill(syndrome, syndrome + code.syn_words, 0);
    for (int row = 0; row < code.nchecks; ++row) {
        int bit = 0;
        for (int pointer = code.row_ptr[static_cast<size_t>(row)]; pointer < code.row_ptr[static_cast<size_t>(row) + 1]; ++pointer) {
            bit ^= bit_of(planted, code.col_idx[static_cast<size_t>(pointer)]);
        }
        if (bit) {
            set_bit(syndrome, row);
        }
    }
}

Score monte_carlo(warpqec_decoder* decoder, const Code& code, Buffers& buffers, float probability, uint64_t seed) {
    constexpr uint64_t kShots = 10000000ull;
    Score total;
    std::vector<uint64_t> syndromes(static_cast<size_t>(kMaxBatch) * static_cast<size_t>(code.syn_words));
    std::vector<uint64_t> planted(static_cast<size_t>(kMaxBatch) * static_cast<size_t>(code.err_words));
    uint64_t state = seed;
    uint64_t done = 0;
    while (done < kShots) {
        const int shots = static_cast<int>(std::min<uint64_t>(kMaxBatch, kShots - done));
        for (int shot = 0; shot < shots; ++shot) {
            generate_shot(code, state, probability, planted.data() + static_cast<size_t>(shot) * static_cast<size_t>(code.err_words),
                          syndromes.data() + static_cast<size_t>(shot) * static_cast<size_t>(code.syn_words));
        }
        Score batch = decode_host_batch(decoder, code, buffers, syndromes.data(), planted.data(), shots);
        total.shots += batch.shots;
        total.logical_failures += batch.logical_failures;
        total.annihilated += batch.annihilated;
        done += static_cast<uint64_t>(shots);
        std::cerr << "ler " << code.name << " p=" << probability << " shots=" << done << " fails=" << total.logical_failures
                  << "\n";
    }
    return total;
}

void json_stats(std::ostream& out, const Stats& stats) {
    out << "\"samples\":" << stats.samples << ",\"p50_us\":" << stats.p50 << ",\"mean_us\":" << stats.mean
        << ",\"p99_us\":" << stats.p99 << ",\"p999_us\":" << stats.p999 << ",\"mshots_per_s\":" << stats.mshots;
}

void json_score(std::ostream& out, const Score& score) {
    double low = 0;
    double high = 0;
    double rate = 0;
    wilson(score.logical_failures, score.shots, low, high, rate);
    out << "\"shots\":" << score.shots << ",\"logical_failures\":" << score.logical_failures << ",\"annihilated\":" << score.annihilated
        << ",\"ler\":" << rate << ",\"wilson95_low\":" << low << ",\"wilson95_high\":" << high
        << ",\"annihilation_pct\":" << (100.0 * static_cast<double>(score.annihilated) / static_cast<double>(score.shots));
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::pair<std::string, std::string>> code_args;
    std::vector<std::string> pair_args;
    std::string out_path;
    for (int index = 1; index < argc; ++index) {
        const std::string arg = argv[index];
        auto need = [&](const std::string& flag) {
            if (index + 1 >= argc) {
                fail("missing value for " + flag);
            }
            return std::string(argv[++index]);
        };
        if (arg == "--code") {
            const std::string spec = need(arg);
            const auto split = spec.find('=');
            if (split == std::string::npos) {
                fail("--code expects name=path");
            }
            code_args.emplace_back(spec.substr(0, split), spec.substr(split + 1));
        } else if (arg == "--paired") {
            pair_args.push_back(need(arg));
        } else if (arg == "--out") {
            out_path = need(arg);
        } else {
            fail("unknown argument " + arg);
        }
    }
    if (code_args.empty() || out_path.empty()) {
        fail("usage: bench_warpqec --code name=path --paired path --out path");
    }
    std::vector<Code> codes;
    for (const auto& item : code_args) {
        codes.push_back(load_code(item.first, item.second));
    }
    std::vector<PairFile> pairs;
    for (const auto& path : pair_args) {
        pairs.push_back(load_pair(path));
    }
    const int batches[] = {1, 4, 8, 16, 32, 64, 210, 4096, 65536};
    const float probabilities[] = {0.001f, 0.003f, 0.005f, 0.007f};
    std::ostringstream json;
    json.setf(std::ios::fixed);
    json.precision(6);
    json << "{\"latency\":[";
    bool first = true;
    for (const Code& code : codes) {
        Decoder decoder(code, 0.003f);
        Buffers buffers(code);
        fill_bsc(code, buffers.syn, kMaxBatch, 0.003f, 20261207ull);
        for (int batch : batches) {
            for (Path path : {Path::Device, Path::Graph, Path::Pinned}) {
                Timed timed = time_path(decoder.handle, code, buffers, path, batch);
                if (!first) {
                    json << ',';
                }
                first = false;
                json << "{\"code\":\"" << code.name << "\",\"path\":\"" << path_name(path) << "\",\"batch\":" << batch
                     << ",\"p\":0.003,";
                if (!timed.error.empty()) {
                    json << "\"samples\":0,\"error\":\"" << timed.error << "\"}";
                    std::cerr << "latency " << code.name << " " << path_name(path) << " B=" << batch << " error\n";
                } else {
                    json_stats(json, timed.stats);
                    json << '}';
                    std::cerr << "latency " << code.name << " " << path_name(path) << " B=" << batch
                              << " p50=" << timed.stats.p50 << "us\n";
                }
            }
        }
    }
    json << "],\"ler\":[";
    first = true;
    for (const Code& code : codes) {
        Buffers buffers(code);
        for (float probability : probabilities) {
            Decoder decoder(code, probability);
            const uint64_t seed = 20261207ull + static_cast<uint64_t>(probability * 1000000.0f);
            Score score = monte_carlo(decoder.handle, code, buffers, probability, seed);
            if (!first) {
                json << ',';
            }
            first = false;
            json << "{\"code\":\"" << code.name << "\",\"p\":" << probability << ',';
            json_score(json, score);
            json << '}';
        }
    }
    json << "],\"paired\":[";
    first = true;
    for (const PairFile& pair : pairs) {
        const Code* code = nullptr;
        for (const Code& candidate : codes) {
            if (candidate.name == pair.name) {
                code = &candidate;
            }
        }
        if (code == nullptr) {
            fail("paired file names an unknown code " + pair.name);
        }
        Decoder decoder(*code, pair.probability);
        Buffers buffers(*code);
        Score total;
        uint32_t done = 0;
        while (done < pair.shots) {
            const int shots = static_cast<int>(std::min<uint32_t>(kMaxBatch, pair.shots - done));
            const uint64_t* syn = pair.syndromes.data() + static_cast<size_t>(done) * static_cast<size_t>(code->syn_words);
            const uint64_t* err = pair.errors.data() + static_cast<size_t>(done) * static_cast<size_t>(code->err_words);
            Score batch = decode_host_batch(decoder.handle, *code, buffers, syn, err, shots);
            total.shots += batch.shots;
            total.logical_failures += batch.logical_failures;
            total.annihilated += batch.annihilated;
            done += static_cast<uint32_t>(shots);
        }
        if (!first) {
            json << ',';
        }
        first = false;
        json << "{\"code\":\"" << pair.name << "\",\"p\":" << pair.probability << ",\"seed\":" << pair.seed << ',';
        json_score(json, total);
        json << '}';
        std::cerr << "paired " << pair.name << " p=" << pair.probability << " fails=" << total.logical_failures << "\n";
    }
    json << "]}\n";
    std::ofstream out(out_path);
    if (!out) {
        fail("cannot write " + out_path);
    }
    out << json.str();
    std::cerr << "wrote " << out_path << "\n";
    return 0;
}
