#!/usr/bin/env python3
"""Same-host CPU BP+OSD and NVIDIA cudaq-qec baselines.

The parity checks are the published bivariate bicycle construction. This
process never loads a WarpQEC solver source file. Multi-core timing uses one
OS process per physical core so the Python GIL cannot serialize the batch.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

CODE_MAGIC = 0x31304242
PAIR_MAGIC = 0x31525057
WILSON_Z = 1.959963984540054
PAIRED_SHOTS = 100_000
LATENCY_P = 0.003


def circulant(exponents: list[tuple[int, int]], ell: int, em: int) -> np.ndarray:
    block = ell * em
    out = np.zeros((block, block), dtype=np.uint8)
    for j in range(em):
        for i in range(ell):
            row = i + ell * j
            for shift_x, shift_y in exponents:
                col = (i + shift_x) % ell + ell * ((j + shift_y) % em)
                out[row, col] ^= 1
    return out


def rref(matrix: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    work = matrix.copy()
    rows, cols = work.shape
    pivots: list[tuple[int, int]] = []
    row = 0
    for col in range(cols):
        candidates = np.flatnonzero(work[row:, col])
        if candidates.size == 0:
            continue
        pivot = int(candidates[0]) + row
        if pivot != row:
            work[[row, pivot]] = work[[pivot, row]]
        for other in range(rows):
            if other != row and work[other, col]:
                work[other] ^= work[row]
        pivots.append((row, col))
        row += 1
        if row == rows:
            break
    return work, pivots


def kernel_basis(matrix: np.ndarray) -> np.ndarray:
    reduced, pivots = rref(matrix)
    pivot_col = {col: row for row, col in pivots}
    width = matrix.shape[1]
    basis: list[np.ndarray] = []
    for free_col in range(width):
        if free_col in pivot_col:
            continue
        vector = np.zeros(width, dtype=np.uint8)
        vector[free_col] = 1
        for col, row in pivot_col.items():
            if reduced[row, free_col]:
                vector[col] ^= 1
        basis.append(vector)
    return np.vstack(basis) if basis else np.zeros((0, width), dtype=np.uint8)


def quotient_basis(kernel: np.ndarray, stabilizer: np.ndarray) -> np.ndarray:
    if kernel.size == 0:
        return kernel
    reduced, pivots = rref(stabilizer)
    folded: list[np.ndarray] = []
    for vector in kernel:
        acc = vector.copy()
        for row, col in pivots:
            if acc[col]:
                acc ^= reduced[row]
        if np.any(acc):
            folded.append(acc)
    if not folded:
        return np.zeros((0, stabilizer.shape[1]), dtype=np.uint8)
    cleaned, pivots = rref(np.vstack(folded))
    return cleaned[: len(pivots)].astype(np.uint8)


def bicycle(ell: int, em: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return Hx, Hz, Lx, Lz for the Gross bivariate bicycle code."""
    block_a = circulant([(3, 0), (0, 1), (0, 2)], ell, em)
    block_b = circulant([(0, 3), (1, 0), (2, 0)], ell, em)
    hx = np.hstack((block_a, block_b))
    hz = np.hstack((block_b.T, block_a.T))
    lx = quotient_basis(kernel_basis(hz), hx)
    lz = quotient_basis(kernel_basis(hx), hz)
    return hx, hz, lx, lz


def csr_of(matrix: np.ndarray) -> tuple[list[int], list[int]]:
    row_ptr = [0]
    cols: list[int] = []
    for row in matrix:
        cols.extend(int(index) for index in np.flatnonzero(row))
        row_ptr.append(len(cols))
    return row_ptr, cols


def write_code(path: Path, checks: np.ndarray, logicals: np.ndarray) -> None:
    row_ptr, cols = csr_of(checks)
    payload = bytearray()
    payload += struct.pack("<IIIII", CODE_MAGIC, checks.shape[1], checks.shape[0], logicals.shape[0], len(cols))
    payload += struct.pack("<" + "i" * len(row_ptr), *row_ptr)
    payload += struct.pack("<" + "i" * len(cols), *cols)
    payload += logicals.astype(np.uint8).tobytes()
    path.write_bytes(payload)


def pack_bits(bits: np.ndarray) -> np.ndarray:
    shots, width = bits.shape
    words = (width + 63) // 64
    out = np.zeros((shots, words), dtype=np.uint64)
    for index in range(width):
        column = bits[:, index].astype(np.uint64)
        out[:, index // 64] |= column << np.uint64(index % 64)
    return out


def write_pair(path: Path, name: str, checks: np.ndarray, probability: float, seed: int, shots: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    errors = (rng.random((shots, checks.shape[1])) < probability).astype(np.uint8)
    syndromes = (errors @ checks.T) & 1
    raw_name = name.encode()
    header = struct.pack("<II", PAIR_MAGIC, len(raw_name)) + raw_name
    header += struct.pack("<IIII", checks.shape[1], checks.shape[0], 0, shots)
    header += struct.pack("<f", np.float32(probability))
    header += struct.pack("<Q", seed)
    path.write_bytes(header + pack_bits(syndromes).tobytes() + pack_bits(errors).tobytes())
    return errors


def wilson(fails: int, shots: int) -> tuple[float, float, float]:
    n = float(shots)
    phat = fails / n
    z2 = WILSON_Z * WILSON_Z
    den = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / den
    margin = WILSON_Z * np.sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n)) / den
    return phat, max(0.0, center - margin), min(1.0, center + margin)


def physical_cpus() -> list[int]:
    chosen: list[int] = []
    seen: set[tuple[str, str]] = set()
    root = Path("/sys/devices/system/cpu")
    if not root.exists():
        return [0]
    for entry in sorted(root.glob("cpu[0-9]*"), key=lambda item: int(item.name[3:])):
        core = entry / "topology" / "core_id"
        package = entry / "topology" / "physical_package_id"
        if not core.exists():
            continue
        key = (package.read_text().strip() if package.exists() else "0", core.read_text().strip())
        if key not in seen:
            seen.add(key)
            chosen.append(int(entry.name[3:]))
    return chosen or [0]


def lscpu_map() -> dict[str, str]:
    completed = subprocess.run(["lscpu"], check=False, capture_output=True, text=True)
    info: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            info[key.strip()] = value.strip()
    return info


def nvidia_query() -> dict[str, str]:
    fields = ",".join(
        [
            "name",
            "driver_version",
            "memory.total",
            "persistence_mode",
            "pstate",
            "clocks.gr",
            "clocks.max.gr",
            "clocks.sm",
            "clocks.max.sm",
            "clocks.applications.gr",
            "clocks.applications.sm",
            "clocks_throttle_reasons.active",
        ]
    )
    completed = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
        check=False,
        capture_output=True,
        text=True,
    )
    nvcc = subprocess.run(["nvcc", "--version"], check=False, capture_output=True, text=True)
    header = subprocess.run(["nvidia-smi"], check=False, capture_output=True, text=True)
    cuda_line = ""
    for line in header.stdout.splitlines()[:4]:
        if "CUDA Version" in line:
            cuda_line = line.strip()
    values = [item.strip() for item in completed.stdout.split(",")]
    keys = fields.split(",")
    report = {key: values[index] if index < len(values) else "" for index, key in enumerate(keys)}
    report["cuda_header"] = cuda_line
    report["nvcc"] = next((line.strip() for line in nvcc.stdout.splitlines() if "release" in line), "")
    return report


def prepare(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    specs = (("bb_72_12_6", 6, 6), ("bb_144_12_12", 12, 6))
    for name, ell, em in specs:
        _hx, hz, _lx, lz = bicycle(ell, em)
        write_code(out / f"{name}.bin", hz, lz)
        for probability, seed in ((0.005, 20261207005), (0.007, 20261207007)):
            tag = "p005" if probability == 0.005 else "p007"
            write_pair(out / f"paired_100k_{tag}_{name}.bin", name, hz, probability, seed, PAIRED_SHOTS)
    print("prepared", out, flush=True)


_STATE: dict[str, object] = {}
_TICKET: mp.Value | None = None


def _init_worker(pcm: bytes, shape: tuple[int, int], prior: float, method: str, order: int, cpus: list[int], ticket: mp.Value) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    with ticket.get_lock():
        index = int(ticket.value)
        ticket.value += 1
    if cpus:
        os.sched_setaffinity(0, {cpus[index % len(cpus)]})
    matrix = np.frombuffer(pcm, dtype=np.uint8).reshape(shape).copy()
    from ldpc import BpOsdDecoder

    _STATE["decoder"] = BpOsdDecoder(
        matrix,
        error_rate=prior,
        max_iter=50,
        bp_method="ms",
        osd_method=method,
        osd_order=order,
        omp_thread_count=1,
    )
    _STATE["nvars"] = shape[1]


def _decode_block(block: np.ndarray) -> np.ndarray:
    decoder = _STATE["decoder"]
    width = int(_STATE["nvars"])
    out = np.zeros((block.shape[0], width), dtype=np.uint8)
    for index in range(block.shape[0]):
        out[index] = np.asarray(decoder.decode(block[index]), dtype=np.uint8)
    return out


class PoolDecoder:
    """A warm process pool. Each worker owns one BP+OSD decoder."""

    def __init__(self, checks: np.ndarray, prior: float, method: str, order: int, cpus: list[int]) -> None:
        self.checks = checks
        self.cpus = cpus
        self._ticket = mp.Value("i", 0)
        context = mp.get_context("fork")
        self.pool = context.Pool(
            processes=len(cpus),
            initializer=_init_worker,
            initargs=(checks.tobytes(), checks.shape, prior, method, order, cpus, self._ticket),
        )

    def decode(self, syndromes: np.ndarray) -> np.ndarray:
        if syndromes.shape[0] == 0:
            return np.zeros((0, self.checks.shape[1]), dtype=np.uint8)
        chunks = np.array_split(syndromes, min(len(self.cpus), syndromes.shape[0]))
        parts = self.pool.map(_decode_block, chunks)
        return np.vstack(parts)

    def close(self) -> None:
        self.pool.close()
        self.pool.join()


def make_ldpc(checks: np.ndarray, prior: float, method: str, order: int) -> object:
    os.environ["OMP_NUM_THREADS"] = "1"
    from ldpc import BpOsdDecoder

    return BpOsdDecoder(
        checks,
        error_rate=prior,
        max_iter=50,
        bp_method="ms",
        osd_method=method,
        osd_order=order,
        omp_thread_count=1,
    )


def decode_one_core(decoder: object, syndromes: np.ndarray) -> np.ndarray:
    if syndromes.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    first = np.asarray(decoder.decode(syndromes[0]), dtype=np.uint8)
    out = np.zeros((syndromes.shape[0], first.shape[0]), dtype=np.uint8)
    out[0] = first
    for index in range(1, syndromes.shape[0]):
        out[index] = np.asarray(decoder.decode(syndromes[index]), dtype=np.uint8)
    return out


def score(corrections: np.ndarray, planted: np.ndarray, syndromes: np.ndarray, checks: np.ndarray, logicals: np.ndarray) -> dict[str, float]:
    predicted_syn = (corrections @ checks.T) & 1
    annihilated = int(np.all(predicted_syn == syndromes, axis=1).sum())
    if logicals.size:
        truth = (planted @ logicals.T) & 1
        guessed = (corrections @ logicals.T) & 1
        fails = int(np.any(truth != guessed, axis=1).sum())
    else:
        fails = 0
    rate, low, high = wilson(fails, corrections.shape[0])
    return {
        "shots": int(corrections.shape[0]),
        "logical_failures": fails,
        "annihilated": annihilated,
        "ler": rate,
        "wilson95_low": low,
        "wilson95_high": high,
        "annihilation_pct": 100.0 * annihilated / corrections.shape[0],
    }


def read_proc() -> tuple[int, int]:
    parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    values = [int(item) for item in parts]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return idle, sum(values)


def bsc(checks: np.ndarray, shots: int, probability: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(seed))
    planted = (rng.random((shots, checks.shape[1])) < probability).astype(np.uint8)
    syndromes = (planted @ checks.T) & 1
    return planted, syndromes.astype(np.uint8)


def time_call(function, repeats: int) -> float:
    for _ in range(2):
        function()
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    return time.perf_counter() - start


def cpu_rows(checks: np.ndarray, logicals: np.ndarray, cpus: list[int]) -> tuple[list[dict], dict]:
    planted, syndromes = bsc(checks, 65536, LATENCY_P, 20261207)
    rows: list[dict] = []
    small = [1, 4, 8, 16, 32, 64, 210, 4096]
    utilization: dict[str, float] = {}
    for method, order in (("osd_cs", 4), ("osd_0", 0)):
        single = make_ldpc(checks, LATENCY_P, method, order)
        for batch in small:
            view = syndromes[:batch]
            wall = time_call(lambda view=view: decode_one_core(single, view), 20)
            rows.append(batch_record("cpu_1", method, order, batch, 20, wall))
        wall_10k = time_call(lambda: decode_one_core(single, syndromes[:10000]), 1)
        rows.append(batch_record("cpu_1", method, order, 10000, 1, wall_10k, measured_batch=65536, note="10000 measured shots"))
        pool = PoolDecoder(checks, LATENCY_P, method, order, cpus)
        try:
            for batch in small:
                view = syndromes[:batch]
                wall = time_call(lambda view=view: pool.decode(view), 20)
                rows.append(batch_record("cpu_all", method, order, batch, 20, wall))
            probe = time_call(lambda: pool.decode(syndromes[:2048]), 1)
            estimate = probe / 2048.0 * 65536.0
            if estimate < 30.0:
                idle0, total0 = read_proc()
                start = time.perf_counter()
                pool.decode(syndromes)
                wall = time.perf_counter() - start
                idle1, total1 = read_proc()
                busy = 1.0 - (idle1 - idle0) / (total1 - total0) if total1 > total0 else 0.0
                logical = os.cpu_count() or len(cpus)
                utilization[method] = {
                    "machine_busy_fraction": busy,
                    "busy_cores": busy * logical,
                    "physical_cores": len(cpus),
                    "logical_cpus": logical,
                    "wall_s": wall,
                }
                rows.append(batch_record("cpu_all", method, order, 65536, 1, wall))
            else:
                rows.append(
                    {
                        "backend": "cpu_all",
                        "method": method,
                        "osd_order": order,
                        "batch": 65536,
                        "ran": False,
                        "probe_2048_s": probe,
                        "projected_s": estimate,
                        "note": "projected wall is at least 30s; full batch was not run",
                    }
                )
        finally:
            pool.close()
    del planted, logicals
    return rows, utilization


def batch_record(backend: str, method: str, order: int, batch: int, repeats: int, wall: float, measured_batch: int | None = None, note: str = "") -> dict:
    shots = batch * repeats
    return {
        "backend": backend,
        "method": method,
        "osd_order": order,
        "batch": measured_batch or batch,
        "measured_shots": shots,
        "repeats": repeats,
        "wall_s": wall,
        "shots_per_s": shots / wall if wall > 0 else 0.0,
        "us_per_shot": wall / shots * 1e6 if shots else 0.0,
        "batch_wall_us": wall / repeats * 1e6,
        "note": note,
    }


def load_pair_errors(path: Path, checks: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
    blob = path.read_bytes()
    magic, name_len = struct.unpack_from("<II", blob)
    if magic != PAIR_MAGIC:
        raise RuntimeError(f"bad pair magic in {path}")
    offset = 8 + name_len
    _nvars, _nchecks, _nobs, shots = struct.unpack_from("<IIII", blob, offset)
    offset += 16
    probability = struct.unpack_from("<f", blob, offset)[0]
    offset += 4
    seed = struct.unpack_from("<Q", blob, offset)[0]
    # The packed body is regenerated from the same seed so both scorers share the bits.
    del blob
    planted, syndromes = bsc(checks, shots, float(probability), int(seed))
    return planted, syndromes, float(probability), int(seed)


def paired_cpu(checks: np.ndarray, logicals: np.ndarray, directory: Path, name: str, cpus: list[int]) -> list[dict]:
    rows = []
    for tag in ("p005", "p007"):
        path = directory / f"paired_100k_{tag}_{name}.bin"
        planted, syndromes, probability, seed = load_pair_errors(path, checks)
        for method, order in (("osd_cs", 4), ("osd_0", 0)):
            pool = PoolDecoder(checks, probability, method, order, cpus)
            try:
                start = time.perf_counter()
                corrections = pool.decode(syndromes)
                wall = time.perf_counter() - start
            finally:
                pool.close()
            row = score(corrections, planted, syndromes, checks, logicals)
            row.update({"backend": "cpu_all", "method": method, "osd_order": order, "code": name, "p": probability, "seed": seed, "wall_s": wall})
            rows.append(row)
            print(f"paired cpu {name} {method} p={probability:.3f} fails={row['logical_failures']}", flush=True)
    return rows


def cudaq_decoder(checks: np.ndarray, logicals: np.ndarray, probability: float, batch: int) -> tuple[object, dict]:
    import cudaq_qec as qec

    attempts = [
        {"use_osd": True, "osd_method": 3, "osd_order": 4, "bp_method": 1, "max_iterations": 50, "use_sparsity": True, "bp_batch_size": min(batch, 4096), "error_rate": probability},
        {"use_osd": True, "osd_method": 3, "osd_order": 4, "bp_method": 1, "max_iterations": 50, "use_sparsity": True, "bp_batch_size": min(batch, 1024), "error_rate": probability},
        {"use_osd": True, "osd_method": 1, "osd_order": 0, "bp_method": 1, "max_iterations": 50, "use_sparsity": True, "bp_batch_size": min(batch, 1024), "error_rate": probability},
    ]
    last = "nv-qldpc-decoder was not constructed"
    for config in attempts:
        try:
            decoder = qec.get_decoder("nv-qldpc-decoder", checks, O=logicals, output="errors", **config)
            return decoder, config
        except Exception as exc:  # noqa: BLE001 - the installed wheel's constructor is version-dependent
            last = f"{type(exc).__name__}: {exc}"
    raise RuntimeError(last)


def cudaq_decode(decoder: object, syndromes: np.ndarray) -> np.ndarray:
    result = decoder.decode_batch(syndromes)
    matrix = np.asarray(result.result)
    if matrix.dtype != np.uint8:
        matrix = (matrix > 0.5).astype(np.uint8)
    return matrix


def cudaq_rows(checks: np.ndarray, logicals: np.ndarray, name: str, directory: Path) -> tuple[list[dict], list[dict], str]:
    import cudaq_qec as qec

    version = getattr(qec, "__version__", "unknown")
    planted, syndromes = bsc(checks, 65536, LATENCY_P, 20261207)
    rows: list[dict] = []
    config_used: dict = {}
    for batch in (1, 4, 8, 16, 32, 64, 210, 4096, 65536):
        decoder, config_used = cudaq_decoder(checks, logicals, LATENCY_P, batch)
        view = syndromes[:batch]

        def run(view=view, decoder=decoder) -> None:
            cudaq_decode(decoder, view)

        repeats = 20 if batch <= 210 else 3
        wall = time_call(run, repeats)
        row = batch_record("cudaq_qec", "nv-qldpc-decoder", int(config_used.get("osd_order", -1)), batch, repeats, wall)
        row["config"] = config_used
        row["code"] = name
        rows.append(row)
        print(f"cudaq {name} B={batch} wall_us={row['batch_wall_us']:.1f}", flush=True)
    paired_rows = []
    for tag in ("p005", "p007"):
        path = directory / f"paired_100k_{tag}_{name}.bin"
        planted_p, syndromes_p, probability, seed = load_pair_errors(path, checks)
        decoder, config = cudaq_decoder(checks, logicals, probability, min(8192, syndromes_p.shape[0]))
        start = time.perf_counter()
        # Chunk so a plugin with a smaller internal batch still covers every shot.
        parts = []
        chunk = int(config.get("bp_batch_size", 1024)) or 1024
        for begin in range(0, syndromes_p.shape[0], chunk):
            parts.append(cudaq_decode(decoder, syndromes_p[begin : begin + chunk]))
        corrections = np.vstack(parts)
        wall = time.perf_counter() - start
        scored = score(corrections, planted_p, syndromes_p, checks, logicals)
        scored.update({"backend": "cudaq_qec", "code": name, "p": probability, "seed": seed, "wall_s": wall, "config": config})
        paired_rows.append(scored)
        print(f"paired cudaq {name} p={probability:.3f} fails={scored['logical_failures']}", flush=True)
    return rows, paired_rows, version


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("/tmp/warpqec-audit-out"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cudaq", action="store_true")
    parser.add_argument("--check-local", action="store_true")
    args = parser.parse_args()
    if args.check_local:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from services.warpqec_worker.codes import BB_144, BB_72

        for local, ell, em in ((BB_72, 6, 6), (BB_144, 12, 6)):
            _hx, hz, _lx, lz = bicycle(ell, em)
            if not np.array_equal(hz, np.asarray(local.x_sector.checks, dtype=np.uint8)):
                raise SystemExit(f"Hz mismatch {local.code_id}")
            if not np.array_equal(lz, np.asarray(local.x_sector.logicals, dtype=np.uint8)):
                raise SystemExit(f"Lz mismatch {local.code_id}")
        print("code matrices match the worker presets")
        return
    if args.prepare:
        prepare(args.out)
        return
    info = lscpu_map()
    gpu = nvidia_query()
    cpus = physical_cpus()
    hardware = {
        "cpu_model": info.get("Model name", ""),
        "sockets": info.get("Socket(s)", ""),
        "cores_per_socket": info.get("Core(s) per socket", ""),
        "threads_per_core": info.get("Thread(s) per core", ""),
        "logical_cpus": info.get("CPU(s)", ""),
        "ram": info.get("Memory", "") or subprocess.run(["awk", "/MemTotal/ {print $2, $3}", "/proc/meminfo"], capture_output=True, text=True).stdout.strip(),
        "physical_cores_used": len(cpus),
        "gpu": gpu,
    }
    (args.out / "hardware.json").write_text(json.dumps(hardware, indent=2))
    print("hardware", hardware["cpu_model"], "cores", len(cpus), "gpu", gpu.get("name", ""), flush=True)
    codes = {}
    for name, ell, em in (("bb_72_12_6", 6, 6), ("bb_144_12_12", 12, 6)):
        _hx, hz, _lx, lz = bicycle(ell, em)
        codes[name] = (hz, lz)
    document: dict[str, object] = {"hardware": hardware, "cpu": [], "cudaq": [], "paired_cpu": [], "paired_cudaq": [], "cudaq_version": ""}
    if args.cpu:
        for name, (checks, logicals) in codes.items():
            rows, utilization = cpu_rows(checks, logicals, cpus)
            for row in rows:
                row["code"] = name
            document["cpu"].extend(rows)
            document.setdefault("cpu_utilization", {})[name] = utilization
            document["paired_cpu"].extend(paired_cpu(checks, logicals, args.out, name, cpus))
            print(f"cpu done {name}", flush=True)
    if args.cudaq:
        try:
            for name, (checks, logicals) in codes.items():
                rows, paired, version = cudaq_rows(checks, logicals, name, args.out)
                document["cudaq"].extend(rows)
                document["paired_cudaq"].extend(paired)
                document["cudaq_version"] = version
        except Exception as exc:  # noqa: BLE001 - a missing wheel must not erase the CPU result
            document["cudaq_error"] = f"{type(exc).__name__}: {exc}"
            print("cudaq failed", document["cudaq_error"], flush=True)
    (args.out / "competitors.json").write_text(json.dumps(document, indent=2))
    print("wrote", args.out / "competitors.json", flush=True)


if __name__ == "__main__":
    main()
