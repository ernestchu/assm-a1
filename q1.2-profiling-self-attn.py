import math
import time
import gc
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torchtnt.utils.flops import FlopTensorDispatchMode
from tqdm.auto import tqdm


import matplotlib.pyplot as plt

import seaborn as sns
sns.set_theme()
sns.set_style("whitegrid")

from myutils import set_seed
set_seed()


D_MODEL = 64
N_HEADS = 4
D_K = D_MODEL // N_HEADS
D_V = D_MODEL // N_HEADS

# Sequence lengths to test
SEQ_LENS = [10, 100, 1_000, 10_000]

# Trials per length (more trials at smaller n so error bars shrink)
TRIALS_PER_LEN: Dict[int, int] = {
    10: 2,
    100: 2,
    1_000: 2,
    10_000: 2,
}

# Warmup runs before timing (helps stabilize CUDA timing)
WARMUP = 2

def standard_error(x: np.ndarray) -> float:
    """Standard Error of the Mean."""
    if x.size <= 1:
        return 0.0
    return float(np.std(x, ddof=1) / math.sqrt(x.size))

def reset_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


@dataclass
class RunStats:
    times_ms: List[float]
    mem_mb: List[float]
    flops_g: List[float]
    # Means and SE
    mean_time: float = 0.0
    se_time: float = 0.0
    mean_mem: float = 0.0
    se_mem: float = 0.0
    mean_flops: float = 0.0
    se_flops: float = 0.0

    def finalize(self):
        t = np.array(self.times_ms, dtype=np.float64)
        m = np.array(self.mem_mb, dtype=np.float64)
        f = np.array(self.flops_g, dtype=np.float64)
        self.mean_time, self.se_time = float(t.mean()), standard_error(t)
        self.mean_mem, self.se_mem = float(np.nanmean(m)), standard_error(m[~np.isnan(m)])
        self.mean_flops, self.se_flops = float(f.mean()), standard_error(f)

def scaled_dot_product_attention(x: torch.Tensor,
                                 Wq: torch.Tensor,
                                 Wk: torch.Tensor,
                                 Wv: torch.Tensor,
                                 Wo: torch.Tensor,
                                 n_heads: int) -> torch.Tensor:
    n, d_model = x.shape
    d_k = d_model // n_heads
    d_v = d_k

    # Linear projections
    Q = x @ Wq  # (n, d_model)
    K = x @ Wk
    V = x @ Wv

    def split_heads(t):
        return t.view(n, n_heads, d_k).transpose(0, 1)  # (h, n, d_k)

    Qh, Kh, Vh = map(split_heads, (Q, K, V))

    # Scaled dot-product attention per head
    scale = 1.0 / math.sqrt(d_k)
    scores = (Qh @ Kh.transpose(-2, -1)) * scale
    probs = F.softmax(scores, dim=-1)
    out_heads = probs @ Vh
    out = out_heads.transpose(0, 1).contiguous().view(n, d_model)  # (n, d_model)
    return out @ Wo  # (n, d_model)


class Attn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.Wq = torch.nn.Parameter(torch.randn(D_MODEL, D_MODEL))
        self.Wk = torch.nn.Parameter(torch.randn(D_MODEL, D_MODEL))
        self.Wv = torch.nn.Parameter(torch.randn(D_MODEL, D_MODEL))
        self.Wo = torch.nn.Parameter(torch.randn(D_MODEL, D_MODEL))

    def forward(self, x):
        return scaled_dot_product_attention(x, self.Wq, self.Wk, self.Wv, self.Wo, N_HEADS)


def run_once(n: int,
             device: torch.device,
             dtype: torch.dtype) -> Tuple[float, float, float]:
    x = torch.randn(n, D_MODEL, device=device, dtype=dtype)
    attn = Attn().to(device=device, dtype=dtype)

    reset_gpu_memory()

    # Warmup one quick pass to ensure kernels are initialized
    with torch.inference_mode():
        y = attn(x)
        torch.cuda.synchronize()

    # Timed pass
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.inference_mode(), FlopTensorDispatchMode(attn) as ftdm:
        y = attn(x)
        torch.cuda.synchronize()

        t1 = time.perf_counter()
        time_ms = (t1 - t0) * 1e3

        flops_forward = ftdm.flop_counts['']['matmul.default']

    # Peak memory
    mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    flops = flops_forward / 1e9  # GFLOPs

    del x, attn, y
    reset_gpu_memory()
    gc.collect()

    return time_ms, mem_mb, flops


def profile_lengths(device: torch.device,
                    lengths: List[int],
                    trials_map: Dict[int, int]) -> Dict[int, RunStats]:
    results: Dict[int, RunStats] = {}

    dtype = torch.float32

    pbar = tqdm(lengths)
    for n in pbar:
        pbar.set_description(f"n={n} on {device}, dtype={dtype}")
        times, mems, flops = [], [], []
        # Light warmup per length
        for _ in range(WARMUP):
            run_once(n, device, dtype)

        n_trials = trials_map.get(n, 20)
        for t in tqdm(range(n_trials), leave=False, desc="Trials"):
            t_ms, mb, gflops = run_once(n, device, dtype)
            times.append(t_ms)
            mems.append(mb)
            flops.append(gflops)

        stats = RunStats(times_ms=times, mem_mb=mems, flops_g=flops)
        stats.finalize()
        results[n] = stats

    return results


# Plotting
def plot_with_errorbars(ax, xs, mean_cpu, se_cpu, mean_gpu, se_gpu, ylabel, title):
    mean_cpu += 1e-3 # avoid zero for log scale
    mean_gpu += 1e-3 # avoid zero for log scale
    line_cpu, = ax.plot(xs, mean_cpu, 'r-')
    fill_cpu =  ax.fill_between(xs, mean_cpu - se_cpu, mean_cpu + se_cpu, color='b', alpha=0.2)
    line_gpu, = ax.plot(xs, mean_gpu, 'b--')
    fill_gpu =  ax.fill_between(xs, mean_gpu - se_gpu, mean_gpu + se_gpu, color='r', alpha=0.2)
    ax.margins(x=0)

    ax.set_xscale('log')
    ax.set_xlabel("Sequence length")
    ax.set_yscale('log')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend([(line_cpu, fill_cpu), (line_gpu, fill_gpu)], ['CPU (mean ± SE)', 'GPU (mean ± SE)'])


def make_plots(cpu_results: Dict[int, RunStats], gpu_results: Dict[int, RunStats]):
    xs = sorted(set(cpu_results.keys()) | set(gpu_results.keys()))

    def arr(d, attr):
        return np.array([getattr(d[x], attr) if x in d else np.nan for x in xs], dtype=np.float64)

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    # Time
    plot_with_errorbars(
        axs[0],
        xs,
        arr(cpu_results, "mean_time"), arr(cpu_results, "se_time"),
        arr(gpu_results, "mean_time"), arr(gpu_results, "se_time"),
        ylabel="Wall-clock time (ms)",
        title="Self-Attention Runtime"
    )

    # Memory
    plot_with_errorbars(
        axs[1],
        xs,
        arr(cpu_results, "mean_mem"), arr(cpu_results, "se_mem"),
        arr(gpu_results, "mean_mem"), arr(gpu_results, "se_mem"),
        ylabel="Peak memory (MB)",
        title="Self-Attention Peak Memory"
    )

    # FLOPs
    plot_with_errorbars(
        axs[2],
        xs,
        arr(cpu_results, "mean_flops"), arr(cpu_results, "se_flops"),
        arr(gpu_results, "mean_flops"), arr(gpu_results, "se_flops"),
        ylabel="GFLOPs",
        title="Self-Attention Computation (GFLOPs)"
    )

    plt.tight_layout()
    plt.savefig("q1.2.pdf")


def main():
    cpu_device = torch.device("cpu")
    gpu_device = torch.device("cuda")

    # CPU run
    print("\n--- CPU run ---")
    cpu_results = profile_lengths(cpu_device, SEQ_LENS, TRIALS_PER_LEN)

    print("\n--- GPU run ---")
    gpu_results = profile_lengths(gpu_device, SEQ_LENS, TRIALS_PER_LEN)

    make_plots(cpu_results, gpu_results)

    def line(kind, res):
        for n in sorted(res.keys()):
            st = res[n]
            print(f"{kind} n={n:>5d} | time: {st.mean_time:8.2f} ± {st.se_time:5.2f} ms | "
                  f"mem: {st.mean_mem:8.2f} ± {st.se_mem:5.2f} MB | "
                  f"GFLOPs: {st.mean_flops:8.2f} ± {st.se_flops:5.2f}")

    line("CPU", cpu_results)
    line("GPU", gpu_results)

if __name__ == "__main__":
    main()

