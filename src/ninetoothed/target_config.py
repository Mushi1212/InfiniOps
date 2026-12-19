"""Platform-aware schedule helpers for NineToothed AOT operator builds.

Avoids hardcoding single-vendor warp counts or tile sizes by querying the active
Triton compilation target (`backend`, `warp_size`) and deriving portable thread
counts, warp counts, and pipeline stages for NVIDIA (wave32), MetaX (wave64),
Hygon/ROCm (wave64), and other CUDA-compatible accelerators.
"""

from __future__ import annotations


def detect_target() -> tuple[str, int]:
    """Return ``(backend, warp_size)`` for the active Triton GPU target."""
    try:
        from triton.runtime.driver import driver

        target = driver.active.get_current_target()
        backend = str(getattr(target, "backend", "cuda") or "cuda").lower()
        warp_size = int(getattr(target, "warp_size", 32) or 32)
        return backend, warp_size
    except Exception:
        return "cuda", 32


def _nearest_pow2(value: int, *, min_val: int = 1, max_val: int = 16) -> int:
    value = max(min_val, min(max_val, value))
    p = 1
    while p * 2 <= value:
        p *= 2
    return p


def warps_for_threads(
    target_threads: int,
    *,
    warp_size: int | None = None,
    min_warps: int = 1,
    max_warps: int = 16,
) -> int:
    """Compute a power-of-two ``num_warps`` achieving ``target_threads``."""
    if warp_size is None:
        _, warp_size = detect_target()
    raw = max(1, target_threads // max(1, warp_size))
    return _nearest_pow2(raw, min_val=min_warps, max_val=max_warps)


def rms_norm_num_warps(block_size: int, *, warp_size: int | None = None) -> int:
    """Return ``num_warps`` for row-wise RMSNorm / FusedAddRmsNorm.

    Targets ~8 elements/thread (~512 threads for BS=4096) to prevent register
    spilling across both wave32 (NVIDIA) and wave64 (MetaX/Hygon) GPUs.
    """
    if warp_size is None:
        _, warp_size = detect_target()
    target_threads = 512 if block_size >= 4096 else 256
    return warps_for_threads(
        target_threads, warp_size=warp_size, min_warps=1, max_warps=16
    )


def softmax_num_warps(block_size: int, *, warp_size: int | None = None) -> int:
    """Return ``num_warps`` for single-pass vectorized Softmax.

    On wave64 GPUs (MetaX/Hygon), 1 warp (64 threads) for BS<=2048 avoids
    cross-warp shared-memory reduction barriers. On wave32 GPUs (NVIDIA),
    4 warps (128 threads) for BS<=2048 and 8 warps (256 threads) for BS=4096
    keep register pressure low and SM occupancy high.
    """
    if warp_size is None:
        _, warp_size = detect_target()
    if warp_size >= 64:
        return 1 if block_size <= 2048 else 2
    return 4 if block_size <= 2048 else 8


def conv2d_schedule(
    *, backend: str | None = None, warp_size: int | None = None
) -> tuple[int, int, int, int, int]:
    """Return ``(block_m, block_n, block_k, num_warps, num_stages)`` for Conv2d.

    - MetaX (``maca``): ``(64, 64, 32, 4, 1)`` — matches C500 shared-memory
      and register budgets without spilling.
    - NVIDIA / CUDA-compat (``cuda``): ``(128, 128, 32, 4, 3)`` — leverages
      multi-stage async copy pipelining on Ampere/Hopper Tensor Cores.
    - ROCm / Hygon / other wave64: ``(64, 64, 32, 4, 2)``.
    """
    if backend is None or warp_size is None:
        det_backend, det_warp = detect_target()
        backend = backend or det_backend
        warp_size = warp_size or det_warp
    backend = backend.lower()
    if backend == "maca":
        return (64, 64, 32, 4, 1)
    if backend == "cuda" and warp_size == 32:
        return (128, 128, 32, 4, 3)
    return (64, 64, 32, 4, 2)


def chunk_delta_schedule() -> tuple[int, int, int]:
    """Return factor warps, recurrence warps and columns per state tile."""
    # Spread the persistent state over more lanes than the panel solve.
    # Limit the recurrence to eight warps on both wave32 and wave64.
    return warps_for_threads(256), warps_for_threads(512, max_warps=8), 32


def causal_conv_schedule() -> tuple[int, int]:
    """Process eight contiguous half-precision channels per thread."""
    return 512, warps_for_threads(64)


def recurrent_delta_schedule() -> tuple[int, int]:
    """Use a single native warp to avoid cross-warp norm reductions."""
    return 16, 1


def bilinear_schedule() -> tuple[int, int]:
    """Return output elements per tile and warps per workgroup."""
    return 256, warps_for_threads(256)
