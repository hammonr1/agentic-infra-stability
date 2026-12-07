#!/usr/bin/env python3
"""Utilities for running on a *partially available* A100.

The experiments in this package are designed for a GPU that is shared with
other jobs. Nothing here assumes an exclusive device.

What this module provides
-------------------------
`pick_device`    Chooses the least-loaded visible GPU by free memory, honours
                 CUDA_VISIBLE_DEVICES, and falls back to CPU cleanly.
`MemoryBudget`   Caps this process to a fraction of *currently free* memory
                 (not total), so a co-tenant job is not starved.
`auto_chunk`     Splits a trajectory batch into chunks that fit the budget,
                 halving on CUDA OOM and retrying rather than crashing.
`Checkpoint`     Per-unit resumability: every system/seed writes its own JSON
                 shard, so an interrupted or preempted run resumes where it
                 stopped instead of restarting.
`Timer`          Wall-time accounting per stage for the run report.

Usage sketch
------------
    dev = pick_device(min_free_gb=6)
    budget = MemoryBudget(dev, fraction=0.35)
    for n in auto_chunk(total=2048, item_bytes=..., budget=budget):
        ...
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

try:
    import torch
    HAVE_TORCH = True
except Exception:                                     # pragma: no cover
    torch = None                                      # type: ignore
    HAVE_TORCH = False


# ---------------------------------------------------------------------------
def gpu_inventory() -> List[Dict[str, Any]]:
    """Free/total memory for every visible device, in GiB."""
    if not (HAVE_TORCH and torch.cuda.is_available()):
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        out.append({
            "index": i,
            "name": torch.cuda.get_device_name(i),
            "free_gb": free / 2 ** 30,
            "total_gb": total / 2 ** 30,
            "used_frac": 1.0 - free / total,
        })
    return out


def pick_device(min_free_gb: float = 4.0, verbose: bool = True):
    """Least-loaded visible GPU with enough free memory, else CPU."""
    inv = gpu_inventory()
    if not inv:
        if verbose:
            print("[gpu] no CUDA device visible; running on CPU")
        return torch.device("cpu") if HAVE_TORCH else "cpu"
    inv.sort(key=lambda d: -d["free_gb"])
    best = inv[0]
    if verbose:
        for d in inv:
            print(f"[gpu] cuda:{d['index']} {d['name']} "
                  f"free {d['free_gb']:.1f}/{d['total_gb']:.1f} GiB "
                  f"({100*d['used_frac']:.0f}% in use by others)")
    if best["free_gb"] < min_free_gb:
        print(f"[gpu] best device has only {best['free_gb']:.1f} GiB free "
              f"(< {min_free_gb}); falling back to CPU")
        return torch.device("cpu")
    if verbose:
        print(f"[gpu] selected cuda:{best['index']}")
    return torch.device(f"cuda:{best['index']}")


@dataclass
class MemoryBudget:
    """Cap this process at a fraction of memory that is free *right now*."""

    device: Any
    fraction: float = 0.35
    reserve_gb: float = 1.0
    _cap_bytes: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if not (HAVE_TORCH and str(self.device).startswith("cuda")):
            self._cap_bytes = 0
            return
        idx = int(str(self.device).split(":")[-1])
        free, _ = torch.cuda.mem_get_info(idx)
        usable = max(0.0, free - self.reserve_gb * 2 ** 30)
        self._cap_bytes = int(self.fraction * usable)
        print(f"[gpu] budget {self._cap_bytes/2**30:.2f} GiB "
              f"({100*self.fraction:.0f}% of {usable/2**30:.2f} GiB free, "
              f"{self.reserve_gb:.1f} GiB reserved for co-tenants)")
        try:
            torch.cuda.set_per_process_memory_fraction(
                min(0.95, self.fraction), idx)
        except Exception:
            pass

    @property
    def cap_bytes(self) -> int:
        return self._cap_bytes

    def max_items(self, item_bytes: int, floor: int = 1) -> int:
        if self._cap_bytes <= 0 or item_bytes <= 0:
            return max(floor, 256)
        return max(floor, int(self._cap_bytes // max(item_bytes, 1)))


def auto_chunk(total: int, item_bytes: int, budget: MemoryBudget,
               start: Optional[int] = None) -> Iterator[int]:
    """Yield chunk sizes that fit the budget; caller halves on OOM via `retry_oom`."""
    n = start or budget.max_items(item_bytes)
    n = max(1, min(n, total))
    done = 0
    while done < total:
        step = min(n, total - done)
        yield step
        done += step


def retry_oom(fn: Callable[[int], Any], n0: int, min_n: int = 1) -> Any:
    """Call fn(n), halving n on CUDA OOM until it succeeds or n < min_n."""
    n = n0
    while n >= min_n:
        try:
            return fn(n)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if HAVE_TORCH:
                torch.cuda.empty_cache()
            n //= 2
            print(f"[gpu] OOM (co-tenant pressure); retrying with batch {n}")
    raise RuntimeError("could not fit even the minimum batch; free GPU memory")


# ---------------------------------------------------------------------------
class Checkpoint:
    """One JSON shard per unit of work, so preemption costs at most one unit."""

    def __init__(self, root: Path, name: str) -> None:
        self.dir = Path(root) / name
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(key))
        return self.dir / f"{safe}.json"

    def has(self, key: str) -> bool:
        return self._path(key).exists()

    def load(self, key: str) -> Optional[Dict]:
        p = self._path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except Exception:
            return None

    def save(self, key: str, value: Dict) -> None:
        tmp = self._path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(self._path(key))

    def all(self) -> List[Dict]:
        out = []
        for p in sorted(self.dir.glob("*.json")):
            try:
                out.append(json.loads(p.read_text()))
            except Exception:
                pass
        return out

    def run(self, key: str, fn: Callable[[], Dict], verbose: bool = True) -> Dict:
        cached = self.load(key)
        if cached is not None:
            if verbose:
                print(f"  [resume] {key} already done")
            return cached
        value = fn()
        self.save(key, value)
        return value


@contextmanager
def Timer(label: str, sink: Optional[Dict[str, float]] = None):
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    print(f"[time] {label}: {dt:.1f}s")
    if sink is not None:
        sink[label] = dt


def environment_report() -> Dict[str, Any]:
    import platform
    import numpy as np
    rep: Dict[str, Any] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
    }
    try:
        import scipy
        rep["scipy"] = scipy.__version__
    except Exception:
        rep["scipy"] = None
    if HAVE_TORCH:
        rep["torch"] = torch.__version__
        rep["cuda_available"] = torch.cuda.is_available()
        rep["gpus"] = gpu_inventory()
    return rep


__all__ = ["pick_device", "MemoryBudget", "auto_chunk", "retry_oom",
           "Checkpoint", "Timer", "gpu_inventory", "environment_report"]
