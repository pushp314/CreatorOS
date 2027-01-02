"""Resource Manager — single-heavy-model discipline, Eco-Cap memory checks, caching & cancellation."""

from __future__ import annotations

import gc
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


@dataclass(frozen=True)
class ExecutionProfile:
    name: str
    max_memory_gb: float
    min_free_ram_gb: float
    cpu_threads: int
    cooldown_s: float = 0.0


PROFILES: Dict[str, ExecutionProfile] = {
    "eco_4gb": ExecutionProfile("eco_4gb", max_memory_gb=4.0, min_free_ram_gb=2.0, cpu_threads=2, cooldown_s=0.5),
    "balanced_6gb": ExecutionProfile("balanced_6gb", max_memory_gb=6.0, min_free_ram_gb=1.5, cpu_threads=4, cooldown_s=0.2),
    "fast_8gb": ExecutionProfile("fast_8gb", max_memory_gb=8.0, min_free_ram_gb=1.0, cpu_threads=6, cooldown_s=0.0),
}


def read_macos_free_memory_mb() -> Optional[float]:
    """Return reclaimable (free + inactive) RAM in MB from `vm_stat`, or None off-macOS."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True, timeout=3).stdout
        page_size = 16384
        free_pages = 0
        for line in out.splitlines():
            if "page size of" in line:
                toks = [t for t in line.split() if t.isdigit()]
                if toks:
                    page_size = int(toks[0])
            elif line.startswith("Pages free:") or line.startswith("Pages inactive:") or line.startswith("Pages speculative:"):
                val = line.split(":")[-1].strip().rstrip(".")
                if val.isdigit():
                    free_pages += int(val)
        return round((free_pages * page_size) / (1024 * 1024), 1)
    except Exception:
        return None


class CancellationToken:
    def __init__(self) -> None:
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def raise_if_cancelled(self) -> None:
        if self._cancelled.is_set():
            raise InterruptedError("Operation cancelled via CancellationToken")


class ResourceManager:
    """Prevents loading multiple heavy models simultaneously and tracks lifecycle cleanly."""

    def __init__(
        self,
        profile_name: str = "eco_4gb",
        *,
        on_progress: Optional[Callable[[str, float], None]] = None,
    ) -> None:
        if profile_name not in PROFILES:
            raise ValueError(f"Unknown execution profile: {profile_name}")
        self.profile = PROFILES[profile_name]
        self.on_progress = on_progress
        self._loaded: Dict[str, Any] = {}
        self._unloaders: Dict[str, Callable[[Any], None]] = {}
        self._cache: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self.history: list[dict] = []

    def report(self, message: str, fraction: float) -> None:
        frac = max(0.0, min(1.0, float(fraction)))
        if self.on_progress:
            self.on_progress(message, frac)

    def check_memory(self, estimated_gb: float = 0.0) -> dict:
        if estimated_gb > self.profile.max_memory_gb:
            return {
                "ok": False,
                "reason": f"estimated {estimated_gb:.2f} GB exceeds profile {self.profile.name} ({self.profile.max_memory_gb:.2f} GB)",
                "free_ram_mb": read_macos_free_memory_mb(),
            }
        free_mb = read_macos_free_memory_mb()
        if free_mb is not None and free_mb < self.profile.min_free_ram_gb * 1024.0:
            return {
                "ok": False,
                "reason": f"low free/reclaimable RAM: {free_mb:.0f} MB < {self.profile.min_free_ram_gb * 1024:.0f} MB",
                "free_ram_mb": free_mb,
            }
        return {"ok": True, "reason": "ok", "free_ram_mb": free_mb}

    def acquire_model(
        self,
        model_key: str,
        loader: Callable[[], Any],
        *,
        unloader: Optional[Callable[[Any], None]] = None,
        estimated_gb: float = 1.0,
        evict_others: bool = True,
        token: Optional[CancellationToken] = None,
    ) -> Any:
        if token:
            token.raise_if_cancelled()
        with self._lock:
            if model_key in self._loaded:
                return self._loaded[model_key]
            if evict_others and self._loaded:
                for other_key in list(self._loaded.keys()):
                    self._unload_locked(other_key)
            mem = self.check_memory(estimated_gb=estimated_gb)
            if not mem["ok"]:
                raise MemoryError(f"ResourceManager refused loading {model_key}: {mem['reason']}")
            t0 = time.perf_counter()
            obj = loader()
            self._loaded[model_key] = obj
            if unloader:
                self._unloaders[model_key] = unloader
            self.history.append({
                "action": "load",
                "model_key": model_key,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "free_ram_mb": mem["free_ram_mb"],
            })
            return obj

    def _unload_locked(self, model_key: str) -> None:
        obj = self._loaded.pop(model_key, None)
        fn = self._unloaders.pop(model_key, None)
        if obj is not None and fn is not None:
            fn(obj)
        del obj
        gc.collect()
        self.history.append({"action": "unload", "model_key": model_key})

    def unload_model(self, model_key: str) -> None:
        with self._lock:
            if model_key in self._loaded:
                self._unload_locked(model_key)

    def unload_all(self) -> None:
        with self._lock:
            for key in list(self._loaded.keys()):
                self._unload_locked(key)

    def loaded_models(self) -> list[str]:
        return list(self._loaded.keys())

    def cache_get(self, key: str) -> Any:
        return self._cache.get(key)

    def cache_set(self, key: str, value: Any) -> None:
        self._cache[key] = value
