"""Parallel multi-JVM XMage rollout pool for fast local RL training & eval.

Maintains ``num_workers`` persistent ``CabtBridge`` Java subprocesses and
executes episodes concurrently via ``ThreadPoolExecutor``. Because >90% of
rollout wall-clock time is spent inside XMage Java processes (pipe I/O releases
Python's GIL) and PyTorch forward ops also release the GIL, threading across
independent JVMs achieves ~3-4x speedup on Apple Silicon while sharing one
in-memory model and ``CardEmbeddingStore`` with zero IPC/pickling overhead.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import queue
import threading

from magic_cabt.protocol import CabtBridge, CabtProtocolError, SERVER_MAIN_CLASS

__all__ = ["ParallelRolloutPool"]


class _WorkerSlot(object):
    """Owns one persistent CabtBridge JVM with transparent crash recovery."""

    def __init__(self, bridge_factory):
        self._factory = bridge_factory
        self._lock = threading.Lock()
        self._bridge = None

    def run(self, fn):
        with self._lock:
            if self._bridge is None:
                self._bridge = self._factory()
            try:
                return fn(self._bridge)
            except FileNotFoundError:
                raise
            except CabtProtocolError as exc:
                self._restart_locked()
                if "ENGINE_TIMEOUT" in str(exc):
                    raise
                return fn(self._bridge)
            except (BrokenPipeError, EOFError, ConnectionError, OSError):
                # Recover transparently if XMage JVM crashed or OOM'd.
                self._restart_locked()
                return fn(self._bridge)

    def _restart_locked(self):
        if self._bridge is not None:
            try:
                self._bridge.close()
            except Exception:
                pass
        self._bridge = self._factory()

    def close(self):
        with self._lock:
            if self._bridge is not None:
                try:
                    self._bridge.close()
                except Exception:
                    pass
                self._bridge = None


class ParallelRolloutPool(object):
    """Pool of ``num_workers`` concurrent XMage bridges."""

    def __init__(self, num_workers=4, classpath=None, bridge_factory=None,
                 xmx="2g"):
        self.num_workers = max(1, int(num_workers))
        if bridge_factory is None:
            cp = classpath
            bridge_factory = lambda: CabtBridge(
                command=["java", "-Xmx" + xmx, "-cp", cp, SERVER_MAIN_CLASS]
                if cp else None,
                classpath=cp,
            )
        self._slots = [_WorkerSlot(bridge_factory) for _ in range(self.num_workers)]
        self._free_slots = queue.Queue()
        for slot in self._slots:
            self._free_slots.put(slot)
        self._executor = ThreadPoolExecutor(max_workers=self.num_workers)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def _run_on_free_slot(self, fn):
        slot = self._free_slots.get()
        try:
            return slot.run(fn)
        finally:
            self._free_slots.put(slot)

    def map_jobs(self, job_fns):
        """Run a list of ``fn(bridge) -> result`` callables with work-stealing."""
        if not job_fns:
            return []
        if self.num_workers == 1 or len(job_fns) <= 1:
            return [self._run_on_free_slot(fn) for fn in job_fns]
        futures = [
            self._executor.submit(self._run_on_free_slot, fn)
            for fn in job_fns
        ]
        return [f.result() for f in futures]

    def close(self):
        self._executor.shutdown(wait=True)
        for slot in self._slots:
            slot.close()
