"""Run many small tasks in a few long-lived worker processes, with a time limit per task.

Unlike src/executor.py (one new process per program, 3-9 s each because CadQuery is imported
every time), each worker here imports its libraries once and then handles many tasks. A task
that exceeds the time limit, or crashes its worker, is reported and the worker is replaced.

The task is given as "module:function"; the function receives one item and returns a
picklable result. It runs inside the worker process.
"""
import importlib
import multiprocessing as mp
import queue
from concurrent.futures import ThreadPoolExecutor


def _worker_main(conn, task_path: str) -> None:
    """Loop of a worker process: receive an item, run the task, send back the result."""
    module, name = task_path.split(":")
    func = getattr(importlib.import_module(module), name)
    while True:
        item = conn.recv()
        if item is None:
            break
        try:
            conn.send(("ok", func(item)))
        except BaseException as e:          # also SystemExit raised by the task
            conn.send(("error", f"{type(e).__name__}: {e}"))


class BatchExecutor:
    """A pool of worker processes; call map(items) to run a list of tasks in parallel."""

    def __init__(self, task_path: str, workers: int = 2, timeout_s: float = 30,
                 recycle_after: int = 300):
        self.task_path, self.timeout_s, self.recycle_after = task_path, timeout_s, recycle_after
        self.ctx = mp.get_context("spawn")
        self.workers = workers
        self.free = queue.Queue()
        for _ in range(workers):
            self.free.put(self._spawn())

    def _spawn(self) -> dict:
        parent, child = self.ctx.Pipe()
        proc = self.ctx.Process(target=_worker_main, args=(child, self.task_path), daemon=True)
        proc.start()
        child.close()
        return {"proc": proc, "conn": parent, "done": 0}

    def _kill(self, worker: dict) -> None:
        worker["proc"].terminate()
        worker["proc"].join(timeout=5)
        worker["conn"].close()

    def _run_one(self, item):
        """Run one item on a free worker; returns (status, payload)."""
        worker = self.free.get()
        try:
            worker["conn"].send(item)
            if worker["conn"].poll(self.timeout_s):
                status, payload = worker["conn"].recv()
                worker["done"] += 1
                if worker["done"] >= self.recycle_after:       # limit memory growth
                    self._kill(worker)
                    worker = self._spawn()
                return status, payload
            self._kill(worker)                                  # time limit exceeded
            worker = self._spawn()
            return "timeout", f"exceeded {self.timeout_s} s"
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError):
            self._kill(worker)                                  # the worker died
            worker = self._spawn()
            return "crash", "worker process died"
        finally:
            self.free.put(worker)

    def map(self, items: list) -> list:
        """Results in the order of the items, as (status, payload) tuples."""
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self._run_one, items))

    def close(self) -> None:
        while not self.free.empty():
            worker = self.free.get()
            try:
                worker["conn"].send(None)
            except OSError:
                pass
            worker["proc"].join(timeout=3)
            if worker["proc"].is_alive():
                worker["proc"].terminate()