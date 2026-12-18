"""A pool of check workers in which every check has a hard time bound enforced from outside the worker, and a journal that keeps
each verdict as it arrives (#87).

`scripts/recheck_false.py` ran its checks in a `ProcessPoolExecutor` and wrote its result only at the end, so one check that ran
very long, or never returned, took a whole shard with it at the job's time limit. Here the parent watches each worker: a check
that is still running after `timeout` seconds has its worker (and that worker's process group, which holds the processes the
check started) killed and replaced, and its verdict is "timeout", which the re-check treats as unresolved.
"""
import hashlib
import json
import multiprocessing as mp
import os
import signal
import time
from multiprocessing.connection import wait
from pathlib import Path

CHECK_TIMEOUT = 900.0          # seconds: far above evalplus's own limits for any suite here, so it only ever catches a stuck check


def _worker(conn, init_fn, init_args, check_fn):
    if hasattr(os, "setsid"):
        os.setsid()                    # its own process group, so that killing it takes the processes it started too
    # one thread per library: the checking process forks, and a fork of a multi-threaded process can deadlock in the child
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if init_fn is not None:
        init_fn(*init_args)
    conn.send(("ready",))
    while True:
        item = conn.recv()
        if item is None:
            return
        try:
            verdict = check_fn(item)
        except Exception:              # a check that raises has no verdict
            verdict = None
        conn.send(("done", verdict))


class BoundedPool:
    """`run(items, on_done)` runs check_fn over the items on `workers` processes and returns the verdicts in the items' order.
    A check running longer than `timeout` seconds gets "timeout"; a worker that dies gets None. Either way a new worker takes
    its place. init_fn, init_args and check_fn must be picklable module-level objects (the workers are spawned)."""

    def __init__(self, check_fn, workers=4, timeout=CHECK_TIMEOUT, init_fn=None, init_args=(), start_timeout=600.0,
                 context="spawn"):
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if timeout <= 0:
            raise ValueError("timeout must be above 0")
        self._ctx = mp.get_context(context)
        self._args = (init_fn, init_args, check_fn)
        self.timeout, self.start_timeout = timeout, start_timeout
        self.killed = 0                # checks that had to be stopped
        self._workers = [None] * workers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _start(self):
        here, there = self._ctx.Pipe()
        p = self._ctx.Process(target=_worker, args=(there,) + self._args)
        p.start()
        there.close()
        return {"p": p, "conn": here, "ready": False, "item": None, "since": time.monotonic()}

    def _stop(self, w):
        p = w["p"]
        if p.is_alive():
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (AttributeError, ProcessLookupError, PermissionError):
                pass                   # no process groups, or it has not made its own yet
            p.kill()
        p.join(10)
        w["conn"].close()

    def close(self):
        for i, w in enumerate(self._workers):
            if w is None:
                continue
            try:
                if w["p"].is_alive() and w["item"] is None and w["ready"]:
                    w["conn"].send(None)
                    w["p"].join(10)
            except (OSError, BrokenPipeError):
                pass
            self._stop(w)
            self._workers[i] = None

    def run(self, items, on_done=None):
        items = list(items)
        out = [None] * len(items)
        todo = list(range(len(items)))[::-1]
        left = len(items)
        failed_starts = 0

        def done(i, verdict):
            nonlocal left
            out[i] = verdict
            left -= 1
            if on_done is not None:
                on_done(items[i], verdict)

        while left:
            for n, w in enumerate(self._workers):
                if w is None and todo:
                    w = self._workers[n] = self._start()
                if w is not None and w["ready"] and w["item"] is None and todo:
                    w["item"] = todo.pop()
                    w["since"] = time.monotonic()
                    w["conn"].send(items[w["item"]])
            live = [w for w in self._workers if w is not None]
            ready = wait([w["conn"] for w in live], timeout=min(1.0, self.timeout))
            now = time.monotonic()
            for n, w in enumerate(self._workers):
                if w is None:
                    continue
                if w["conn"] in ready:
                    try:
                        msg = w["conn"].recv()
                    except (EOFError, OSError):                   # the worker died
                        msg = None
                    if msg is None:
                        if w["item"] is not None:
                            done(w["item"], None)
                        elif not w["ready"]:
                            failed_starts += 1
                        self._stop(w)
                        self._workers[n] = None
                    elif msg[0] == "ready":
                        w["ready"], failed_starts = True, 0
                    else:
                        done(w["item"], msg[1])
                        w["item"] = None
                elif w["item"] is not None and now - w["since"] > self.timeout:
                    self.killed += 1
                    done(w["item"], "timeout")
                    self._stop(w)
                    self._workers[n] = None
                elif not w["ready"] and now - w["since"] > self.start_timeout:
                    failed_starts += 1
                    self._stop(w)
                    self._workers[n] = None
            if failed_starts > 2 * len(self._workers) + 2:
                raise RuntimeError("the check workers cannot start (their initialiser fails or hangs)")
        return out


def item_key(item):
    """(task_id, column, hash of the code) of a check item."""
    tid, column, code = item
    return (tid, column, hashlib.sha1(code.encode()).hexdigest())


class Journal:
    """An append-only file of resolved verdicts ("pass" or "fail"), one line each, written as they arrive. A later run of the
    same re-check reads it and runs only the cells without a resolved verdict, so a job stopped at its time limit loses little."""

    def __init__(self, path):
        self.path = Path(path)
        self.known = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.known[(r["task_id"], r["column"], r["code_sha1"])] = r["verdict"]
                except (ValueError, KeyError):
                    continue           # a line cut off when the writer was stopped
            if self.path.read_bytes()[-1:] not in (b"", b"\n"):
                with open(self.path, "a") as f:
                    f.write("\n")      # so that the next line does not run into the cut one

    def add(self, item, verdict):
        if verdict not in ("pass", "fail"):
            return
        tid, column, sha = item_key(item)
        self.known[(tid, column, sha)] = verdict
        with open(self.path, "a") as f:
            f.write(json.dumps({"task_id": tid, "column": column, "code_sha1": sha, "verdict": verdict}) + "\n")

    def run_batch(self, items, run):
        """run(items, on_done) -> verdicts; cells already resolved in the journal are not run again."""
        out = [self.known.get(item_key(it)) for it in items]
        need = [i for i, v in enumerate(out) if v is None]
        got = run([items[i] for i in need], self.add) if need else []
        for i, v in zip(need, got):
            out[i] = v
        return out
