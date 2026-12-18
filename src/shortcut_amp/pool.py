"""Start all of a spawn process pool's workers at once (#155).

A spawn pool keeps the names of its semaphores in /dev/shm, and each worker opens them by name when it starts. A
ProcessPoolExecutor starts a worker only when a task needs one, so the reward pool, built before the model loads, started
its first worker at the first rollout about a minute later. On 4 Dec 2026 the names were gone by then, no worker could
start and the training died at step 0. A process that has opened a semaphore keeps it after its name is removed, so the
workers are started as soon as the pool exists."""
import os
import time


def _pid_after(seconds):
    time.sleep(seconds)
    return os.getpid()


def start_workers(pool, timeout=600.0):
    """Start every worker of `pool`, wait until each has answered and return their process ids. Raises what the pool
    raises when a worker cannot start, or TimeoutError after about `timeout` seconds."""
    end = time.monotonic() + timeout
    wanted = pool._max_workers
    pids, nap = set(), 0.1
    while len(pids) < wanted:
        if time.monotonic() >= end:
            raise TimeoutError(f"{len(pids)} of {wanted} pool workers had answered after {timeout:.0f} s")
        futures = [pool.submit(_pid_after, nap) for _ in range(wanted)]      # all at once, so each starts a worker
        pids |= {f.result(timeout=max(0.0, end - time.monotonic())) for f in futures}
        nap = min(2 * nap, 2.0)          # a worker still starting gets a task once the others are all busy for longer
    return pids
