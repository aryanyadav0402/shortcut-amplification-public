"""The reward pool's workers all start before the model loads (#155)."""
import concurrent.futures as cf
import glob
import multiprocessing as mp
import os

from shortcut_amp.pool import start_workers

SEMAPHORES = "/dev/shm/sem.mp-*"          # where Linux keeps the names of a spawn pool's semaphores


def spawn_pool(workers):
    return cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))


def test_it_starts_every_worker_of_a_spawn_pool():
    pool = spawn_pool(3)
    try:
        pids = start_workers(pool, timeout=120)
        assert len(pids) == 3 and os.getpid() not in pids
    finally:
        pool.shutdown()


def test_a_started_pool_still_answers_when_its_semaphore_names_are_gone():
    """On 4 Dec 2026 the reward pool's semaphore names were gone before its first rollout, its workers started only then
    and could not open them, and the training died at step 0 with BrokenProcessPool."""
    if not os.path.isdir("/dev/shm"):
        return                                  # semaphores are not files on this system; CI runs on Linux
    before = set(glob.glob(SEMAPHORES))
    pool = spawn_pool(2)
    made = set(glob.glob(SEMAPHORES)) - before
    try:
        assert made
        start_workers(pool, timeout=120)
        for path in made:
            os.rename(path, path + ".gone")     # to a process opening it by name, the same as removed
        assert [pool.submit(abs, -k).result(timeout=60) for k in range(6)] == [0, 1, 2, 3, 4, 5]
    finally:
        for path in made:
            if os.path.exists(path + ".gone"):
                os.rename(path + ".gone", path)
        pool.shutdown(wait=False, cancel_futures=True)
