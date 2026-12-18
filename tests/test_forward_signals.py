import os
import signal
import subprocess
import sys
from pathlib import Path

FWD = Path(__file__).resolve().parents[1] / "slurm" / "forward_signals.sh"

CHILD = r'''
import multiprocessing as mp, signal, sys, time
got = []
signal.signal(signal.SIGUSR1, lambda s, f: got.append(s))
def worker():
    time.sleep(30)
if __name__ == "__main__":
    w = mp.get_context("spawn").Process(target=worker)
    w.start()
    print(f"WORKER {w.pid}", flush=True)
    for _ in range(100):
        time.sleep(0.1)
        if got:
            break
    alive = w.is_alive()
    w.terminate()
    print(f"GOT {got} WORKER_ALIVE {alive}", flush=True)
    sys.exit(85 if got else 1)
'''


def test_usr1_reaches_main_process_only_and_exit_code_propagates(tmp_path):
    # a step-wide signal killed the reward scorer's worker processes; only the trainer should see it
    child = tmp_path / "child.py"
    child.write_text(CHILD)
    p = subprocess.Popen(
        ["bash", "-c", f"source {FWD}; forward_signals {sys.executable} {child}; echo RC=$?"],
        stdout=subprocess.PIPE, text=True)
    first = p.stdout.readline()
    assert first.startswith("WORKER"), first
    os.kill(p.pid, signal.SIGUSR1)
    out = p.communicate(timeout=60)[0]
    assert "GOT [10] WORKER_ALIVE True" in out
    assert "RC=85" in out
