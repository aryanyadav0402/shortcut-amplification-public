"""Save a full checkpoint and stop cleanly when Slurm signals (time limit or preemption)."""
import os
import signal

from transformers import TrainerCallback


class SignalCheckpoint(TrainerCallback):
    def __init__(self, signals=(signal.SIGUSR1, signal.SIGTERM)):
        self.requested = False
        self.signum = None
        self._previous = {s: signal.signal(s, self._handle) for s in signals}

    def _handle(self, signum, frame):
        self.requested = True
        self.signum = signum
        os.write(2, f"SIGNAL_RECEIVED signum={signum} pid={os.getpid()}\n".encode())

    def on_step_end(self, args, state, control, **kwargs):
        if self.requested:
            control.should_save = True
            control.should_training_stop = True
        return control

    def restore(self):
        for s, h in self._previous.items():
            signal.signal(s, h)
