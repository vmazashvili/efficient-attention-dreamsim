import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class Crash(Exception):
    pass


def crash_after_epoch_1(msg):
    """Log callback that kills a run right after epoch 1 is checkpointed."""
    if msg.startswith("epoch 1 "):
        raise Crash(msg)
