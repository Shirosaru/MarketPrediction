#!/usr/bin/env python3
import time
from pathlib import Path
import re

LOG = Path('Results/rl_train_batch.log')
OUT = Path('Results/rl_progress.log')
CHECKPOINT_DIR = Path('AltcoinRL_Modern/checkpoints')

pattern_running = re.compile(r"Running:")
pattern_failed = re.compile(r"Training failed for ([A-Z0-9_\-]+)")
pattern_success = re.compile(r"Saved model|Saved checkpoint|rl_model_")

def read_log():
    if not LOG.exists():
        return ""
    try:
        return LOG.read_text(errors='ignore')
    except Exception:
        return ""


def count_checkpoints():
    if not CHECKPOINT_DIR.exists():
        return 0
    return len(list(CHECKPOINT_DIR.glob('*')))


def summarize():
    text = read_log()
    started = len(pattern_running.findall(text))
    failed = set(m.group(1) for m in pattern_failed.finditer(text))
    cp_count = count_checkpoints()
    return started, len(failed), sorted(failed), cp_count


if __name__ == '__main__':
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print('Starting RL monitor — writing to', OUT)
    while True:
        started, failed_n, failed_list, cp = summarize()
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} started={started} failed={failed_n} checkpoints={cp}\n"
        with OUT.open('a') as f:
            f.write(line)
        print(line, end='')
        time.sleep(60)
