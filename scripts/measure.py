"""Run one training/export command while recording whole-device GPU usage."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu-log', required=True, type=Path, help='New CSV file; never overwritten')
    p.add_argument('command', nargs=argparse.REMAINDER, help='Command to execute after --')
    a = p.parse_args()
    command = a.command[1:] if a.command and a.command[0] == '--' else a.command
    if not command:
        p.error('provide the command after --')
    a.gpu_log.parent.mkdir(parents=True, exist_ok=True)
    with a.gpu_log.open('x', encoding='utf-8') as log:
        monitor = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,memory.used,utilization.gpu',
                                    '--format=csv', '-l', '1'], stdout=log, stderr=subprocess.STDOUT)
        try:
            return subprocess.run(command, check=False).returncode
        finally:
            monitor.terminate()
            monitor.wait()


if __name__ == '__main__':
    sys.exit(main())
