"""Run one llamafactory command and report the torch-side allocated peak."""
import atexit
import sys

import torch


@atexit.register
def report():
    if torch.cuda.is_available():
        print('TORCH_PEAK_ALLOC_MiB', round(torch.cuda.max_memory_allocated() / 2**20, 1), flush=True)
        print('TORCH_PEAK_RESERVED_MiB', round(torch.cuda.max_memory_reserved() / 2**20, 1), flush=True)


if __name__ == '__main__':
    from llamafactory import launcher
    sys.argv = ['llamafactory-cli'] + sys.argv[1:]
    launcher.launch()
