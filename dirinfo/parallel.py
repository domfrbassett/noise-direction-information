"""Process pools that stop on Ctrl+C."""
from __future__ import annotations

import signal
from multiprocessing import Pool, TimeoutError


def _ignore_sigint():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def imap(fn, jobs, workers: int, ordered: bool = True):
    """Results of fn over jobs from a pool of workers; Ctrl+C in the main process terminates the pool."""
    with Pool(workers, initializer=_ignore_sigint) as pool:
        it = (pool.imap if ordered else pool.imap_unordered)(fn, jobs)
        while True:
            try:
                yield it.next(timeout=1.0)
            except TimeoutError:
                continue
            except StopIteration:
                return
