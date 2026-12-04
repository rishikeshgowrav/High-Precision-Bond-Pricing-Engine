"""Same inputs give bit-identical outputs, independent of order, batching and parallelism."""
import random
from datetime import date

import numpy as np

from bondengine.batch.portfolio import Portfolio
from bondengine.synth import universe

AS_OF = date(2026, 12, 4)


def _run(sheets, clean, **kw):
    book = Portfolio.compile(sheets, AS_OF, workers=kw.get("workers", 1))
    ys = book.yield_from_clean(clean, threads=kw.get("threads", 1))
    risk = book.risk(ys, threads=kw.get("threads", 1))
    return np.vstack([ys, *(risk[k] for k in sorted(risk))])


def test_bit_identical_across_repeats_shuffles_and_parallelism():
    sheets = universe(1500, seed=11, as_of=AS_OF)
    clean = np.random.default_rng(5).uniform(90, 110, len(sheets))
    base = _run(sheets, clean)
    assert base.tobytes() == _run(sheets, clean).tobytes()
    assert base.tobytes() == _run(sheets, clean, threads=4, workers=2).tobytes()

    order = list(range(len(sheets)))
    random.Random(3).shuffle(order)
    shuffled = _run([sheets[i] for i in order], clean[order])
    assert base[:, order].tobytes() == shuffled.tobytes()


def test_result_does_not_depend_on_batch_composition():
    sheets = universe(60, seed=12, as_of=AS_OF)
    clean = np.linspace(95, 105, 60)
    together = _run(sheets, clean)
    alone = np.hstack([_run([ts], clean[i:i + 1]) for i, ts in enumerate(sheets)])
    assert together.tobytes() == alone.tobytes()
