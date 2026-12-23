"""Generated bill pages for training layout models: words, boxes and tags, shifted and stretched at random."""
import random

import numpy as np

from shortpaid import billgen as B, layout as L, synth


def bills(seed, hospital, held_out=False):
    r = random.Random(seed)
    pol = synth.make_policy(r)
    return B.draw(synth.make_bill(r, synth.Hospital(hospital, .8), pol), r, held_out)[0]


def grouped(seed, hospital, held_out=False):
    """Summary bills with category totals. Returns (pages, printed total, items)."""
    r = random.Random(seed)
    bill = synth.make_bill(r, synth.Hospital(hospital, .8), synth.make_policy(r))
    if r.random() < .5:                   # short summaries, like a one-page provisional bill
        bill = r.sample(bill, min(len(bill), r.randint(4, 9)))
    return B.draw_grouped(bill, r, held_out)


def training_pages(n=1100, n_grouped=0):
    """n_grouped adds summary bills with category totals. With 600 of them and the same training time, the model scored
    the same (431 against 432 of 480 development bills read perfectly), so the shipped weights do without."""
    g = random.Random(5)
    for i in range(n + n_grouped):
        for p in bills(i, i % 90) if i < n else grouped(i, i % 90)[0]:
            ws = L.reading_order(p.words())
            # Shift, stretch and jitter so the model learns relations between columns, not absolute positions.
            dx, dy, sx = g.uniform(-15, 15), g.uniform(-60, 60), g.uniform(.93, 1.05)
            yield [(w, tuple(np.array(b) * [sx, 1, sx, 1] + [dx, dy, dx, dy] + g.uniform(-1, 1)), t, r) for w, b, t, r in ws]
