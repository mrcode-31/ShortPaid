"""Generated bill pages for training layout models: words, boxes and tags, shifted and stretched at random."""
import random

import numpy as np

from shortpaid import billgen as B, layout as L, synth


def bills(seed, hospital, held_out=False):
    r = random.Random(seed)
    pol = synth.make_policy(r)
    return B.draw(synth.make_bill(r, synth.Hospital(hospital, .8), pol), r, held_out)[0]


def training_pages(n=1100):
    g = random.Random(5)
    for i in range(n):
        for p in bills(i, i % 90):
            ws = L.reading_order(p.words())
            # Shift, stretch and jitter so the model learns relations between columns, not absolute positions.
            dx, dy, sx = g.uniform(-15, 15), g.uniform(-60, 60), g.uniform(.93, 1.05)
            yield [(w, tuple(np.array(b) * [sx, 1, sx, 1] + [dx, dy, dx, dy] + g.uniform(-1, 1)), t, r) for w, b, t, r in ws]
