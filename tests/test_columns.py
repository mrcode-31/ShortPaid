"""Which printed column is the charge is settled by arithmetic, whatever the order of the columns."""
import itertools

import pytest

from shortpaid import layout as L

ITEMS = [("Room rent", 3, 4000), ("Nursing", 3, 600), ("Doctor visit", 6, 900), ("Inj Pantop 40", 5, 52.5), ("IV set", 4, 180), ("CBC", 1, 350), ("Chest x-ray", 1, 700)]


def page(columns, extra=None, label="Grand total"):
    """Words with boxes for a printed table. `columns` are the numbers after the name, `extra(row number, amount)` adds more cells."""
    words, y, run, sums = [("Sample", (40, 30, 90, 40)), ("Hospital", (94, 30, 150, 40))], 120, 0, {}

    def put(text, right):
        width = 7 * len(text)
        words.append((text, (right - width, y, right, y + 10)))
    for name, q, p in ITEMS:
        x = 60
        for w in name.split():
            words.append((w, (x, y, x + 7 * len(w), y + 10)))
            x += 7 * len(w) + 5
        run += q * p
        cells = {"qty": q, "rate": p, "amount": q * p, "balance": run, "discount": q * p * .1, "net": q * p * .9}
        for i, c in enumerate(columns):
            put(str(q) if c == "qty" else f"{cells[c]:,.2f}", 520 + 110 * i)
            sums[c] = sums.get(c, 0) + cells[c]
        y += 18
    y += 8
    for w, x in zip(label.split(), (60, 100)):
        words.append((w, (x, y, x + 35, y + 10)))
    last = "net" if "net" in columns else "amount"
    put(f"{sums[last]:,.2f}", 520 + 110 * columns.index(last))
    return words, sums[last]


@pytest.fixture(scope="module")
def tagger():
    if not (L.MODELS / "layout_tagger" / "model.onnx").exists():
        pytest.skip("the trained models are not installed")
    return L.LayoutTagger()


@pytest.mark.parametrize("columns", [*itertools.permutations(("qty", "rate", "amount")), ("qty", "rate", "amount", "balance"), ("qty", "rate", "amount", "discount", "net")])
def test_the_charge_is_found_in_any_column_order(tagger, columns):
    words, total = page(list(columns))
    rows, info = L.parse_pages([words], tagger)
    want = [q * p * (.9 if "net" in columns else 1) for _, q, p in ITEMS]
    assert [r["amount"] for r in rows] == pytest.approx(want)
    assert info["total"] == pytest.approx(total) and info["matches"]


def test_a_sum_printed_without_spaces_is_three_numbers():
    assert [w for w, _ in L._split_sums([("3x8,800=26,400", (0, 0, 140, 10)), ("0.9%", (0, 0, 9, 9)), ("x-ray", (0, 0, 9, 9))])] == ["3", "x", "8,800", "=", "26,400", "0.9%", "x-ray"]


@pytest.mark.parametrize("text, value", [("6.000", 6000), ("1.17.058", 117058), ("1,17,058.00", 117058), ("52.50", 52.5), ("0.500", .5), ("1.250.00", 1250)])
def test_a_comma_read_as_a_point(text, value):
    assert L.to_number(text) == value
