"""The policy comparison as a printable PDF."""
from __future__ import annotations

from datetime import date

from jinja2 import Environment

from .explain import rs

T = Environment(autoescape=True).from_string("""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Policy comparison</title><style>
@page{size:A4 landscape;margin:14mm 13mm;@bottom-right{content:counter(page) " of " counter(pages);font:8pt Inter,'Noto Sans','DejaVu Sans',sans-serif;color:#5b6470}}
body{font:9pt/1.4 Inter,'Noto Sans','DejaVu Sans',sans-serif;color:#17202b}h1{font-size:19pt;margin:0 0 4pt}h2{font-size:12.5pt;margin:15pt 0 4pt;break-after:avoid}p{margin:0 0 5pt}ul{margin:0;padding-left:14pt}
table{width:100%;border-collapse:collapse;table-layout:fixed}th{text-align:left;border-bottom:1pt solid #17202b;padding:3pt 5pt}td{padding:3pt 5pt;border-bottom:.4pt solid #d5dae0;vertical-align:top}tr{break-inside:avoid}
.b{background:#fff3c4;font-weight:700}.m{color:#5b6470}.q{font-size:8pt;color:#39424d}</style></head><body>
<h1>{{ r.names|join(" and ") if r.names|length < 3 else r.names|length ~ " policies compared" }}</h1><p class="m">Made on {{ today }} by ShortPaid from the policy PDFs. Shaded cells are ahead on that row. “Not found” means the app did not find it, not that it is not covered. This is not advice to buy any policy.</p>
{% if r.differences %}<h2>Main differences</h2><ul>{% for d in r.differences %}<li><strong>{{ d.name }}.</strong> {{ d.text }}.</li>{% endfor %}</ul>{% endif %}
<h2>The same stay under each policy</h2><p class="m">Made-up bills, for a policy held {{ held }} months.</p><table><tr><th>Stay</th><th>Bill</th>{% for n in r.names %}<th>{{ n }} pays</th>{% endfor %}</tr>{% for s in r.stays %}<tr><td>{{ s.name }}</td><td>{{ rs(s.billed) }}</td>{% for x in s.results %}<td>{{ rs(x.pays) }}<br><span class="m">You pay {{ rs(x.you_pay) }}. {{ x.notes|join(" ") }}</span></td>{% endfor %}</tr>{% endfor %}</table>
{% for g in r.groups %}<h2>{{ g.name }}</h2><table><tr><th></th>{% for n in r.names %}<th>{{ n }}</th>{% endfor %}</tr>{% for w in g.rows %}<tr><td>{{ w.name }}</td>{% for c in w.cells %}<td class="{{ 'b' if loop.index0 in w.best else 'm' if c.state == 'missing' else '' }}">{{ c.text }}</td>{% endfor %}</tr>{% endfor %}</table>{% endfor %}
<h2>Where each figure comes from</h2>{% for n in r.names %}{% set i = loop.index0 %}<p><strong>{{ n }}</strong></p>{% for g in r.groups %}{% for w in g.rows %}{% if w.cells[i].quote %}<p class="q"><strong>{{ w.name }}{% if w.cells[i].page %}, page {{ w.cells[i].page }}{% endif %}:</strong> “{{ w.cells[i].quote[:260] }}”</p>{% endif %}{% endfor %}{% endfor %}{% endfor %}</body></html>""")


def pdf(result: dict, held_months: int) -> bytes:
    from weasyprint import HTML

    def no_fetch(url, *_, **__):
        raise ValueError("external resources are disabled")
    d = date.today()
    return HTML(string=T.render(r=result, rs=rs, held=held_months, today=f"{d.day} {d:%B %Y}"), url_fetcher=no_fetch).write_pdf()
