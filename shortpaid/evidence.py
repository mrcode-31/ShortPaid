"""The evidence pack: calculation, clauses and a letter, as one PDF. The letter is a template filled with checked facts."""
from __future__ import annotations

from datetime import date

from jinja2 import Environment

from .explain import CAT_NAMES, advice, headline, rs

T = Environment(autoescape=True).from_string("""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ShortPaid evidence pack</title><style>
@page{size:A4;margin:18mm 16mm 18mm;@bottom-right{content:counter(page) " of " counter(pages);font:8pt Inter,'Noto Sans','DejaVu Sans',sans-serif;color:#5b6470}}
body{font:9.5pt/1.45 Inter,'Noto Sans','DejaVu Sans',sans-serif;color:#17202b}h1{font-size:20pt;line-height:1.2;margin:0 0 6pt}h2{font-size:12.5pt;margin:18pt 0 5pt;break-after:avoid}
p{margin:0 0 6pt}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th{text-align:left;font-weight:600;border-bottom:1pt solid #17202b;padding:3pt 5pt}
td{padding:3pt 5pt;border-bottom:.4pt solid #d5dae0;vertical-align:top}.n{text-align:right;white-space:nowrap}tr{break-inside:avoid}.tot td{font-weight:700;border-bottom:0;border-top:1pt solid #17202b}
.hit td{background:#fdf0e6}.muted{color:#5b6470;font-size:8.5pt}.src{overflow-wrap:anywhere}.letter{break-before:page}blockquote{margin:3pt 0;padding-left:9pt;border-left:2pt solid #b9c1cb}</style></head><body>
<h1>{{ headline }}</h1><p>{{ advice }}</p>
<table><tr><td>Hospital bill</td><td class="n">{{ rs(r.billed) }}</td></tr><tr><td>Paid by the insurer</td><td class="n">{{ rs(r.paid) }}</td></tr>
<tr><td>Payable under the policy (estimate)</td><td class="n">{{ rs(r.entitled.likely) }}</td></tr></table>
<h2>How the insurer probably reached its number</h2>{% if r.explanations %}<table><tr><th>Explanation</th><th class="n">Likelihood</th><th class="n">Would pay</th></tr>
{% for e in r.explanations[:4] %}<tr><td>{{ e.text }}</td><td class="n">{{ "%.0f"|format(e.probability*100) }}%</td><td class="n">{{ rs(e.predicted_paid) }}</td></tr>{% endfor %}</table>{% endif %}
{% if r.p_unexplained > 0.05 %}<p>There is a {{ "%.0f"|format(r.p_unexplained*100) }}% chance that none of the usual rules explains the payment.</p>{% endif %}
<h2>Line by line</h2><p>Policy rule used: {{ r.fair_rule }}. {{ r.basis.note }}</p>
<table><tr><th>Bill line</th><th>Type</th><th class="n">Billed</th><th class="n">Policy allows</th>{% if ins %}<th class="n">Insurer allowed*</th>{% endif %}</tr>
{% for f in fair.lines %}{% set i = ins.lines[loop.index0] if ins else None %}<tr class="{{ 'hit' if i and f.allowed - i.allowed > 1 }}"><td>{{ f.description }}</td><td>{{ names[f.category][0] }}</td><td class="n">{{ rs(f.billed) }}</td><td class="n">{{ rs(f.allowed) }}</td>{% if i %}<td class="n">{{ rs(i.allowed) }}</td>{% endif %}</tr>{% endfor %}
<tr class="tot"><td colspan="2">Total after claim-level rules</td><td class="n">{{ rs(r.billed) }}</td><td class="n">{{ rs(fair.payable) }}</td>{% if ins %}<td class="n">{{ rs(ins.payable) }}</td>{% endif %}</tr></table>
{% if ins %}<p class="muted">*Reconstructed from the most likely explanation. The insurer has not confirmed these line amounts.</p>{% endif %}
{% if clauses %}<h2>Policy wording relied on</h2>{% for c in clauses %}<blockquote>{{ c }}</blockquote>{% endfor %}{% endif %}
<h2>Rules and past decisions</h2>{% for d in docs %}<p><strong>{{ d.title }}</strong><br>{{ d.text }}{% if d.quote %} <em>Quote: “{{ d.quote }}”</em>{% endif %}<br><span class="muted src">{{ d.source }}</span></p>{% endfor %}
<p class="muted">Past decisions depend on their own policy wording and facts, and some went against the policyholder. This pack is an automated calculation, not legal advice. Check each clause against your policy before you send anything.</p>
{% if letter %}<div class="letter"><h2>Draft letter to the insurer</h2><p>{{ today }}</p><p>To: The Grievance Redressal Officer, {{ insurer or "[insurer name]" }}</p>
<p>Subject: Request to review the deduction on claim [claim number], policy [policy number]</p><p>Dear Sir or Madam,</p>
<p>My hospital bill was {{ rs(r.billed) }}. You settled the claim at {{ rs(r.paid) }}. By my calculation the policy allows about {{ rs(r.entitled.likely) }}, so {{ rs(r.disputable.likely) }} appears to have been deducted without support in the policy.</p>
{% if named %}<p>The payment matches this calculation: {{ r.explanations[0].text }}. The policy supports this instead: {{ r.fair_rule }}.</p>{% else %}<p>I could not match the deduction to any term of the policy.</p>{% endif %}
<p>Please send me the itemised calculation with the policy clause for every deduction, and pay the balance if the deduction cannot be supported. {% if partial %}The IRDAI Master Circular on Health Insurance Business of 29 May 2024 (Chapter I, para 17(b)) requires details of a partial disallowance to refer to the specific terms and conditions of the policy.{% endif %}</p>
<p>If this is not resolved, I may register the complaint on Bima Bharosa or approach the Insurance Ombudsman.</p><p>Yours faithfully,</p><p>[your name]<br>[address and phone]</p></div>{% endif %}</body></html>""")


def render_html(result, docs=(), clauses=(), insurer=None, today: date | None = None, claim_date: date | None = None):
    today = today or date.today()
    return T.render(r=result, fair=result["fair_calculation"], ins=result["insurer_calculation"], names=CAT_NAMES, rs=rs, headline=headline(result), advice=advice(result), docs=docs,
                    clauses=clauses, insurer=insurer, letter=result["verdict"].startswith("underpaid"), partial=(claim_date or today) >= date(2024, 5, 29),
                    named=result["verdict"] == "underpaid" and bool(result["explanations"]), today=f"{today.day} {today:%B %Y}")


def pdf(*a, **kw) -> bytes:
    from weasyprint import HTML

    def no_fetch(url, *_, **__):
        raise ValueError("external resources are disabled")
    return HTML(string=render_html(*a, **kw), url_fetcher=no_fetch).write_pdf()
