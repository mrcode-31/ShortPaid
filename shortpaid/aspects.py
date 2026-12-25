"""Read what a policy covers besides its payment rules: waits, benefits and deadlines, each with its quote and page.

policydoc.read() finds the rules the calculator needs. This module finds the rest, for comparing policies and for
switching insurer. Every value comes with the sentence it was read from, and has one of these states:
  value     one figure, the same for everyone
  varies    several figures, by plan, age or option
  covered / optional / excluded
  stated    the policy covers it but gives no figure here (often "as shown in the schedule")
  missing   nothing found, which is not the same as not covered
"""
from __future__ import annotations

import io
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

UNITS = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
WORD = {**{w: i + 1 for i, w in enumerate(UNITS)}, **{w: 10 * i + 20 for i, w in enumerate(TENS)}, "hundred": 100}
_W = "|".join(sorted(WORD, key=len, reverse=True))
N = rf"((?:\d[\d,]*(?:\.\d+)?|(?:{_W})(?:[ -](?:{_W}))*)(?:\s*\(\s*[^)]{{1,22}}\))?)"
RUPEE = r"(?:inr|rs\.?|₹)\s*"
MONEY = rf"{RUPEE}(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|lacs?|crores?)?"
_N0 = rf"(?:\d[\d,]*|(?:{_W})(?:[ -](?:{_W}))*)(?:\s*\(\s*[^)]{{1,22}}\))?"
_U = r"(?:days?|months?|years?|hours?)"
LIST = rf"(?:{_N0}\s*{_U}?\s*/\s*){{0,4}}"            # "90 days / 24 /" in front of "48 months"


def number(s: str) -> float | None:
    """'thirty (30)', '30(thirty)', 'forty eight', '1,00,000' -> a number."""
    if m := re.search(r"\d[\d,]*(?:\.\d+)?", s):
        return float(m[0].replace(",", ""))
    if s.lower() == "first":
        return 1.0
    v = [WORD[w] for w in re.findall(r"[a-z]+", s.lower()) if w in WORD]
    if not v:
        return None
    return float(v[0] * 100 + sum(v[2:]) if len(v) > 1 and v[1] == 100 else sum(v))


def rupees(num: str, unit: str | None) -> float:
    return float(num.replace(",", "")) * {"l": 1e5, "c": 1e7}.get((unit or " ")[0].lower(), 1)


# ---------------------------------------------------------------- pages

def _printed_rows(chars):
    """Letters grouped into printed lines, top to bottom: [(top, bottom, left edges, right edges)]."""
    rows = []
    for c in sorted(chars, key=_middle):
        if rows and _middle(c) - rows[-1][0] < 3.2:
            rows[-1][1].append(c)
        else:
            rows.append((_middle(c), [c]))
    return [(min(c["top"] for c in r), max(c["bottom"] for c in r), np.array([c["x0"] for c in r]), np.array([c["x1"] for c in r])) for _, r in rows]


def _middle(c):
    return (c["top"] + c["bottom"]) / 2


def _columns(chars: list[dict], edges: list[dict], w: float, plain: str) -> str:
    """Text of one page. Two printed columns are read one after the other, not across. A heading or a paragraph as wide as
    the page is read where it stands, and what lies above and below it is looked at separately."""
    from pdfplumber.utils.text import extract_text
    ink = [c for c in chars if not c["text"].isspace()]
    if len(ink) < 600:
        return plain
    rows = _printed_rows(ink)

    def look(x):                                                     # which lines run across a strip 6 points wide, which have words on both sides of it
        cross = [bool(((b > x - 3) & (a < x + 3)).any()) for _, _, a, b in rows]
        return cross, [not c and bool((b <= x).any() and (a >= x).any()) for c, (_, _, a, b) in zip(cross, rows)]

    def cost(x):
        cross, both = look(x)
        return sum(cross) - .3 * sum(both), abs(x - w / 2), x
    x = min(cost(x) for x in np.arange(.38, .625, .005) * w)[2]
    cross, both = look(x)
    if sum(both) < 10 or sum(both) < .8 * sum(cross):
        return plain
    sides: dict = {}                                                 # ruled lines that go on over the gutter belong to a table
    for e in edges:
        if e["orientation"] == "h" and e["x1"] - e["x0"] > 15:
            s = sides.setdefault(round(e["top"] / 2), [False, False])
            s[0] |= e["x0"] < x - 20 and e["x1"] > x - 25
            s[1] |= e["x1"] > x + 20 and e["x0"] < x + 25
    ruled = [2 * y for y, s in sides.items() if all(s)]
    out, split, i = [], False, 0
    while i < len(rows):
        j = i
        while j < len(rows) and cross[j] == cross[i]:
            j += 1
        top = (rows[i - 1][1] + rows[i][0]) / 2 if i else -1e9
        end = (rows[j - 1][1] + rows[j][0]) / 2 if j < len(rows) else 1e9
        part = [c for c in chars if top <= _middle(c) < end]
        if not cross[i] and sum(both[i:j]) >= 5:
            two = [extract_text(z) if z else "" for z in ([c for c in part if (c["x0"] + c["x1"]) / 2 < x], [c for c in part if (c["x0"] + c["x1"]) / 2 >= x])]
            # A table of "cover | limit" also has a clear strip. Reading it down would lose which limit belongs to which cover.
            if sum(top - 3 <= y <= end + 3 for y in ruled) <= max(3, .12 * (j - i)) and all(np.mean([len(q) for q in t.splitlines()] or [0]) >= 26 for t in two):
                out, split, i = out + two, True, j
                continue
        out.append(extract_text(part) if part else "")
        i = j
    return "\n".join(t for t in out if t) if split else plain


def _readable(page):
    """Some fonts carry no letter table, so the page comes out as "(cid:54)(cid:83)". Their numbers are the usual order of
    letters 29 places lower. Used only when that gives real words."""
    odd = [(c, int(m[1])) for c in page.chars if (m := re.fullmatch(r"\(cid:(\d+)\)", c["text"]))]
    if len(odd) < 20:
        return page
    letters = {191: "fi", 192: "fl"} | {n: chr(n + 29) for n in range(3, 98)}
    text = "".join(letters.get(n, " ") for _, n in odd)
    if len(re.findall(r"(?<![a-z])(?:the|of|and|to|in|is|for|policy|insured)(?![a-z])", text, re.I)) < len(odd) / 60:
        return page
    for c, n in odd:
        c["text"] = letters.get(n, " ")
    return page


def _level(page):
    """The page without words printed sideways in its margin, which would land in the middle of its lines."""
    side = sum(not c["upright"] for c in page.chars)
    return page.filter(lambda o: o.get("upright", True)) if 0 < side < .2 * len(page.chars) else page


def pages(data: bytes, most=120) -> tuple[list[str], list[str]]:
    """(plain text per page, column-aware text per page)."""
    import pdfplumber
    plain, cols = [], []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages[:most]:
            p = _level(_readable(page))
            t = p.extract_text() or ""
            plain.append(t)
            cols.append(_columns(p.chars, p.edges, p.width, t) if t else "")
            page.close()
    return plain, cols


HEAD = re.compile(r"^(?:(?:section|part|clause|benefit)?\s*[-(]?(?:\d{1,2}(?:\.\d{1,2}){0,3}|[A-Za-z]{1,2}|[ivx]{1,5})?[.):\-]*\s+)?([A-Z][^.;]{2,75}?)\s*[:\-–]*$")
ITEM = re.compile(r"^(?:\(?[a-z]{1,4}[.)]|\(?[ivx]{1,5}[.)]|\d{1,2}(?:\.\d{1,2})*[.)]?\s|[•♦●▪*➢-])\s*", re.I)


REGIONS = [("definitions", r"\bdefinitions?\b|\bdefined\b"), ("exclusions", r"\bexclu(?:sions?|de|ded)\b|not covered|waiting period"), ("optional", r"\boptional|add-?ons?\b"),
           ("conditions", r"\bconditions?\b|claims? (?:procedure|process|settlement)|\bmoratorium|grievance|\bannexure|\bappendix"), ("cover", r"\bbenefits?\b|scope of cover|\bcoverages?\b|what we (?:pay|cover)")]


@dataclass
class Doc:
    """The whole policy as one line of text, with the page and the clause start of every position."""
    text: str
    starts: list[int]                 # where each page begins
    breaks: list[int]                 # where each clause or list item begins
    heads: list[tuple[int, str]]      # headings and where they are
    regions: list[tuple[int, str]] = field(default_factory=list)      # where the parts of the document begin

    @classmethod
    def of(cls, page_texts: list[str]):
        rows = [[re.sub(r"\s+", " ", x).strip() for x in p.splitlines()] for p in page_texts]
        often = Counter(x for r in rows for x in set(r) if x)
        limit = max(4, len(rows) // 3)
        out, starts, breaks, heads, at = [], [], [], [], 0
        for r in rows:
            starts.append(at)
            prev = ""
            for x in r:
                if not x or often[x] >= limit or re.fullmatch(r"(?:page\s*\|?\s*)?\d{1,3}(?:\s*(?:of|/)\s*\d{1,3})?", x, re.I):
                    continue
                h = HEAD.match(x)
                if h and len(x.split()) <= 11 and (sum(w[0].isupper() for w in h[1].split()) >= .5 * len(h[1].split())):
                    heads.append((at, h[1]))
                    breaks.append(at)
                elif ITEM.match(x) or prev.endswith((".", ":", ";")):
                    breaks.append(at)
                out.append(x)
                at += len(x) + 1
                prev = x
        d = cls(" ".join(out), starts, breaks or [0], heads)
        for i, h in heads:
            kind = next((k for k, rx in REGIONS if re.search(rx, h, re.I)), None)
            if kind:
                d.regions.append((i, kind))
        return d

    def region(self, i):
        k = bisect_right(self.regions, (i, "~")) - 1
        return self.regions[k][1] if k >= 0 else ""

    def page(self, i):
        return bisect_right(self.starts, i)

    def clause(self, a, b=None, most=420):
        """The sentence or list item around a match, never longer than `most`."""
        b = b or a
        s = self.breaks[max(bisect_right(self.breaks, a) - 1, 0)]
        dot = max((m.end() for m in re.finditer(r"(?<![A-Z\d]\.)(?<!\bRs)(?<!\bNo)\.\s+(?=[A-Z(])", self.text[s:a])), default=0)
        s = max(s + dot, a - most // 2)
        e = bisect_right(self.breaks, b)
        e = self.breaks[e] if e < len(self.breaks) else len(self.text)
        m = re.search(r"(?<!\bRs)(?<!\bNo)\.\s+(?=[A-Z(])", self.text[b:e])
        e = min(b + m.end() if m else e, max(s + most, b))
        q = self.text[s:e].strip()
        return q

    def defining(self, a):
        """Is this position inside 'X means ...'? Definitions describe a word, not a benefit."""
        s = self.breaks[max(bisect_right(self.breaks, a) - 1, 0)]
        return bool(re.match(r"^(?:[\d.)(a-z]{1,6}\s+)?[^.:]{2,70}\b(?:means?|refers to|is defined as|shall mean|is a healthcare|mean and include)\b", self.text[s:s + 120], re.I))


# ---------------------------------------------------------------- what to read

@dataclass(frozen=True)
class Aspect:
    key: str
    group: str
    name: str
    unit: str                          # days | months | hours | % | rupees | cover
    better: int                        # 1: more is better for the person, -1: less is better, 0: neither
    find: tuple[str, ...]              # patterns with one N or MONEY group, best first
    ask: str                           # the same thing as a question, for the search model
    avoid: str = r"(?!)"
    after: int = 0                     # how far past the match "avoid" also looks
    back: int = 0                      # and how far before it
    low: float = 1
    high: float = 1e9


PRE = r"(?:pre[- ]?hospitali[sz]ation|prior to|before|preceding|immediately before)"
ADM = r"(?:(?:the )?(?:date of )?(?:the )?(?:your |his |her |insured person[’'`]?s? )?(?:admission|hospitali[sz]ation))"
ASPECTS = [
    Aspect("initial_wait", "Waiting periods", "Wait before any illness is covered", "days", -1,
           (rf"(?:any )?(?:illness|disease)[^.]{{0,40}} within (?:the )?(?:first )?{N}\s*[- ]?days (?:from|of) (?:the )?(?:first |date of )?(?:policy )?(?:commencement|inception|start)",
            rf"(?:during|within|in) the first {N}\s*[- ]?(?:consecutive )?days (?:from|of|after)[^.]{{0,40}}(?:commencement|inception|start|policy)", rf"(?:first|initial) {N}[- ]?days?[- ]? waiting period", rf"(?:initial waiting period|{N}[- ]days? waiting period)(?: of)?\s*[:\-]?\s*(?:{N} days)?"),
           "How many days after the policy starts before any illness is covered?", r"critical|cancer|stroke|specified disease", low=7, high=120),
    Aspect("specific_wait", "Waiting periods", "Wait for listed treatments, such as cataract or hernia", "months", -1,
           (rf"(?:listed|specified|specific|following)[^.]{{0,90}}(?:shall be |are |will be )?(?:excluded|not covered)[^.]{{0,30}}(?:until|till|for|before)[^.\d]{{0,30}}(?:expiry of|completion of|first)?[’' ]*{LIST}{N}\s*(?:consecutive |continuous )?(months?|years?)",
            rf"(?:specific|specified|listed|named)(?: (?:disease|illness|ailment|procedure|treatment)s?)?[^.]{{0,40}}waiting period[^.\d]{{0,40}}{N}\s*(months?|years?)", rf"(?:during|in|within) the (first) (year)s?[^.]{{0,90}}(?:following|listed|specified)", rf"(?:cataract|hernia)[^.]{{0,160}}(?:waiting period|after|first|until)[^.\d]{{0,40}}{LIST}{N}\s*(?:consecutive |continuous )?(months?|years?)"),
           "How long is the waiting period for listed diseases and surgeries such as cataract, hernia and stones?", r"maternity|pre-?existing disease \(ped\)|bariatric|obesity|mental|psychiat|psycholog", low=3, high=48),
    Aspect("ped_wait", "Waiting periods", "Wait for illnesses you already have", "months", -1,
           (rf"pre-?\s?existing[^.]{{0,130}}(?:excluded|not (?:be )?covered|not (?:be )?payable)[^.]{{0,40}}(?:until|till|for|before)[^.\d]{{0,40}}(?:expiry of|completion of|first)?[’' ]*{LIST}{N}\s*(?:consecutive |continuous )?(months?|years?)",
            rf"pre-?\s?existing[^.]{{0,80}}(?:waiting period|covered after|wait)[^.\d]{{0,50}}{N}\s*(?:consecutive |continuous )?(months?|years?)", rf"{N}\s*(months?|years?)[^.]{{0,40}}(?:waiting period )?for (?:any |all )?pre-?\s?existing"),
           "How long before a pre-existing disease is covered?", r"prior to the (?:effective|date)|diagnosed by|within 48 months prior|maternity", low=3, high=60),
    Aspect("maternity_wait", "Waiting periods", "Wait before maternity is covered", "months", -1,
           (rf"(?:maternity|child ?birth|delivery|pregnan)[^.]{{0,200}}?(?:waiting period|only after|covered after|after|completion of|expiry of)[^.\d]{{0,60}}{N}\s*(?:consecutive |continuous )?(months?|years?)",
            rf"maternity[^.]{{0,60}}{N}\s*(months?|years?) waiting period", rf"waiting period of {N}\s*(months?|years?)[^.]{{0,100}}(?:maternity|child ?birth|delivery)"),
           "How long is the waiting period for maternity and childbirth?", r"infertil|sterili|new ?born baby (?:is|means)|week", low=6, high=84),
    Aspect("moratorium", "Waiting periods", "Years after which non-disclosure cannot be used against you", "months", -1,
           (rf"(?:completion of|after)\s*(?:the )?{N}\s*(?:continuous )?(months?|years?)[^.]{{0,60}}(?:no look ?back|not be contest|no (?:policy|claim)|contestable)", rf"{N}\s*(?:continuous )?(months?|years?)[^.]{{0,50}}(?:is|are) called (?:as )?(?:the )?moratorium", rf"moratorium period[^.]{{0,60}}?{N}\s*(?:continuous )?(months?|years?)"),
           "After how many years can the insurer no longer contest the policy for non-disclosure?", r"enhance", low=24, high=120),
    Aspect("pre_days", "What is covered", "Tests and medicines before admission", "days", 1,
           (rf"pre[- ]?hospitali[sz]ation[^.]{{0,220}}?{N}\s*(?:consecutive )?days?\b", rf"{N}\s*(?:consecutive )?days?,? ?(?:immediately )?(?:prior to|before|preceding) {ADM}", rf"(?:prior to|before) {ADM}[^.]{{0,30}}(?:up ?to|for|within) {N}\s*days"),
           "How many days of medical expenses before hospitalisation are paid?", r"notif|intimat|inform|document|submit|notice|post[- ]?hospitali[sz]ation[^.]{0,25}$", low=7, high=180),
    Aspect("post_days", "What is covered", "Follow-up care after discharge", "days", 1,
           (rf"post[- ]?hospitali[sz]ation[^.]{{0,220}}?{N}\s*(?:consecutive )?days?\b", rf"{N}\s*(?:consecutive )?days?,? ?(?:immediately )?(?:from|after|following|post) (?:the )?(?:date of )?(?:the )?(?:insured person[’'`]?s? )?(?:discharge|hospitali[sz]ation)"),
           "How many days of medical expenses after discharge are paid?", r"notif|intimat|inform|document|submit|submission|within|notice|completion of", low=15, high=365),
    Aspect("ambulance", "What is covered", "Road ambulance", "rupees", 1,
           (rf"(?:road )?ambulance[^.]{{0,170}}?{MONEY}", rf"{MONEY}[^.]{{0,60}}(?:for|towards|on) (?:road |emergency )?ambulance"),
           "How much is paid for a road ambulance?", r"air ambulance|room rent|\bicu\b|deductible", low=500, high=100000),
    Aspect("day_care", "What is covered", "Procedures under 24 hours (day care)", "cover", 1, (r"day[- ]?care (?:treatment|procedure|surger)",), "Are day care procedures covered?"),
    Aspect("ayush", "What is covered", "Ayurveda, homeopathy and other AYUSH care", "cover", 1, (r"\bayush\b(?! hospital| day| medical prac)|ayurved\w+|alternative treatment|other than allopath\w*|non[- ]allopath\w*",), "Is AYUSH treatment such as Ayurveda or homeopathy covered?"),
    Aspect("home_care", "What is covered", "Treatment at home (domiciliary)", "cover", 1, (r"domiciliary|home[- ]?care treatment|home ?hospitali[sz]ation",), "Is domiciliary treatment at home covered?"),
    Aspect("modern", "What is covered", "Robotic surgery and other modern treatments", "cover", 1, (r"modern treatment|following procedures will be covered|advanced? treatment|robotic surger|expenses either as in-?patient[^.]{0,60}day care",), "Are robotic surgery and other modern treatments covered?"),
    Aspect("donor", "What is covered", "Organ donor's surgery", "cover", 1, (r"organ donor|donor[’']?s? (?:medical )?expenses|harvesting",), "Are the organ donor's hospital expenses covered?", r"is (?:the )?donor"),
    Aspect("maternity", "What is covered", "Maternity", "cover", 1, (r"maternity|child ?birth|traceable to pregnancy",), "Are maternity and childbirth expenses covered?"),
    Aspect("newborn", "What is covered", "Newborn baby", "cover", 1, (r"new[- ]?born(?: baby| child)?|baby (?:from birth|cover)|day one baby",), "Is a newborn baby covered from birth?"),
    Aspect("opd", "What is covered", "Doctor visits without admission (OPD)", "cover", 1, (r"\bopd\b|out[- ]?patient (?:treatment|expenses|consultation|cover|care|benefit)|treatment as an out-?patient",), "Are outpatient consultations covered?", r"\bnot in\b|\bhiv\b|network provider"),
    Aspect("air_ambulance", "What is covered", "Air ambulance", "cover", 1, (r"air ambulance",), "Is an air ambulance covered?"),
    Aspect("checkup", "What is covered", "Free health check-up", "cover", 1, (r"health check[- ]?ups?|preventive (?:health )?check|medical check[- ]?up",), "Is a health check-up paid for?"),
    Aspect("cash", "What is covered", "Daily cash while in hospital", "cover", 1, (r"(?:daily|hospital) (?:hospital )?cash|daily allowance|convalescence",), "Is a daily cash allowance paid during hospitalisation?"),
    Aspect("restore", "Extra cover", "Sum insured refilled after a claim", "cover", 1, (r"(?:re-?instate|restor|refill|recharg|replenish)\w*[^.]{0,40}sum insured|sum insured[^.]{0,40}(?:re-?instate|restor|refill|recharg|replenish)|(?:restor|re-?instate|refill|recharg)\w* (?:benefit|of (?:base )?sum)",), "Is the sum insured restored after it is used up?"),
    Aspect("bonus", "Extra cover", "Bonus for each year without a claim", "%", 1,
           (rf"(?:cumulative|no[- ]claims?) bonus[^.]{{0,120}}?(?:increas\w*|bonus of|at the rate of|@|equal to|equivalent to)[^.\d]{{0,30}}{N}\s*(?:%|per ?cent)", rf"(?:sum insured|limit of indemnity)[^.]{{0,60}}increased by {N}\s*(?:%|per ?cent)[^.]{{0,120}}claim[- ]free", rf"no claim[^.]{{0,160}}(?:we will )?increase[^.]{{0,60}} by {N}\s*(?:%|per ?cent)", rf"{N}\s*(?:%|per ?cent)[^.]{{0,90}}(?:for|in respect of) (?:each|every) claim[- ]free", rf"{N}\s*(?:%|per ?cent)[^.]{{0,80}} as (?:a )?(?:cumulative|no[- ]claims?) bonus", rf"no[- ]claim[- ]discount[^.]{{0,100}}?{N}\s*(?:%|per ?cent)"),
           "By what percentage does the sum insured grow for each claim-free year?", r"reduc|decreas|exhaust|re-?instat", low=1, high=200),
    Aspect("bonus_max", "Extra cover", "Most the bonus can reach", "%", 1,
           (rf"bonus[^.]{{0,260}}?(?:maximum(?: of| up ?to)?|up ?to|not exceed(?:ing)?|accumulated? up ?to|cap(?:ped)?(?: at| of)?|exceed)\s*(?:a maximum of )?{N}\s*(?:%|per ?cent)", rf"claim[- ]free[^.]{{0,120}}maximum(?: of)?\s*{N}\s*(?:%|per ?cent)"),
           "What is the maximum cumulative bonus?", r"reduc\w+ by", low=5, high=700),
    Aspect("notice_planned", "Deadlines", "Tell the insurer before a planned admission", "hours", -1,
           (rf"{N}\s*(hours?|hrs|days?)[^.]{{0,30}}(?:prior to|before)[^.]{{0,60}}(?:admission|hospitali[sz]ation|planned)", rf"planned[^.]{{0,140}}?{N}\s*(hours?|hrs|days?)[^.]{{0,20}}(?:prior|before|in advance)"),
           "How long before a planned hospitalisation must the insurer be told?", r"expenses|provided with|pre[- ]?hospitali|less than|minimum|consecutive|medical expense", back=60, low=12, high=360),
    Aspect("notice_emergency", "Deadlines", "Tell the insurer after an emergency admission", "hours", 1,
           (rf"(?:within|not later than) (?:maximum )?{N}\s*(hours?|hrs|days?)[^.]{{0,80}}emergency", rf"emergenc[^.]{{0,170}}?(?:within|not later than) {N}\s*(hours?|hrs|days?)", rf"(?:within) {N}\s*(hours?|hrs) (?:of|from|after)[^.]{{0,30}}(?:admission|hospitali[sz]ation)"),
           "Within how many hours of an emergency admission must the insurer be told?", r"ambulance|treatment within|evacuat|discharge", low=6, high=240),
    Aspect("papers", "Deadlines", "Send papers for a reimbursement claim", "days", 1,
           (rf"(?:document|claim|bills?|papers|reimbursement)[^.]{{0,220}}?within {N}\s*days (?:of|from|after)[^.]{{0,60}}(?:date of )?discharge", rf"within {N}\s*days (?:of|from|after)[^.]{{0,30}}discharge"),
           "Within how many days of discharge must claim documents be sent?", r"settle|the company shall|we (?:shall|will) (?:settle|pay)|post[- ]?hospitali[sz]ation expenses", low=5, high=120),
    Aspect("free_look", "Deadlines", "Return the policy for a refund (free look)", "days", 1, (rf"free ?look.{{0,330}}?{N}\s*days",), "How many days is the free look period?", r"(?!)", low=10, high=60),
    Aspect("grace", "Deadlines", "Renew late without losing credit (grace period)", "days", 1,
           (rf"(?:renewed|renewal)[^.]{{0,120}}grace period of {N}\s*days", rf"grace period of {N}\s*days[^.]{{0,80}}(?:renew|continuity)", rf"grace period[^.]{{0,60}}?{N}\s*days", rf"renew[^.]{{0,60}}within {N}\s*days (?:from|of)[^.]{{0,30}}expiry"),
           "How many days is the grace period for renewal?", r"instal|monthly", after=70, low=7, high=60),
]
BY_KEY = {a.key: a for a in ASPECTS}
GROUPS = list(dict.fromkeys(a.group for a in ASPECTS))
PLAN = re.compile(r"\b(?:silver|gold|platinum|diamond|plan [a-d]\b|variant|as (?:opted|chosen|applicable|may be the case)|whichever plan)", re.I)
OPTIONAL = re.compile(r"optional|add-?on|on payment of (?:an )?additional premium|if opted|only if (?:this|the) (?:cover|benefit|option)|opting", re.I)
PAYS = re.compile(r"(?:\bwe\b|\bcompany\b|\binsurer\b|policy)[^.]{0,40}\b(?:will|shall|agrees? to)\b[^.]{0,30}\b(?:pay|cover|indemnif|reimburse|provide|offer|arrange)|\b(?:is|are|will be|shall be|stands?) (?:also |automatically )?(?:covered|paid|refunded|payable|reimbursed|admissible|available|provided|re-?instated|restored)|(?:covered|payable) up ?to|\bcovers?\b|shall also include|entitled|eligible for|we (?:pay|cover)|limited to|up ?to|100%", re.I)
DENIES = re.compile(r"(?:\bnot (?:be )?(?:cover|pay|liab|admiss|applic|avail)|excluded|excluding all|no (?:cover|benefit|claim(?! bonus| discount))\b|does not (?:cover|pay)|code[- –]*excl)", re.I)


def _months(v, unit):
    return v * 12 if unit and unit.lower().startswith("y") else v


def _hours(v, unit):
    return v * 24 if unit and unit.lower().startswith("d") else v


def _figures(doc: Doc, a: Aspect):
    """[(rank, value, start, end)] for every place that states this figure."""
    out = []
    for rank, rx in enumerate(a.find):
        for m in re.finditer(rx.replace("[^.]", r"(?:[^.]|(?<=\d)\.(?=\d)|(?<=\bRs)\.)"), doc.text, re.I):
            g = [x for x in m.groups() if x]
            if not g:
                continue
            ctx = m[0]
            if re.search(a.avoid, doc.text[max(0, m.start() - a.back):m.end() + a.after], re.I):
                continue
            unit = g[1] if len(g) > 1 else None
            v = rupees(g[0], unit) if a.unit == "rupees" else number(g[0])
            if v is None:
                continue
            k = m.start(next(i for i in range(1, len(m.groups()) + 1) if m[i]))
            if (tens := re.search(rf"\b({'|'.join(TENS)})[ -]$", doc.text[max(0, k - 9):k], re.I)) and v < 10:
                v += WORD[tens[1].lower()]                           # a greedy gap took the "thirty" of "thirty six"
            v = _months(v, unit) if a.unit == "months" else _hours(v, unit) if a.unit == "hours" else v
            if not a.low <= v <= a.high:
                continue
            more = []
            # "24/48 months", "30 days or 60 days", "Rs 3,000 or Rs 5,000": the other figures belong to other plans or illnesses
            if a.unit in ("months", "days", "hours"):
                e = k + len(g[0])
                near = re.search(rf"(?:\b{_N0}\s*{_U}?\s*(?:/|\bor\b)\s*)+$", doc.text[max(0, k - 60):k], re.I)
                far = re.match(rf"\s*{_U}?(?:\s*(?:/|,|or)\s*{_N0}\s*{_U}?)+", doc.text[e:e + 70], re.I)
                for n, u in re.findall(rf"{N}\s*({_U})?", (near[0] if near else "") + (" " + far[0] if far and re.search(rf"(?:/|or)\s*{_N0}\s*{_U}", far[0], re.I) else ""), re.I):
                    w = number(n)
                    u = (u or unit or "").lower()
                    if w is not None:
                        more.append(w / 30 if a.unit == "months" and u.startswith("d") else _months(w, u) if a.unit == "months" else _hours(w, u) if a.unit == "hours" else w)
            elif a.unit == "rupees":
                more = [rupees(x, u) for x, u in re.findall(MONEY, doc.clause(m.start(), m.end())[len(ctx):], re.I)] if " or " in doc.clause(m.start(), m.end()) else []
            low = 4 * doc.defining(m.start()) + (a.group != "Deadlines" and bool(re.search(r"submit|submission|documents", doc.clause(m.start(), m.end()), re.I)))
            out.append((rank + low, v, m.start(), m.end(), [x for x in more if min(a.low, 3) <= x <= a.high]))
    return sorted(out, key=lambda x: (x[0], x[2]))


def _cover(doc: Doc, a: Aspect):
    rx, best = a.find[0], None
    heads = [(i, h) for i, h in doc.heads if re.search(rx, h, re.I)]
    for i, h in heads + [(m.start(), "") for m in re.finditer(rx, doc.text, re.I)]:
        region = doc.region(i)
        if doc.defining(i) or re.search(a.avoid, doc.text[max(0, i - 60):i + 60], re.I):
            continue
        body = doc.text[i:i + 420] if h else doc.clause(i)
        no, yes = DENIES.search(body), PAYS.search(body)
        if region == "definitions" and not re.search(r"admissible|we will pay|shall (?:pay|reimburse)|is covered", body, re.I):
            continue
        if h and no and no.start() > 150 and region in ("cover", "optional"):
            no, yes = None, yes or no
        weak = not no and not yes
        if weak:                                                     # an item in a list: the sentence above the list says which kind
            if region == "exclusions":
                no = True
            elif region in ("cover", "optional") and PAYS.search(doc.text[max(0, i - 900):i]):
                yes = True
            else:
                continue
        # "We will pay ... provided the claim is not excluded" is still a benefit: the first verb decides
        denied = bool(no) and (not yes or not weak and no.start() < yes.start() or region == "exclusions" and not re.search(r"\b(?:is|are|will be|shall be) (?:covered|payable)|we will pay", body, re.I))
        some = re.search(r"(?:applicable|available|only|under|for)[^.]{0,40}\b(?:silver|gold|platinum|diamond|plus|premium)\b[^.]{0,30}(?:\bplans?\b|variant|\bonly\b)", body[:240], re.I)
        state = "excluded" if denied else "some plans" if some else "optional" if region == "optional" or OPTIONAL.search(h + " " + body[:200]) else "covered"
        score = 4 * bool(h) + 2 * (bool(yes) and not weak) + (region in ("cover", "optional")) - (region == "conditions")
        cand = (.5 * (state == "covered" and a.key == "restore") + (3 if state != "excluded" else 2) if h else (2 if state != "excluded" and not weak else 1), score, -i, state, i, h)
        best = max(best, cand) if best else cand
    if not best:
        return None
    _, _, _, state, i, h = best
    q = doc.text[i:i + 420].strip() if h else doc.clause(i)
    limit = ""
    nxt = next((p for p, _ in doc.heads[bisect_right(doc.heads, (i + len(h), "~")):] if p > i + 60), i + 300)
    near = doc.text[i:min(i + 300, nxt)] if h else doc.text[i:i + 110]                  # a limit in the next section is not this one's
    if state != "excluded" and a.key != "cash":
        if m := re.search(rf"(?:up ?to|maximum(?: of)?|not exceed(?:ing)?|limited to|limit of|subject to)[^.\d]{{0,40}}(?:{MONEY}|{N}\s*(?:%|per ?cent) of (?:the )?(?:base |basic )?sum)", near, re.I):
            v = rupees(m[1], m[2]) if m[1] else number(m[3])
            limit = f", up to ₹{_inr(v)}" if m[1] else f", up to {v:g}% of the sum insured" if v < 100 else ", up to the sum insured"
        elif re.search(r"up ?to (?:the )?(?:base |basic |available )?(?:sum insured|SI\b)|100% of", near, re.I):
            limit = ", up to the sum insured"
    word = {"covered": "Covered", "optional": "Optional extra", "excluded": "Not covered", "some plans": "Only on some plans"}[state]
    return {"state": state, "value": None, "text": word + limit, "quote": (doc.text[i:min(i + 420, nxt)] if h and nxt - i > 120 else q[:420]).strip(), "page": doc.page(i)}


def show(a: Aspect, v: float) -> str:
    if a.unit == "rupees":
        return f"₹{_inr(v)}"
    if a.unit == "%":
        return f"{v:g}%"
    if a.unit == "months":
        return f"{v / 12:g} years" if v >= 24 and v % 12 == 0 else "1 year" if v == 12 else f"{v:g} months"
    return f"{v:g} {a.unit}"


def _inr(v):
    s = str(int(round(v)))
    head, tail = s[:-3], s[-3:]
    return ",".join([*re.findall(r"\d{1,2}(?=(?:\d{2})*$)", head), tail]) if head else tail


def read(page_texts: list[str]) -> dict[str, dict]:
    """{aspect key: {state, value, values, text, quote, page}}"""
    doc = Doc.of(page_texts)
    out = {}
    for a in ASPECTS:
        if a.unit == "cover":
            out[a.key] = _cover(doc, a) or {"state": "missing", "value": None, "text": "Not found", "quote": None, "page": None}
            continue
        hits = _figures(doc, a)
        if not hits and a.key == "maternity_wait":                   # stated under the maternity heading without naming maternity again
            for i, h in doc.heads:
                if re.search("maternity", h, re.I) and not doc.defining(i) and (m := re.search(rf"waiting period(?: of)?\s*{N}\s*(months?|years?)", doc.text[i:i + 2600], re.I)):
                    hits = [(0, _months(number(m[1]), m[2]), i + m.start(), i + m.end(), [])]
                    break
        if not hits and a.key == "ambulance" and (c := _cover(doc, Aspect(a.key, a.group, a.name, "cover", 1, (r"(?<!air )ambulance",), a.ask))):
            out[a.key] = c
            continue
        if not hits:
            out[a.key] = {"state": "missing", "value": None, "text": "Not found", "quote": None, "page": None}
            continue
        top = [h for h in hits if h[0] == hits[0][0]]
        h = top[0]
        plans = [x for x in top if PLAN.search(doc.clause(x[2], x[3]))]
        vals = sorted({v for x in ([h, *plans] if len(plans) > 1 else [h]) for v in (x[1], *x[4])})
        quote = doc.clause(h[2], h[3])
        if a.key == "bonus" and re.search(r"discount", quote, re.I) and re.search("premium", quote, re.I):
            out[a.key] = {"state": "varies", "value": None, "values": vals, "text": f"{h[1]:g}% off the premium instead", "quote": quote, "page": doc.page(h[2])}
            continue
        if len(vals) > 1:
            text = " or ".join(show(a, v) for v in vals[:4]) if len(vals) <= 4 else f"{show(a, vals[0])} to {show(a, vals[-1])}"
            out[a.key] = {"state": "varies", "value": None, "values": vals, "text": text, "quote": quote, "page": doc.page(h[2])}
        else:
            out[a.key] = {"state": "value", "value": h[1], "text": show(a, h[1]), "quote": quote, "page": doc.page(h[2])}
    return out


def passages(page_texts: list[str], size=700, most=500):
    """[{page, text}] for searching: whole clauses, short ones joined to the next."""
    doc, out, cur, at = Doc.of(page_texts), [], "", 0
    cuts, titles = [*doc.breaks, len(doc.text)], {i for i, _ in doc.heads}
    for s, e in zip(cuts, cuts[1:]):
        t = doc.text[s:e].strip()
        if cur and (len(cur) + len(t) > size or len(cur) > 200 and s in titles or doc.page(s) != doc.page(at)):
            out.append({"page": doc.page(at), "text": cur})
            cur = ""
        if not cur:
            at = s
        cur = f"{cur} {t}".strip()
        while len(cur) > size * 1.4:
            k = cur.rfind(". ", 0, size) + 1 or size
            out.append({"page": doc.page(at), "text": cur[:k].strip()})
            cur = cur[k:].strip()
    if cur:
        out.append({"page": doc.page(at), "text": cur})
    return [p for p in out if len(p["text"]) > 40][:most]
