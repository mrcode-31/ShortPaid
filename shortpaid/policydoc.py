"""Read a whole policy document.

The certificate is read first, because it says what the person bought: the sum insured, the dates and which optional
covers were taken. The wording that follows describes every option, chosen or not, so clauses of options that were not
taken are removed before any rule is read. A rule that holds only in some cases is reported, never filled in.
"""
from __future__ import annotations

import itertools
import re
from collections import Counter
from datetime import date, datetime

from . import clausemodel, clauses, llm as llms, verdict

INSURERS = {
    "Niva Bupa": r"niva bupa|max bupa", "Star Health": r"star health", "Care Health": r"care health|religare health", "HDFC ERGO": r"hdfc ergo", "ICICI Lombard": r"icici lombard",
    "Aditya Birla": r"aditya birla health", "ManipalCigna": r"manipal ?cigna", "Tata AIG": r"tata aig", "Bajaj Allianz": r"bajaj (?:allianz )?general|bajaj allianz", "SBI General": r"sbi general",
    "Reliance General": r"reliance general", "Go Digit": r"go digit", "Acko": r"\backo\b", "Galaxy Health": r"galaxy health", "Narayana Health": r"narayana health insurance",
    "Cholamandalam MS": r"chola(?:mandalam)? ms", "Royal Sundaram": r"royal sundaram", "Future Generali": r"future generali", "IFFCO Tokio": r"iffco[- ]tokio", "Universal Sompo": r"universal sompo",
    "Bharti AXA": r"bharti axa", "Navi": r"navi general", "Magma": r"magma (?:hdi|general)", "Liberty General": r"liberty general", "Zurich Kotak": r"kotak (?:mahindra )?general", "New India": r"new india assurance", "National": r"national insurance co",
    "Oriental": r"oriental insurance co", "United India": r"united india insurance"}
DAY = r"(\d{1,2}[/.-](?:\d{1,2}|[A-Za-z]{3,9})[/.-]\d{4}|\d{1,2}(?:st|nd|rd|th)? [A-Za-z]{3,9},? \d{4})"
PERIOD = r"(?:period of (?:insurance|cover(?:age)?)|(?:policy|insurance|cover(?:age)?|risk) period|validity(?: period)?|term of (?:policy|cover|insurance))"
STARTS = rf"(?:policy commencement|commencement date|(?:policy|cover(?:age)?|risk|insurance) (?:start|starts|commences|inception|begins|effective)|start date|date of (?:commencement|inception)|inception date|effective (?:date|from)|valid from|(?:commences|begins|starts|effective)(?: on| from)|in(?:surance|sured| force) from|{PERIOD})"
ENDS = r"(?:policy expiry|expiry date|date of expiry|end date|valid (?:until|till|up ?to)|(?:expires|ends) on|to midnight of|(?:policy|cover(?:age)?|risk|insurance) (?:end|ends|expires|expiry))"
TREATMENT = re.compile(r"cataract|hernia|hysterectomy|uterus|knee|\bhip\b|joint|gall|cholecyst|dialysis|stone|lithotrip|piles|h(?:a)?emorrhoid|fissure|fistula|maternity|delivery|caesarean|cesarean|append[ie]c|angioplast|bypass|cardiac|heart|"
                       r"tonsil|sinus|thyroid|prostate|chemotherap|radiotherap|cancer|stroke|spine|spinal|disc\b|varicose|hydrocele|fracture|ligament|arthroscop|transplant|psychiatr|mental|robotic|stem cell|dengue|malaria|\beye\b|\bear\b", re.I)
RUPEES = r"(?:inr|rs\.?|₹)"
OPTION = re.compile(r"^(?:\d{1,2}\.\s*)?([A-Za-z][^:\n]{2,70}?)\$?\s*[-:]?\s*\b(not opted|not applicable|not selected|not chosen|not covered|opted|yes|no)$", re.I)
HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)\.?\s+([A-Z].{2,80})$")
ITEM = re.compile(r"^(?:\(?[a-z]{1,4}\)|[a-z]\.|[ivx]{1,4}\.|\d{1,2}(?:\.\d{1,2})*[.)]|\d{1,2}(?:\.\d{1,2})+|[•♦●▪*]|note:|section )\s*", re.I)
STRONG = r"pro-?rat|\bratio\b|rateabl|associated? medical|room rent[^.]*\d|co-?pay[^.]*\d|deductible[^.]*\d|sub-?limit|expenses not covered|non-?medical|non-?payable"
CUE = re.compile(STRONG + r"|entitled (?:room )?category|room rent|\broom\b[^.]{0,40}\d+(?:\.\d+)?\s*%|room,? boarding|(?:costl|dear|expensive)\w*[^.]{0,20}room|room[^.]{0,30}(?:costl|dearer|more)|room type|higher (?:room|category)|differential room|single (?:private )?room|proportion|co-?pay|deductible|intensive care|\bicu\b|consumables|annexure i\b|sum insured per day|same (?:percentage|proportion|share)|own share|(?:room|accommodation|rent)[^.]{0,40}above", re.I)
SPECIAL = re.compile(r"higher room|room category|\bages?\b|aged|years|senior|non-?network|outside|zone|\bcit(?:y|ies)\b|\btier|re-?im|cataract|opted|choose|\boption|range of|depending|network|volunt|opting|treatment (?:for|of)|\b(?:silver|gold|platinum|diamond)\b|\d\s*%?\s*(?:/|or)\s*\d+(?:\.\d+)?\s*%", re.I)
NO_ROOM_LIMIT = re.compile(r"room (?:rent|type|category)(?: capping| limit)?\s*[-:]?\s*(?:is )?(?:covered )?(?:up to\s+(?:the )?(?:base )?sum\b(?: insured)?|at actuals?|no (?:limit|cap(?:ping)?|sub-?limit|restriction)|any room)"
                           r"|no (?:limit|cap(?:ping)?|sub-?limit|restriction) (?:on|for) room(?: rent)?", re.I)


def _key(name):
    """'Co-payment (Add-on)' and 'Co-Payment:' are the same option. 'Safeguard' and 'Safeguard+' are not."""
    return re.sub(r"[^a-z+]", "", re.sub(r"\([^)]*\)", "", name.lower()))


def _day(s) -> date | None:
    s = re.sub(r"[/. ,]+", "-", re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", s))
    for f in ("%d-%m-%Y", "%d-%b-%Y", "%d-%B-%Y"):
        try:
            return datetime.strptime(s, f).date()
        except ValueError:
            pass
    return None


def certificate(text: str) -> dict:
    """What the person bought: {sum_insured, starts, ends, insurer, options, terms}. Anything not stated is left out."""
    out: dict = {"options": {}, "terms": {}}
    sums = []
    for m in re.finditer(rf"^(\w+ )?(?:sum (?:insured|assured)|(?:cover(?:age)?|insured) amount|amount of cover)(?: [a-z()]+){{0,4}}\s*[:\-]?\s*{RUPEES}\s*(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|lacs?|crores?)?\b"
                         rf"|(\w+\s+)?sum insured\s*(?:\(?{RUPEES}\)?|[:\-]|is\b|\s)*\s*(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|lacs?|crores?)?", text, re.I | re.M):
        first, num, unit = (m[1], m[2], m[3]) if m[2] else (m[4], m[5], m[6])
        v = float(num.replace(",", "")) * {"l": 1e5, "c": 1e7}.get((unit or " ")[0].lower(), 1)
        kind = (first or "").strip().lower()
        if len(text) > 6000 and m.start() > 1500 and re.search(r"illustrat|example|scenario", text[max(0, m.start() - 250):m.start()], re.I):
            continue
        if re.match(r"\s+\d[\d,.]* ?(?:lakhs?|lacs?|crores?)\b", text[m.end():m.end() + 30], re.I):
            continue                                                 # a table with a column for each sum on sale
        if 50_000 <= v <= 1e8 and kind not in ("accident", "accidental", "death", "bonus", "previous", "booster"):
            sums.append((kind == "base", v, re.sub(r"\s+", " ", m[0][len(first or ""):] if kind != "base" else m[0]).strip()))
    front = text if len(text) < 60_000 else text[:15_000]            # a long wording has example dates further on
    for name, rx in (("starts", rf"{STARTS}[^\n\d]{{0,40}}{DAY}"), ("ends", rf"(?:{ENDS}|{PERIOD}[^\n]{{0,60}}?(?:\bto\b|\buntil\b|\btill\b|[-–]))[^\n\d]{{0,30}}{DAY}")):
        m = re.search(rx, front, re.I)
        if m and _day(m[1]):
            out[name] = _day(m[1])
    if "starts" not in out:                                          # whatever the labels say, two dates a year apart on the first page are the period
        days = [d for d in map(_day, re.findall(DAY, text[:1500])) if d]
        for a, b in itertools.combinations(sorted(set(days)), 2):
            if 363 <= (b - a).days <= 366:
                out["starts"], out["ends"] = a, b
                break
    # A wording on its own lists the sums on sale, not the one bought. A certificate has the policy dates.
    best = ([s for s in sums if s[0]] or sums) if "starts" in out or len(text) < 3000 else []
    if best and (best[0][0] or len({s[1] for s in best}) == 1):      # several different sums and none marked as the base: ask the person
        out["terms"]["sum_insured"] = {"value": best[0][1], "quote": best[0][2]}
    seen = Counter({k: len(re.findall(rx, text, re.I)) for k, rx in INSURERS.items()})
    top = seen.most_common(2)
    if top[0][1] and top[0][1] > 2 * top[1][1]:                      # a ported policy also names the old insurer once or twice
        out["insurer"] = top[0][0]
    for raw in text.splitlines():
        line = raw.strip()
        if m := re.match(rf"^(?:[A-Z\d]{{1,2}}\s*[:.)]\s*)?([A-Za-z][A-Za-z \-/]{{4,60}}?)\s+(yes|no|opted|not opted)\s+(-|–|nil|(\d{{1,2}})\s*%|{RUPEES}\s*([\d,]+))$", line, re.I):      # option, chosen or not, value
            taken = m[2].lower() in ("opted", "yes")
            out["options"].setdefault(_key(m[1]), {"name": m[1].strip(" -:"), "taken": taken, "quote": line})
            if f := "copay_pct" if re.search(r"co-?pay", m[1], re.I) else "deductible" if re.search("deductible", m[1], re.I) else None:
                v = m[4] if f == "copay_pct" else m[5]
                if v or not taken:
                    out["terms"].setdefault(f, {"value": float(v.replace(",", "")) if taken else 0.0, "quote": line})
        elif m := OPTION.match(line):
            out["options"].setdefault(_key(m[1]), {"name": m[1].strip(" -:"), "taken": m[2].lower() in ("opted", "yes"), "quote": line})
        elif m := re.match(r"^(?:\d{1,2}\.\s*)?((?:(?:voluntary|compulsory|mandatory|basic|standard|policy) )?co-?pay(?:ment)?(?: (?:percentage|chosen|selected|opted))?)\s*[-:]?\s*(?:opted|yes)?\s*[-:,]?\s*(\d{1,2})\s*(?:%|per ?cent)(?:,? (?:on|of|for) (?:all|each|every|any)(?: and every)?(?: admissible)? claims?)?$", line, re.I):
            out["terms"].setdefault("copay_pct", {"value": float(m[2]), "quote": line})
        elif "starts" in out and (m := re.match(r"^(?:[a-z]+ ){0,3}co-?pay(?:ment)?(?: [a-z]+){0,5}\s*[-:]?\s*(\d{1,2})\s*%$", line, re.I)) and not re.search(r"\bif\b|zone|age|senior|above|network|room|\bno\b|\bnot\b", line, re.I):
            out["terms"].setdefault("copay_pct", {"value": float(m[1]), "quote": line})
        elif m := re.match(rf"^(?:\d{{1,2}}\.\s*)?((?:annual |aggregate |voluntary |compulsory |chosen )*deductible(?: (?:chosen|opted|amount|per year|per claim))?)\s*[-:]?\s*(?:opted|yes)?\s*[-:,]?\s*{RUPEES}\s*([\d,]+)$", line, re.I):
            out["terms"].setdefault("deductible", {"value": float(m[2].replace(",", "")), "quote": line})
    for k, o in out["options"].items():
        f = "copay_pct" if re.fullmatch(r"(voluntary)?copay(ment)?", k) else "deductible" if re.fullmatch(r"(annual|aggregate|voluntary)*deductible", k) else None
        if f and not o["taken"]:
            out["terms"].setdefault(f, {"value": 0.0, "quote": o["quote"]})
    return out


def _sections(lines):
    """Yield (number, title, optional, lines). Text before the first heading has no number."""
    num, title, optional, body = "", "", False, []
    under = None
    for line in lines:
        if re.fullmatch(r"optional (?:benefit|cover|coverage)s?\s*:?", line, re.I):
            under = "next"
            continue
        m = HEADING.match(line)
        # A lone "3." is a list item unless it is the next chapter.
        if m and ("." in m[1] or not num or int(m[1]) == int(num.split(".")[0]) + 1):
            yield num, title, optional, body
            num, title, body = m[1], m[2].strip(" :"), []
            chapter = num.split(".")[0]
            under = chapter if under == "next" else under if under == chapter else None
            optional = under is not None
        body.append(line)
    yield num, title, optional, body


def _items(text, options):
    """The document as list items and paragraphs, without options that were not taken, and the names of those left out."""
    lines = [re.sub(r"\s+", " ", x).strip() for x in text.splitlines()]
    often = {x for x, n in Counter(lines).items() if x and n >= 5}   # running headers and footers cut clauses in two
    lines = [x for x in lines if x not in often]
    items, left, off = [], {}, ""
    for num, title, optional, body in _sections(lines):
        if off and num.startswith(off + "."):
            continue
        off, o = "", options.get(_key(title))
        if title and ((o and not o["taken"]) or (optional and options and not o)):
            off = num
            if any(CUE.search(x) for x in body):
                left[_key(title)] = title
            continue
        cur: list[str] = []
        for x in body:
            if cur and (not x or ITEM.match(x)) and not re.search(r"(?:limits?|following|below|\bor)\s*:?-?$", cur[-1], re.I):
                items.append(" ".join(cur))
                cur = []
            if x:
                cur.append(x)
        items.append(" ".join(cur))
    return items, list(left.values())


def passages(text: str, options: dict, size=900, most=80):
    """The clauses worth reading, strongest first, and the options whose clauses were left out."""
    items, left = _items(text, options)
    keep = []
    for p in items:
        if len(p) < 20 or not CUE.search(p) or re.match(r"^[\d.\s]*[\w\-/() ]{3,60}\bmeans\b", p) and not re.search(r"associated? medical", p, re.I):
            continue
        while p:                                                     # long passages are cut at the end of a sentence
            cut = len(p) if len(p) <= size else (p.rfind(". ", 0, size) + 1 or size)
            keep.append(p[:cut].strip())
            p = p[cut:].strip()
    keep = [p for p in dict.fromkeys(keep) if CUE.search(p)]
    return sorted(keep, key=lambda p: not re.search(STRONG, p, re.I))[:most], left


def _sentence(quote, passage):
    at = passage.lower().find(quote.lower()[:60])
    if at < 0:
        return quote
    start, end = passage.rfind(". ", 0, at) + 1, passage.find(". ", at + len(quote) - 1)
    return passage[start:end + 1 if end >= 0 else None].strip()


def only_sometimes(field, quote, passage, whole_document, plans=False):
    """True when a rule depends on something the policy text cannot tell us, such as age, room, city or treatment."""
    if field == "sublimit":
        return whole_document                                        # a document lists limits for many treatments; the claim is for one
    s = _sentence(quote, passage)
    if field.startswith(("room_cap", "icu_cap")):
        return bool(re.search(r"\bif (?:you |the insured )?(?:have )?opt(?:s|ed)?\b(?! (?:for|to stay in) an? (?:room|higher))|discount|optional|\bplan\b", s, re.I)
                    or re.search(r"\bOR\b", passage)                # "1% of the sum insured OR a single private room", by plan
                    or plans and len(re.findall(r"\d\s*%|rs\.?\s*\d", passage, re.I)) > 1)
    if field not in ("copay_pct", "deductible"):
        return False
    return bool(SPECIAL.search(s) or field == "copay_pct" and re.search(r"not exceed|up ?to \d", s, re.I) or re.search(r"\bif\b|in case|\bwhere\b|\bwhen\b", s, re.I) and not re.search(r"(each|every|all|any)\b[^.]{0,30}\bclaims?", s, re.I))


def _associated(text):
    """Does this policy's own definition keep medicines out of 'associated medical expenses'? The usual definition does."""
    d = re.search(r"associated? medical expenses\s+(?:shall |will )?(?:means?|includes?)([^.]*)", re.sub(r"\s+", " ", text), re.I)
    return not (d and any(not re.search(r"exclud|except|other than|\bnot\b", d[1][max(0, m.start() - 60):m.start()], re.I) for m in re.finditer(r"pharmac|medicines|drugs|implant", d[1], re.I)))


MEDS = r"(?:pharmac\w*|medicines?|drugs?|implants?|diagnos\w*|consumables?|investigations?|tests?)"
SHARE = r"(?:at the rate|limited to the charges) applicable to the entitled|as per the entitled (?:room )?(?:categor|rent|limit)|proportion|pro-?rat|\bratio\b|rat(?:e)?abl|scaled? down|same (?:percentage|extent|share)|per ?cent(?:age)? of (?:the )?(?:other|remaining)"
DEARER = r"higher|dearer|costl|expensive|exceed|more than|above|beyond|over (?:the|this|your)|greater than|upgrade|superior|as per the entitled|eligible (?:room|rent|categor|limit|tariff)|(?:room|rent) limit"


ADVICE = re.compile(r"most (?:of the )?(?:health )?(?:insurance )?policies|check your policy|choose your room carefully", re.I)      # a page of tips is not a rule
PLAN_ONLY = re.compile(r"\b(?:[Ii]n case of|[Uu]nder|[Ff]or) (?:the )?(?!(?:Both|All|Any|Either)\b)[A-Z]\w+(?:(?:,| and| or)? [A-Z]\w+)* [Pp]lans?\b")
OF_ONE_COVER = re.compile(r"\bAYUSH\b|domiciliary|maternity (?:benefit|expenses)|donor|day care treatment", re.I)


def room_scope(passage_list, text):
    """How far a costly room cuts the rest of the bill, from any wording: {value, quote} or None.
    Each passage about a costlier room is read as a whole, because the answer is often split over two sentences."""
    best = None
    for p in passage_list:
        p = re.sub(r"\b(rs|no)\.", r"\1", re.sub(r"\s*[\uf000-\uf0ff•●▪]\s*", " ", p), flags=re.I)
        p = re.sub(r"\b(Associated?)(?: \(?[a-z]\) [^.]{0,30}?(?=Medical Expenses)|\W*$)", r"\1 Medical Expenses", p).replace("Medical Expenses" * 2, "Medical Expenses")      # cut in two by the next column
        parts = [x.strip() for x in re.split(r"(?<=[a-z)\d])[.;]\s+(?=[A-Z(])", p) if x.strip()]
        parts[:1] = [re.sub(r"^(?:[\d.]+ )?(?:[A-Z]{3,}[ :-]+){1,6}(?=[A-Z][a-z])", "", x) for x in parts[:1]]      # a printed heading is not the rule
        for i, x in enumerate(parts):
            if re.search(r"(?:apart from|other than|except(?: for)?)[^.]{0,20}associated? medical[^.]{0,40}no other|\bnot?\b[^.]{0,80}proportionate deductions? other than[^.]{0,30}associated? medical", x, re.I):
                return {"value": "associated", "quote": x}
            about = " ".join(parts[max(i - 1, 0):i + 2])
            if re.search(r"following co-?\s?pay|co-?\s?pay(?:ment)?s?(?: percentage)?[^.]{0,60}(?:shall|will) (?:be )?appl", x, re.I) and not re.search(r"proportion|pro-?rat|rat(?:e)?abl", x, re.I):
                continue                                             # a co-payment for a dearer room is a co-payment, for some rooms only
            if re.search(r"options? available|default option|on availing this|modification option", about, re.I) or OF_ONE_COVER.search(x):
                continue
            if ADVICE.search(about):
                continue
            if PLAN_ONLY.search(x):
                continue                                             # for the buyers of some plans
            if re.match(r"[^.]{0,80}associated? medical expenses[^.]{0,12}\bmeans? proportion", x, re.I):
                continue                                             # a muddled definition, not the rule
            if clauses.NOT_ROOM.search(x) or not re.search(r"room|accommodat|\brent|tariff|\b\d\.\d", about, re.I) or not re.search(DEARER + "|differen|extra|excess|associated? medical", about, re.I):
                continue
            rest = ". ".join(parts[i:i + 2])                          # this sentence and the one that qualifies it
            none = re.search(r"\b(?:no|not|without|never|nor)\b[^.]{0,50}(?:proportion|pro-?rat|reduc|deduct)[^.]{0,60}|(?:nothing else|other charges)[^.]{0,40}(?:reduced|affected|cut|chang)|(?:other|remaining|rest)[^.]{0,60}(?:unaffected|in full|at actuals|without)", rest, re.I)
            only = re.search(r"(?:only|just|merely)[^.]{0,30}(?:differen|excess|extra|additional)[^.]{0,30}(?:rent|room|tariff)|(?:differen|excess|extra)[^.]{0,40}(?:rent|tariff)[^.]{0,40}\bonly\b|(?:bear|pay|borne|paid)[^.]{0,30}(?:differen|excess|extra)[^.]{0,30}(?:rent|room|tariff)", rest, re.I)
            if m := re.search(r"differen\w*[^.]{0,20}(?:rent|tariff)[^.]{0,30}(?:deducted|borne|not payable)", x, re.I):
                only = none = m if not re.search(SHARE, rest, re.I) else none
            if re.search(r"differential billing", x, re.I) and not re.search(SHARE + "[^.]*paid|payable", x, re.I):
                none = None                                          # "not applied in hospitals without differential billing" is an exception, not the rule
            spared = re.search(rf"\b(?:not|exclud\w*|except|other than|without|excluding)\b(?:(?!includ)[^.])*\b{MEDS}|\b{MEDS}[^.]*(?:\b(?:is|are|will|shall|be)\b[^.]{{0,20}}\b(?:not|excluded|unaffected)\b|in full|at actuals|as billed|actual amounts?)", rest, re.I)
            whole = re.search(rf"\b(?:all|every|entire|whole|each|total|any)\b(?: \w+){{0,3}} (?:expenses?|charges?|items?|heads?|bill|claim|costs?|amount)|including (?:\w+[, ]+)*{MEDS}|whatever the head|across the bill", rest, re.I)
            if re.search(r"\bvariable medical expenses", x, re.I):
                spared = True                                        # Religare's name for what changes with the room
            heads = re.search(r"associated? medical|nursing|doctor|surgeon|theatre|practitioner|professional fee", rest, re.I)
            if m := re.search(rf"exception of[^.]*?\b{MEDS}[^.]*", rest, re.I):      # "with the exception of medicines and implants" still cuts tests and disposables
                spared = m if len({h.lower()[:5] for h in re.findall(MEDS, m[0].split("payable")[0].split("effected")[0], re.I)}) > 2 else None
            if whole and spared and spared is not True and len({h.lower()[:5] for h in re.findall(MEDS, spared[0], re.I)}) == 1 and re.search("medic|drug|pharm", spared[0], re.I):
                spared = None                                        # "all other expenses except medicines" still cuts tests, implants and disposables
            if re.search(r"(?:expenses|charges)[^.]{0,20}which vary (?:based|depending) on the room", x, re.I):
                spared = spared or True                              # only what changes with the room is cut
            named = re.search(rf"(?:proportion|rat(?:e)?abl[ey]|pro-?rat\w*)(?: \w+){{0,2}} of (?:the )?(?:total )?associated? medical", x, re.I)
            none = None if named and not re.search(r"\bneed not bear\b[^.]{0,20}(?:proportion|rat(?:e)?abl|pro-?rat)", x, re.I) else none      # two printed columns read as one line can put a stray "not" nearby
            value = None
            if re.search(SHARE, x, re.I) and not (none and re.search(r"\b(?:no|not|without|never)\b[^.]{0,30}(?:proportion|pro-?rat)", x, re.I)):
                if re.search(r"associated? medical", rest, re.I):
                    value = "associated" if spared or _associated(text) else "all"
                else:
                    value = "associated" if spared else "all" if whole else "associated" if heads else "all"
            elif only and (none or re.search(r"\bonly\b", x, re.I)) or none and re.search(r"\b(?:no|not|without|never)\b[^.]{0,30}(?:proportion|pro-?rat)", x, re.I) and not re.search(r"differential billing|hospitals? (?:which|that|where)", x, re.I):
                value = "room_only"
            if value and (best is None or value == "associated" and best[0] == "all" and (re.search(r"associated? medical", rest, re.I) or _overlap(x, best[1]))):
                best = (value, x)
    return best and {"value": best[0], "quote": best[1]}


def treatment_limits(text):
    """Limits that hold for one treatment: [{name, value, quote}]. The document cannot say which one this stay was for, so the person picks."""
    out = {}
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        for m in re.finditer(rf"([A-Za-z][A-Za-z ,/()\-']{{3,80}}?)\s*(?::|-|–|is|are|(?:is |are )?(?:limited to|up ?to|capped at|maximum(?: of)?|not more than|restricted to))?\s*{RUPEES}\s*(\d[\d,]*)(?!\s*%)", line, re.I):
            v = float(m[2].replace(",", "").strip() or 0)
            name = re.sub(r"^(?:and|or|the|for|of|expenses? (?:for|on)|treatment (?:of|for))\s+", "", m[1].strip(" ,-:"), flags=re.I)
            if 1000 <= v <= 5_000_000 and TREATMENT.search(name) and not re.search(r"room|rent|per day|deductible|ambulance|sum insured|vaccin|check-?up|premium|bonus", name, re.I):
                out.setdefault(name.lower(), {"name": name, "value": v, "quote": line[:300]})
    return list(out.values())[:12]


def second_reading(terms, sometimes, limits, seen, text, certain, plans=False):
    """Check and complete what the patterns found with the trained clause reader. It works on wording the patterns have never met.

    A number the reader is sure means something else, or holds only for some people, is not filled in. A rule the
    patterns missed is added when the reader is sure and the document gives one answer."""
    by_field: dict = {}
    short = len(text) < clausemodel.SHORT
    for n in seen["numbers"]:
        if n["field"] and clausemodel.plausible(n["field"], n["value"]):
            by_field.setdefault(n["field"], []).append(n)
    for base in ("room_cap", "icu_cap"):                             # "1% or at most Rs. 7,500" is one rule, so what limits one half limits the other
        pair = by_field.get(base, []) + by_field.get(base + "_pct", [])
        for n in pair:
            if only_sometimes(base, n["quote"], n["text"], len(text) > 6000, plans) or any(m["some"] > (.8 if short else .5) and abs(m["at"] - n["at"]) < 120 for m in pair):
                n["some"] = max(n["some"], .9)
            before, after = n["text"].split("[ ", 1)[0], n["text"].split(" ]", 1)[-1]
            if not n["pct"] and re.search(r"\d\s*$", before) and n["text"].split("[ ", 1)[1][:1].isdigit() or re.match(r"\s*\d[\d,]{2,}(?!\s*%)", after):
                n["some"] = .9                                       # a column for each sum insured
    rents = [n for f in ("room_cap", "room_cap_pct", "icu_cap", "icu_cap_pct") for n in by_field.get(f, [])]
    for n in [n for n in rents if n["some"] <= .5]:                  # a room limit for one plan is followed by the ICU limit of the same plan
        if any(m["some"] > (.8 if short else .5) and m["field"][:4] != n["field"][:4] and 0 < n["at"] - m["at"] < 320 for m in rents):
            n["some"] = .95
    for n in by_field.get("copay_pct", []):
        if re.match(r"[^.%]{0,40}\b(?:nil|not applicable)\b", n["text"].split(" ]", 1)[-1], re.I):      # a table with a column for each plan
            n["some"] = .95
        if re.search(r"\bvolunt\w+ (?:co-?\s?pay|deduct)|\] ?/ ?\d|\d ?% ?/ ?\[", n["quote"] + n["text"][max(0, n["text"].index("[ ") - 12):n["text"].index(" ]") + 8], re.I):      # a share the buyer chooses
            n["some"] = .95
        if re.search(r"(?:not exceed|up ?to|maximum(?: of)?)\s*$", n["text"].split("[ ", 1)[0], re.I):                      # the most it could be, not what it is
            n["some"] = .95
        if re.search(r"^[^.]{0,60}\bsuch claims?\b|^[^.]{0,60}\bunder th(?:is|e) (?:benefit|cover|section|extension)", n["text"].split(" ]", 1)[-1], re.I):
            n["some"] = .95
        if re.search(r"\b(?:under|for) (?:this |the )?[^.]{0,45}\b(?:benefit|cover|section|extension)\b[^.]{0,40}$", n["text"].split("[ ", 1)[0], re.I):
            n["some"] = .95
        if short and n["some"] > .05 and not re.search(r"(?:whatever|regardless|irrespective|any|all)[^.]{0,20}\bages?\b", n["quote"], re.I) and re.search(r"\bage[ds]?\b|\d years|\bzone\b|\btier\b|outside|\bcit(?:y|ies)\b|network|\bsenior", n["quote"], re.I):
            n["some"] = .95                                          # in a short document the reader is less sure about this than it should be
    for n in by_field.get("deductible", []):
        if re.search(r"illustrat|example|scenario|\bcase \d|perils?\b|\bproperty\b", n["text"], re.I):
            n["some"] = .95
    for f in clausemodel.FIELD.values():
        t = terms.get(f)
        if not t or f in certain or not t.get("value"):
            continue
        about = [n for n in seen["numbers"] if n["value"] == t["value"] and n["pct"] == f.endswith("_pct") and _overlap(n["quote"], t["quote"])]
        same = [n for n in about if n["field"] == f]
        if t["value"] and not clausemodel.plausible(f, t["value"]) or about and not same and sum(n["sure"] for n in about) > .9 * len(about):
            sometimes.append({"field": f, "value": t["value"], "quote": t["quote"][:400]})
            del terms[f]
        elif same and all(n["some"] > .5 for n in same) and max(n["some"] for n in same) > DOUBT:
            sometimes.append({"field": f, "value": t["value"], "quote": same[0]["quote"][:400]})
            del terms[f]
    for f, found in by_field.items():
        sure = [n for n in found if n["sure"] > SURE and n["some"] < 1 - SURE]
        if short and not sure and f not in terms:
            sure = [n for n in found if n["sure"] > LIKELY and n["some"] < LIKELY]
        if f in terms or f in certain or any(n["some"] > .5 for n in found) and f == "copay_pct" and not sure:
            continue
        values = {n["value"] for n in sure}
        other = by_field.get(f.removesuffix("_pct") if f.endswith("_pct") else f + "_pct", [])
        if len(values) == 1 and len({n["value"] for n in other if n["sure"] > SURE}) < 2:
            best = max(sure, key=lambda n: n["sure"])
            terms[f] = {"value": best["value"], "quote": best["quote"][:400], **({} if best["sure"] > SURE else {"check": True})}
            sometimes[:] = [x for x in sometimes if not (x["field"] == f and x["value"] == best["value"])]
    known = {x["value"] for x in limits} | {x["value"] for x in sometimes}
    for f, found in by_field.items():
        for n in found:
            if n["sure"] > SURE and n["some"] > .5 and n["value"] not in known and f not in certain:
                sometimes.append({"field": f, "value": n["value"], "quote": n["quote"][:400]})
                known.add(n["value"])
    for n in seen["numbers"]:
        if n["kind"] == "treatment" and not n["pct"] and n["sure"] > SURE and 1000 <= n["value"] <= 5_000_000:
            before = n["text"][:n["text"].index("[ ")]
            name = _treatment_name(before[-120:])
            if name and not any(x["value"] == n["value"] and name.split()[0].lower() in x["quote"].lower() or x["name"].lower() == name.lower() for x in limits):
                limits.append({"name": name, "value": n["value"], "quote": n["quote"][:300]})
    return max(seen["room"], key=lambda x: x["sure"], default=None)


SURE, DOUBT, LIKELY = .85, .93, .6      # a likely rule from a short policy is filled in too, and the page asks for a closer look
KINDS_OF_CARE = r"surgery|replacement|repair|delivery|removal|treatment|therapy|disorders?|illness"


def _treatment_name(before):
    """The treatment named last before an amount, in two or three words: 'Knee replacement', 'Normal delivery'."""
    m = next((m for m in reversed(list(re.finditer(rf"(?:\b(?:normal|caesarean|total|open|laser|robotic|mental|bypass|heart|kidney|gall bladder|hip|spinal) )?[a-z-]*(?:{TREATMENT.pattern})[a-z]*(?: (?:{KINDS_OF_CARE}))?", before, re.I)))
              if not re.fullmatch(r"\W*(?:eyes?|ear|joints?|heart|disc)\W*", m[0], re.I)), None)
    return m and re.sub(r"\b(\w+) \1\b", r"\1", m[0].strip(" -"), flags=re.I).capitalize()


def _overlap(a, b):
    """Two quotes of the same clause share most of their words."""
    a, b = (set(re.findall(r"\w+", x.lower())) for x in (a, b))
    return len(a & b) >= .5 * min(len(a), len(b))


def _money(v):
    """A number as it can be printed: 100000 is also 1,00,000 and 100,000."""
    n = f"{v:g}" if v < 1e5 else str(int(v))
    if len(n) <= 3 or "." in n:
        return rf"(?<![\d.,]){re.escape(n)}(?:\.0+)?(?![\d,.]*\d)"
    return r"(?<![\d.,])" + r",?".join(n) + r"(?:\.00)?(?!,?\d)"


OTHER_SUM = re.compile(r"benefit shall be paid|check-?ups?|shared (?:room|accommodation)|\bcash\b|allowance|attendant|ambulance|sum insured(?: of| is|:)?$|insured$|per policy period|bonus[^.)]{0,25}$|slabs? of$|vaccin", re.I)
PER_BUYER = re.compile(r"^(?:[^.]|\.\d){0,60}?\b(?:for|under|in case of)\b(?:[^.]|\.\d){0,30}?(?:lakhs?\b|lacs?\b|threshold|\bsi\b|sum insured (?:of|up ?to|above|below)|\bplans?\b|class|cities)|^[^.]{0,60}\brespectively|^[^.]{0,85}\bin (?:class|tier|zone|metro|[a-c] class|other (?:cities|locations|places))", re.I)
TABLE = re.compile(r"sum insured (?:\([^)]*\) ?)?(?:room rent )?limits?\b|limits? given below|as per the table|(?:rs|inr|₹)\s*[\d,]+(?:/-)? to (?:rs|inr|₹)\s*[\d,]+(?:/-)?|lakhs? sum insured|lacs? sum insured", re.I)
EXTRA = re.compile(r"schedule states|on availing this|on opting|additional premium|waived with|optional cover|\bif opted|add[- ]?on\b", re.I)
AGE_OR_CHOICE = re.compile(r"\b(?:second|third|fourth) claim|\bage[ds]?\b|\bentry\b|\byears\b|as the case may be|\boption(?:al|s)?\b|volunt|\badd-?on\b|major illness|\bzone\b|non-?network|\bsuch claims?\b", re.I)
OF_A_PLAN = re.compile(r"\b(?:[Uu]nder|[Ff]or) (?:the )?(?!(?:Both|All|Any|Either)\b)(?:[A-Z][\w-]+(?:, | and | & | ))+[Pp]lans?\b.{0,200}?(?:following|below|\b(?:reimburse|pay)ment of)")      # what follows is for the buyers of that plan
NEXT_COLUMN = re.compile(r"^[^.]{0,45}?(?:sum insured|\bs\.?i\b)(?: per day)?\s*(?:\(?limit included[^)]*\)?\s*)?(?:covered up ?to|single private|no (?:restriction|limit|sub-?limit)|at actuals?|any room|up ?to (?:the )?sum insured)", re.I)      # another plan's answer, printed beside it
AGE_AT_ENTRY = re.compile(r"whose age at the time of (?:first )?entry.{0,60}?\b[4-7]\d|fresh as well as (?:for )?(?:the )?(?:renewal policies|policies subsequently renewed) for (?:the )?insured persons?\b", re.I)
ONE_ILLNESS = re.compile(r"pre-?existing|relating to|in respect of|arising (?:out of|from)|diabetes|hypertension", re.I)
SUMS = re.compile(r"(?<![\d,])\d{1,2},\d\d,000\b")


def one_sum(flat):
    """The sum insured when the product is sold with one only: 'shall not exceed the Sum Insured of Rs. 30,000 per person or family'."""
    found = {}
    for m in re.finditer(rf"sum (?:insured|assured)\s*(?:of|:|is|shall be)?\s*(?:{RUPEES}|`)\s*(\d[\d,]*)\s*(lakhs?|lacs?)?(?:/ ?-?)?\s*(?:\([^)]*\) ?)?(?:per|for (?:each|the|a|one)) (?:insured |eligible )?(?:person|family|member|individual)", flat, re.I):
        if not re.search(r"illustration", flat[max(0, m.start() - 900):m.end() + 100], re.I):      # the printed example of three families is not the buyer's
            found.setdefault(float(m[1].replace(",", "")) * (1e5 if m[2] else 1), m[0])
    if len(found) == 1 and 1000 <= (v := next(iter(found))) <= 1e7:
        return {"value": v, "quote": found[v]}
    return None


def everybody_pays(flat):
    """The share every buyer pays on every claim: 'This policy is subject to co-payment of 20% of each and every claim'."""
    out = {}
    flat = re.sub(r"(\d ?%) ?\((?:[a-z]+[ -]){1,3}(?:per ?cent(?:age)?|%)\)", r"\1", flat, flags=re.I)      # "20% (twenty per cent)"
    for m in re.finditer(r"(\d{1,2}) ?%,? (?:(?:mandatory |compulsory )?co-?pay(?:ment)? )?(?:as mentioned in the policy schedule[^,.]{0,40}, )?(?:is |shall be |will be )?applicable on (?:each and every|every|all) (?:eligible |admissible )?claims?\b(?! under (?:this|the) (?:benefit|section|cover))|each and every (?:admissible |eligible )?claim (?:is|will be|shall be) subject to (?:an? )?co-?pay(?:ment)? of (\d{1,2}) ?%|co-?pay(?:ment)?:? ?(?:of |(?:the )?insured (?:has to|shall|will) bear )?(\d{1,2}) ?% (?:will be |shall be |is )?(?:applicable )?(?:for|on|of (?:the )?admissible claim(?: amount)? in) each and every claim\b(?= (?:under|in) (?:the|this) policy|[.;])", flat, re.I):
        around = re.split(r"(?=\b(?:mandatory|compulsory) co-?pay)", flat[max(0, m.start() - 90):m.start()], flags=re.I)[-1] + " | " + re.split(r"\.\s|\bi{1,3}[.)]|\band \d|\s[b-h]\) ", flat[m.end():m.end() + 130])[0]
        around += " as an option" if re.match(r"\W{0,3}(?:in case|if|where|when|arising|incurred (?:in|at|outside))\b", flat[m.end():m.end() + 30], re.I) else ""
        around = re.sub(r"(?:irrespective|regardless) of (?:the )?age(?: (?:of|at) entry)?|(?:shall |will )?ha(?:ve|s) (?:an|the) option\b", "", around, flags=re.I)      # a share the buyer may change later still holds until then
        if re.search(r"co-?pay", around + m[0], re.I):
            out.setdefault(float(m[1] or m[2] or m[3]), []).append((m[0][:200], bool(AGE_OR_CHOICE.search(around) or ONE_ILLNESS.search(around) or PLAN_ONLY.search(around))))
    for m in re.finditer(r"policy (?:is|will be|shall be) subject to (?:an? )?(?:(?:compulsory |mandatory )?co-?pay(?:ment)? of (\d{1,2}) ?%|(\d{1,2}) ?% (?:base |compulsory |mandatory )?co-?pay(?:ment)?)([^.]{0,320})", flat, re.I):
        v = float(m[1] or m[2])
        out.setdefault(v, []).append((m[0][:200], bool(AGE_OR_CHOICE.search(re.split(r"\b(?:means|company|condition)\b", m[3], flags=re.I)[0]) or ONE_ILLNESS.search(flat[max(0, m.start() - 70):m.start()]))))
    for m in re.finditer(r"(?:you|the insured(?: person)?) (?:shall|will|must|has to|have to) bear (?:an? )?(?:compulsory |mandatory )?co-?\s?pay(?:ment)? of (\d{1,2}) ?% (?:of|on) (?:the |all |each )?(?:final |total )?(?:claims? admissible|admissible claims?|claims?)( amount)?([^.]{0,60})", flat, re.I):
        if not AGE_OR_CHOICE.search(flat[max(0, m.start() - 25):m.start()] + m[3]) and not re.search(r"\bif\b|\bfor\b|\bin case\b", m[3], re.I):
            out.setdefault(float(m[1]), []).append((m[0][:200], bool(ONE_ILLNESS.search(flat[max(0, m.start() - 70):m.end()]))))
    for m in re.finditer(r"co-?\s?pay(?:ment)?\b[^.]{0,60}(?:company|insurer|we|our)\W{0,3}s?\b[^.]{0,30}(?:liability|pay)[^.]{0,120}?(\d\d) ?% of (?:the )?(?:total )?admissible (?:claim|amount)", flat, re.I):
        if 50 <= int(m[1]) < 100:                                    # "the company will pay 90% of the admissible claim"
            around = flat[max(0, m.start() - 70):m.start()] + m[0]
            out.setdefault(100. - int(m[1]), []).append((m[0][:200], bool(AGE_OR_CHOICE.search(around) or ONE_ILLNESS.search(around))))
    fixed = [(v, hits[0][0]) for v, hits in out.items() if not any(x for _, x in hits)]
    return {"value": fixed[0][0], "quote": fixed[0][1]} if len(fixed) == 1 else None


def same_for_every_sum(flat):
    """{field: {value, quote}} for a share that a table repeats unchanged for each sum insured: 'up to 5 lakhs: 2%, 6 to 10 lakhs: 2%'."""
    out = {}
    for f, begin, end in (("room_cap_pct", r"\br ?oom(?: rent)?,? ?(?:boarding|&|and|charges|\()", r"intensive|\bicu\b|surgeon"), ("icu_cap_pct", r"intensive care|\bicu\b", r"surgeon|an(?:a)?esth|\broom rent")):
        for m in re.finditer(begin, flat, re.I):
            part = re.split(end, flat[m.end():m.end() + 900], maxsplit=1, flags=re.I)[0]
            steps = re.findall(r"(?:sum insured|\bs\.?i\.?)(?: of| up ?to)?:? (?:inr|rs|₹)?\.? ?[\d, &/and]*\d ?(?:lakh|lac)", part, re.I)
            shares = re.findall(r"(\d{1,2}(?:\.\d+)?) ?% [^%]{0,90}?sum insured", part, re.I)
            if len(steps) > 1 and len(shares) == len(steps) and len(set(shares)) == 1:
                out[f] = {"value": float(shares[0]), "quote": flat[m.start():m.end() + len(part)][:400]}
            shares = re.findall(r"(?<![\d.])(\d{1,2}(?:\.\d+)?) ?% of the\b", part[:500], re.I)      # four plans in four columns, all "1% of the sum insured"
            if len(shares) > 2 and len(set(shares)) == 1 and len(re.findall(r"insured", part[:500], re.I)) >= len(shares) - 1 and not steps and not re.search(rf"actual|no (?:limit|restriction)|{RUPEES} ?\d|private|any room|\d ?% of (?!the)", part[:500], re.I):
                out[f] = {"value": float(shares[0]), "quote": flat[m.start():m.end() + len(part)][:400]}
    return out


def other_plan_differs(flat):
    """True when the document gives the room limit twice, once as one figure for everybody and once as a table for a dearer
    plan: '2% of the sum insured' and, under Gold Plan, 'as per the limits given below ... Private Single A/c Room'."""
    rows = [flat[m.end():m.end() + 330] for m in re.finditer(r"\broom,? (?:rent, )?boarding,?(?: and| &)? nursing (?:charges|expenses)", flat, re.I)]
    table = [bool(re.search(r"limits? given below", r[:130], re.I) and re.search(r"single[^.]{0,25}room", r, re.I)) for r in rows]
    return any(table) and not all(table) and bool(re.search(r"\bgold plan is opted\b|\b\w+ plan is opted\b", flat, re.I))


def second_look(field, value, quote, flat):
    """Read the wording around a rule once more. 'other' when the number belongs to something else, 'some' when it holds only
    for some buyers, None when nothing speaks against it."""
    number = _money(value) + (r"\s*(?:%|per ?cent)" if field.endswith("_pct") else "")
    if field == "copay_pct":
        if AGE_AT_ENTRY.search(flat) and not re.search(r"\ball claims\b", quote, re.I):
            return "some"                                            # the age may be printed in the next column
        for m in re.finditer(number, flat, re.I):
            if re.search(r"for claims? (?:of|relating to|arising)[^.]{0,120}$|any of the following (?:illness|surger|disease)[^.]{0,80}$|add[- ]?on:[^:]{0,120}$", flat[max(0, m.start() - 170):m.start()], re.I):
                return "some"
            if re.search(r"co-?pay", flat[max(0, m.start() - 60):m.end() + 60], re.I) and re.search(r"\b(?:this|the) benefit (?:is|shall|will|can|may)\b|under this (?:benefit|cover)\b", flat[max(0, m.start() - 200):m.end() + 160], re.I):
                return "some"                                        # the terms of one benefit, such as treatment abroad
            if re.search(r"illness(?:es)?\s+co-?pay\w*[^.]{0,8}$|(?:second|third|fourth) claims?\W{0,3}$", flat[max(0, m.start() - 60):m.start()], re.I):
                return "some"
            if re.search(r"co-?pay", flat[max(0, m.start() - 60):m.end() + 60], re.I) and AGE_OR_CHOICE.search(re.split(r"\.\s", flat[m.end():m.end() + 300])[0]):
                return "some"
        return None
    if field == "deductible":
        if re.search(r"\boptions?\b|\bopted\b|\blakhs?\b[^.]{0,60}\blakhs?\b", " ".join(flat[max(0, m.start() - 150):m.end() + 60] for m in re.finditer(r"deductible[^.]{0,30}?" + number, flat, re.I)), re.I):
            return "some"
        near = {re.sub(r"\D", "", m[1]) for m in re.finditer(rf"deductible[^.]{{0,80}}?{RUPEES}\s*(\d[\d,]+)", flat, re.I)}
        return "some" if len(near) > 1 or re.search(r"\bopt(?:s|ed|ion)?\b", quote, re.I) else None
    if not field.endswith("_pct") and value > (50_000 if field.startswith("icu") else 25_000):
        return "other"                                               # no policy allows a room at this price: it is a sum insured or a treatment limit
    at = flat.lower().find(re.sub(r"\s+", " ", quote).lower()[:70])
    m = re.compile(number, re.I).search(flat, at, at + len(quote) + 40) if at >= 0 else None
    if not m:
        return None
    before, after = flat[max(0, m.start() - 170):m.start()], flat[m.end():m.end() + 130]
    lead = re.sub(rf"(?:\s|{RUPEES}|[(:-])+$", "", before, flags=re.I)
    if OTHER_SUM.search(lead[-75:]) or re.search(r"block of|check-?up|fourth year|claim-?free|^[\s/-]*of (?:the )?deductible", after, re.I):
        return "other"
    long_before = flat[max(0, m.start() - 420):m.start()]
    if OF_A_PLAN.search(long_before) or NEXT_COLUMN.search(after) or re.search(r"\bactuals?\s+actuals?\b", after, re.I) or re.search(r"sum insured (?:less than|below|above|up ?to) [^.:]{0,25}$", lead, re.I) or re.search(r"(?:sum insured|\bs\.?i\.?) (?:of |up ?to )?(?:rs |inr |₹ ?)?[\d, &/and]*\d ?(?:lakhs?|lacs?)(?: and above)? ?:?(?: up ?to)?$", lead, re.I) or re.search(r"^\s*(?:,|or|/) ?\d{1,2}(?:\.\d+)? ?%", after) or re.search(r"\d ?% ?(?:,|or|/)$", before.rstrip()) or re.search(r"\bfor (?:a )?sum insured (?:of |up ?to )?(?:rs ?|inr ?|₹ ?)?\d[^.]{0,90}$", before, re.I) or re.search(r"\bexample\b|\be\.g\b|illustrat", before[-110:], re.I) or re.search(r"applicable (?:only )?(?:for|to) sum insured[^.]{0,20}(?:lakh|lac|\d,\d\d,)", long_before, re.I):
        return "some"
    if len(SUMS.findall(before + after)) > 1 or PER_BUYER.search(after) or TABLE.search(before) or EXTRA.search(flat[max(0, m.start() - 330):m.start()]) or EXTRA.search(after[:60]):
        return "some"
    return None


TRACE = None


def read(text: str, model=None, reader="installed", plain: str | None = None) -> dict:
    """`text` has two printed columns read one after the other. `plain` is the same document line by line, which keeps the
    label and the value of a certificate together."""
    cert = certificate(plain or text)
    todo, left_out = passages(text, cert["options"])
    whole = len(text) > 6000
    found, sometimes, used = {}, [], None
    plans = bool(re.search(r"\bsilver\b.*\bgold\b.*\b(?:diamond|platinum)\b", text, re.I))      # a table with a column for each plan
    for i, p in enumerate(todo or ([text[:900]] if not whole else [])):
        got = {}
        if model and i < 12:                                         # strongest first; a local model needs many seconds for each
            try:
                got, used = clauses.extract(p, model), model.name
            except llms.LLMError:
                got = {}
        for k, v in clauses.fill_gaps(got, p).items():
            v = {**v, "quote": v["quote"] or p}
            if k == "room_scope" and ADVICE.search(v["quote"]):
                continue
            if k in ("icu_cap", "room_cap") and re.search(r"ambulance", v["quote"], re.I):
                continue                                             # the next row of the table
            if k in cert["terms"] or k in found or k.startswith("room_cap") and re.search(r"intensive|\bicu\b", v["quote"], re.I) and not re.search(r"room rent", v["quote"], re.I):
                continue
            if only_sometimes(k, v["quote"], p, whole, plans):
                sometimes.append({"field": k, "value": v["value"], "quote": _sentence(v["quote"], p)[:400]})
            else:
                found[k] = v
    terms = {**cert["terms"], **found}
    unlimited = NO_ROOM_LIMIT.search(text)
    if unlimited and not {"room_cap", "room_cap_pct"} & set(terms):
        terms["room_cap"] = {"value": None, "quote": re.sub(r"\s+", " ", unlimited[0])}
    for o in cert["options"].values():                               # an add-on that pays for the usual non-payable items
        if o["taken"] and re.search(r"safeguard|claims? (?:protect|shield)|care shield|non-?(?:medical|payable)", o["name"], re.I):
            terms["excludes_non_medical"] = {"value": False, "quote": o["quote"]}
    if terms.get("room_scope", {}).get("value") == "all" and re.search(r"associated? medical", terms["room_scope"]["quote"], re.I) and _associated(text):
        terms["room_scope"]["value"] = "associated"
    if scope := room_scope(todo or [text[:900]], text):               # reads more wordings than the clause patterns
        terms["room_scope"] = scope
    by_treatment = treatment_limits(text)
    by_pattern, by_pattern_doubt, seen = dict(terms), list(sometimes), None
    reader = clausemodel.load() if reader == "installed" else reader
    if reader:
        seen = clausemodel.read("\n".join(_items(text, cert["options"])[0]), reader)
        rule = second_reading(terms, sometimes, by_treatment, seen, text, cert["terms"], plans)
        if len(text) < clausemodel.SHORT and not any(terms.get(k, {}).get("value") for k in ("room_cap", "room_cap_pct")):
            rule = None                                              # no room limit to exceed
        if rule and PLAN_ONLY.search(rule["quote"]):
            rule = None
        if rule and rule["sure"] > SURE and ("room_scope" not in terms or rule["sure"] > .95 and rule["value"] == "associated" and re.search(r"associated? medical", rule["quote"], re.I)
                                             and terms["room_scope"]["value"] == "all"):
            terms["room_scope"] = {"value": rule["value"], "quote": rule["quote"][:400]}
        elif rule and rule["sure"] > LIKELY and "room_scope" not in terms and len(text) < clausemodel.SHORT:
            terms["room_scope"] = {"value": rule["value"], "quote": rule["quote"][:400], "check": True}
    flat = re.sub(r"\b(rs|no)\.", r"\1", re.sub(r"\s+", " ", text), flags=re.I)
    if whole:
        if terms.get("room_scope", {}).get("value") and (at := flat.lower().find(re.sub(r"\s+", " ", terms["room_scope"]["quote"]).lower()[:60])) >= 0 and (re.search(r"availing this option|stands? modified|if this optional (?:benefit|cover) is opted|by (?:choosing|opting(?: for)?) this (?:optional )?(?:cover|benefit)", flat[max(0, at - 450):at], re.I) or re.search(r"\bif this (?:optional )?cover is not opted|in case this (?:optional )?(?:cover|benefit) is not opted", flat[at:at + 1300], re.I)):
            del terms["room_scope"]                                  # part of an option
        if PLAN_ONLY.search(terms.get("room_scope", {}).get("quote", "")):
            del terms["room_scope"]
        if "sum_insured" not in terms and (one := one_sum(flat)):
            terms["sum_insured"] = one
        share = everybody_pays(flat) if "copay_pct" not in cert["terms"] else None
        if share and AGE_AT_ENTRY.search(flat) and not re.search(r"\b(?:all|any) claims\b", flat[max(0, (at := flat.find(share["quote"][:60])) - 20):at + 160], re.I):
            sometimes.insert(0, {"field": "copay_pct", **share})
            share = None
        if share:
            terms["copay_pct"] = share
        for k in ("room_cap", "room_cap_pct", "icu_cap", "icu_cap_pct", "copay_pct", "deductible"):
            t = terms.get(k)
            # a line of a published table can look like a certificate; a real one has a start date
            if t and t["value"] and t is not share and (k not in cert["terms"] or "starts" not in cert) and (why := second_look(k, t["value"], t["quote"], flat)):
                del terms[k]
                if why == "some":
                    sometimes.insert(0, {"field": k, "value": t["value"], "quote": t["quote"][:400]})
        steady = {k: v for k, v in same_for_every_sum(flat).items() if k not in cert["terms"]}
        two_plans = "starts" not in cert and other_plan_differs(flat)
        terms.update(steady)
    if whole and seen:                                               # weigh everything said so far, one value per rule or none
        proposed = verdict.candidates(seen, by_pattern, by_pattern_doubt, terms, sometimes, second_look, clausemodel.plausible, flat, plans)
        if TRACE is not None:
            TRACE.append(proposed)
        fixed = {k for k in cert["terms"] if "starts" in cert} | ({"copay_pct"} if share else set()) | set(steady)
        for f, best in verdict.decide(proposed).items():
            if f in fixed or f in terms and terms[f].get("value") is None:
                continue
            old = terms.get(f)
            if best is None and old and old["value"]:
                del terms[f]
                sometimes.insert(0, {"field": f, "value": old["value"], "quote": old["quote"][:400]})
            elif best and not (old and old["value"] == best["value"]):
                terms[f] = {"value": best["value"], "quote": best["quote"][:400], **({} if best["sure"] > .7 else {"check": True})}
    if whole and "icu_cap_pct" in terms and "room_cap_pct" not in terms and "icu_cap_pct" not in cert["terms"] and terms["icu_cap_pct"]["value"]:
        for x in sometimes:                                          # "room rent 2%, ICU 4%" stand together, so what limits one limits the other
            if x["field"] == "room_cap_pct" and re.search(rf"(?<![\d.]){x['value']:g} ?%[^.%]{{0,25}}\bicu\b[^.%]{{0,12}}{terms['icu_cap_pct']['value']:g} ?%", flat, re.I):
                sometimes.insert(0, {"field": "icu_cap_pct", "value": terms["icu_cap_pct"]["value"], "quote": terms.pop("icu_cap_pct")["quote"][:400]})
                break
    if whole and two_plans:
        for k in ("room_cap", "room_cap_pct"):
            if k in terms and k not in cert["terms"] and terms[k]["value"]:
                sometimes.insert(0, {"field": k, "value": terms[k]["value"], "quote": terms.pop(k)["quote"][:400]})
    limits = [terms[k] for k in ("room_cap", "room_cap_pct") if terms.get(k, {}).get("value")]
    if limits and re.search(r"nursing (?:expense|charge|care)|\b(?:bed|board\w*|food|room)\b[^.]{0,30}(?:,|\band|\bincluding|\binclusive of) nursing\b(?! home)", limits[0]["quote"], re.I):
        terms["cap_includes_nursing"] = {"value": True, "quote": limits[0]["quote"]}
    same = {t["value"] for k, t in terms.items() if k in ("room_cap", "icu_cap")}
    sometimes = [x for x in sometimes if x["value"] not in same and x["value"] != terms.get(x["field"], {}).get("value")]     # the word "sub-limit" beside a room limit
    capped = any(terms.get(k, {}).get("value") for k in ("room_cap", "room_cap_pct"))
    return {"terms": terms, "sometimes": sometimes[:6], "left_out": left_out, "room_by_category": "room_scope" in terms and not capped,
            "starts": cert.get("starts"), "ends": cert.get("ends"), "insurer": cert.get("insurer"), "passages": len(todo), "limits": by_treatment[:12], "model": used or ("patterns and clause reader" if reader else "patterns")}
