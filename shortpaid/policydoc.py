"""Read a whole policy document.

The certificate is read first, because it says what the person bought: the sum insured, the dates and which optional
covers were taken. The wording that follows describes every option, chosen or not, so clauses of options that were not
taken are removed before any rule is read. A rule that holds only in some cases is reported, never filled in.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import date, datetime

from . import clauses, llm as llms

INSURERS = {
    "Niva Bupa": r"niva bupa|max bupa", "Star Health": r"star health", "Care Health": r"care health|religare health", "HDFC ERGO": r"hdfc ergo", "ICICI Lombard": r"icici lombard",
    "Aditya Birla": r"aditya birla health", "ManipalCigna": r"manipal ?cigna", "Tata AIG": r"tata aig", "Bajaj Allianz": r"bajaj (?:allianz )?general|bajaj allianz", "SBI General": r"sbi general",
    "Reliance General": r"reliance general", "Go Digit": r"go digit", "Acko": r"\backo\b", "Galaxy Health": r"galaxy health", "Narayana Health": r"narayana health insurance",
    "Cholamandalam MS": r"chola(?:mandalam)? ms", "Royal Sundaram": r"royal sundaram", "Future Generali": r"future generali", "IFFCO Tokio": r"iffco[- ]tokio", "Universal Sompo": r"universal sompo",
    "Bharti AXA": r"bharti axa", "Navi": r"navi general", "Magma": r"magma (?:hdi|general)", "Liberty General": r"liberty general", "Zurich Kotak": r"kotak (?:mahindra )?general", "New India": r"new india assurance", "National": r"national insurance co",
    "Oriental": r"oriental insurance co", "United India": r"united india insurance"}
DAY = r"(\d{1,2}[/.-](?:\d{1,2}|[A-Za-z]{3,9})[/.-]\d{4}|\d{1,2} [A-Za-z]{3,9},? \d{4})"
RUPEES = r"(?:inr|rs\.?|₹)"
OPTION = re.compile(r"^(?:\d{1,2}\.\s*)?([A-Za-z][^:\n]{2,70}?)\$?\s*[-:]?\s*\b(not opted|not applicable|not selected|not chosen|not covered|opted|yes|no)$", re.I)
HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)\.?\s+([A-Z].{2,80})$")
ITEM = re.compile(r"^(?:\(?[a-z]{1,4}\)|[a-z]\.|[ivx]{1,4}\.|\d{1,2}(?:\.\d{1,2})*[.)]|\d{1,2}(?:\.\d{1,2})+|[•♦●▪*]|note:|section )\s*", re.I)
STRONG = r"pro-?rat|associated? medical|room rent[^.]*\d|co-?pay[^.]*\d|deductible[^.]*\d|sub-?limit|expenses not covered|non-?medical|non-?payable"
CUE = re.compile(STRONG + r"|room rent|\broom\b[^.]{0,40}\d+(?:\.\d+)?\s*%|room,? boarding|room type|single (?:private )?room|proportion|co-?pay|deductible|intensive care|\bicu\b|consumables|annexure i\b|sum insured per day", re.I)
SPECIAL = re.compile(r"higher room|room category|\bages?\b|aged|years|senior|non-?network|outside|zone|\bcit(?:y|ies)\b|\btier|re-?im|cataract|opted|choose|\boption|range of|depending|network|volunt|opting|treatment (?:for|of)|\b(?:silver|gold|platinum|diamond)\b|\d\s*%?\s*(?:/|or)\s*\d+(?:\.\d+)?\s*%", re.I)
NO_ROOM_LIMIT = re.compile(r"room (?:rent|type|category)(?: capping| limit)?\s*[-:]?\s*(?:is )?(?:covered )?(?:up to\s+(?:the )?(?:base )?sum\b(?: insured)?|at actuals?|no (?:limit|cap(?:ping)?|sub-?limit|restriction)|any room)"
                           r"|no (?:limit|cap(?:ping)?|sub-?limit|restriction) (?:on|for) room(?: rent)?", re.I)


def _key(name):
    """'Co-payment (Add-on)' and 'Co-Payment:' are the same option. 'Safeguard' and 'Safeguard+' are not."""
    return re.sub(r"[^a-z+]", "", re.sub(r"\([^)]*\)", "", name.lower()))


def _day(s) -> date | None:
    s = re.sub(r"[/. ,]+", "-", s)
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
    for m in re.finditer(rf"(\w+\s+)?sum insured\s*(?:\(?{RUPEES}\)?|[:\-]|is\b|\s)*\s*(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|lacs?|crores?)?", text, re.I):
        v = float(m[2].replace(",", "")) * {"l": 1e5, "c": 1e7}.get((m[3] or " ")[0].lower(), 1)
        kind = (m[1] or "").strip().lower()
        if 50_000 <= v <= 1e8 and kind not in ("accident", "accidental", "death", "bonus", "previous", "booster"):
            sums.append((kind == "base", v, re.sub(r"\s+", " ", m[0][len(m[1] or ""):] if kind != "base" else m[0]).strip()))
    for name, rx in (("starts", rf"(?:policy commencement|commencement date|policy start|start date|period of insurance|policy period|insurance period)[^\n\d]{{0,40}}{DAY}"),
                     ("ends", rf"(?:policy expiry|expiry date|end date|(?:period of insurance|policy period|insurance period)[^\n]{{0,60}}?\bto\b)[^\n\d]{{0,30}}{DAY}")):
        m = re.search(rx, text, re.I)
        if m and _day(m[1]):
            out[name] = _day(m[1])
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
        if m := OPTION.match(line):
            out["options"].setdefault(_key(m[1]), {"name": m[1].strip(" -:"), "taken": m[2].lower() in ("opted", "yes"), "quote": line})
        elif m := re.match(r"^(?:\d{1,2}\.\s*)?(co-?payment|co-?pay)\s*[-:]?\s*(?:opted)?\s*[-:]?\s*(\d{1,2})\s*%(?: on (?:all|each|every) claims?)?$", line, re.I):
            out["terms"].setdefault("copay_pct", {"value": float(m[2]), "quote": line})
        elif m := re.match(rf"^(?:\d{{1,2}}\.\s*)?((?:annual |aggregate |voluntary )*deductible)\s*[-:]?\s*(?:opted)?\s*[-:]?\s*{RUPEES}\s*([\d,]+)$", line, re.I):
            out["terms"].setdefault("deductible", {"value": float(m[2].replace(",", "")), "quote": line})
    for k, o in out["options"].items():
        f = "copay_pct" if re.fullmatch(r"copay(ment)?", k) else "deductible" if re.fullmatch(r"(annual|aggregate|voluntary)*deductible", k) else None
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


def passages(text: str, options: dict, size=900, most=80):
    """The clauses worth reading, strongest first, and the options whose clauses were left out."""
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
    keep = []
    for p in items:
        if len(p) < 20 or not CUE.search(p) or re.match(r"^[\d.\s]*[\w\-/() ]{3,60}\bmeans\b", p) and not re.search(r"associated? medical", p, re.I):
            continue
        while p:                                                     # long passages are cut at the end of a sentence
            cut = len(p) if len(p) <= size else (p.rfind(". ", 0, size) + 1 or size)
            keep.append(p[:cut].strip())
            p = p[cut:].strip()
    keep = [p for p in dict.fromkeys(keep) if CUE.search(p)]
    return sorted(keep, key=lambda p: not re.search(STRONG, p, re.I))[:most], list(left.values())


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
    return bool(SPECIAL.search(s) or re.search(r"\bif\b|in case|\bwhere\b|\bwhen\b", s, re.I) and not re.search(r"(each|every|all|any)\b[^.]{0,30}\bclaims?", s, re.I))


def _associated(text):
    """Does this policy's own definition keep medicines out of 'associated medical expenses'? The usual definition does."""
    d = re.search(r"associated? medical expenses\s+(?:shall |will )?(?:means?|includes?)([^.]*)", re.sub(r"\s+", " ", text), re.I)
    return not (d and re.search(r"pharmac|medicines|drugs|implant|diagnos", d[1], re.I))


def read(text: str, model=None) -> dict:
    cert = certificate(text)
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
    limits = [terms[k] for k in ("room_cap", "room_cap_pct") if terms.get(k, {}).get("value")]
    if limits and re.search(r"nursing (?:expense|charge|care)", limits[0]["quote"], re.I):
        terms["cap_includes_nursing"] = {"value": True, "quote": limits[0]["quote"]}
    same = {t["value"] for k, t in terms.items() if k in ("room_cap", "icu_cap")}
    sometimes = [x for x in sometimes if x["value"] not in same]     # the word "sub-limit" beside a room limit
    capped = any(terms.get(k, {}).get("value") for k in ("room_cap", "room_cap_pct"))
    return {"terms": terms, "sometimes": sometimes[:6], "left_out": left_out, "room_by_category": "room_scope" in terms and not capped,
            "starts": cert.get("starts"), "ends": cert.get("ends"), "insurer": cert.get("insurer"), "passages": len(todo), "model": used or "patterns"}
