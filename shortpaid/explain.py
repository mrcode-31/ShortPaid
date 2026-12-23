"""Plain-language results in English and Hindi. Every figure is passed in from the calculator."""
from __future__ import annotations

from .engine import Rule


def rs(v):
    v = round(v)
    s, sign = str(abs(v)), "-" if v < 0 else ""
    if len(s) > 3:
        head, tail, parts = s[:-3], s[-3:], []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        s = ",".join([x for x in [head, *parts] if x]) + "," + tail
    return f"{sign}₹{s}"


CAT_NAMES = {
    "room": ("Room", "कमरा"), "icu": ("ICU", "आईसीयू"), "nursing": ("Nursing", "नर्सिंग"), "professional": ("Doctors and surgeons", "डॉक्टर और सर्जन"),
    "ot": ("Theatre and procedures", "ऑपरेशन थिएटर और प्रक्रियाएँ"), "pharmacy": ("Medicines", "दवाइयाँ"), "consumable": ("Consumables", "उपभोग्य सामग्री"), "implant": ("Implants", "इम्प्लांट"),
    "diagnostic": ("Tests and scans", "जाँच और स्कैन"), "non_medical": ("Non-medical", "गैर-चिकित्सा")}


def _span(d, hi=False):
    if d["high"] - d["low"] < 1:
        return rs(d["likely"])
    return f"{rs(d['low'])} से {rs(d['high'])}" if hi else f"{rs(d['low'])} to {rs(d['high'])}"


def headline(r, lang="en"):
    d, hi, v = _span(r["disputable"]), _span(r["disputable"], True), r["verdict"]
    extra = rs(-r["gap_mean"])
    text = {
        "underpaid": (f"{d} looks wrongly deducted", f"{hi} की कटौती गलत लगती है"),
        "underpaid_unexplained": (f"{d} is missing, and no usual rule explains it", f"{hi} कम मिले हैं, और कोई सामान्य नियम इसका कारण नहीं बताता"),
        "insurer_correct": ("The insurer's payment looks right", "बीमा कंपनी का भुगतान सही लगता है"),
        "overpaid": (f"The insurer paid about {extra} more than the policy requires", f"बीमा कंपनी ने पॉलिसी से लगभग {extra} ज़्यादा दिए हैं"),
        "cannot_tell": ("We can't tell yet", "अभी पक्का नहीं कहा जा सकता")}[v]
    return text[lang == "hi"]


def advice(r, lang="en"):
    e, p = r["entitled"], rs(r["paid"])
    due = rs(e["likely"])
    text = {
        "underpaid": (f"By your policy the payment should be about {due}. You received {p}. The most likely reason is shown below.", f"आपकी पॉलिसी के अनुसार लगभग {due} मिलने चाहिए थे। आपको {p} मिले। सबसे संभावित कारण नीचे दिया गया है।"),
        "underpaid_unexplained": (f"By your policy the payment should be about {due}. You received {p}. Ask the insurer for an itemised breakup before you dispute it.", f"आपकी पॉलिसी के अनुसार लगभग {due} मिलने चाहिए थे। आपको {p} मिले। विवाद करने से पहले बीमा कंपनी से हर मद का हिसाब माँगें।"),
        "insurer_correct": (f"By your policy the payment should be about {due}, and you received {p}. We found nothing worth disputing.", f"आपकी पॉलिसी के अनुसार लगभग {due} मिलने चाहिए थे और आपको {p} मिले। विवाद करने लायक कुछ नहीं मिला।"),
        "overpaid": (f"By your policy the payment should be about {due}, and you received {p}. Check that the policy details are right. Disputing this could reduce your payment.", f"आपकी पॉलिसी के अनुसार लगभग {due} बनते हैं और आपको {p} मिले। पॉलिसी की जानकारी जाँच लें। विवाद करने से भुगतान घट सकता है।"),
        "cannot_tell": ("The answer depends on details we are not sure about. Answer the questions below to settle it.", "जवाब कुछ ऐसी बातों पर निर्भर है जो अभी साफ़ नहीं हैं। नीचे दिए सवालों के जवाब दें।")}[r["verdict"]]
    return text[lang == "hi"]


def reason_hi(rule: Rule, policy, dropped=None):
    where = {"room_only": "केवल कमरे के किराए पर", "associated": "कमरा, नर्सिंग, डॉक्टर और थिएटर पर", "all": "आईसीयू छोड़कर पूरे बिल पर, दवाइयों और जाँच सहित", "everything": "आईसीयू सहित पूरे बिल पर"}
    out = []
    if rule.room != "none":
        s = f"कमरे की {rs(rule.cap)} प्रतिदिन सीमा {where[rule.room]} लगाई गई"
        if policy.room_cap_rupees and abs(rule.cap - policy.room_cap_rupees) > 1:
            s += f" (आपकी पॉलिसी में {rs(policy.room_cap_rupees)} है)"
        elif not policy.room_cap_rupees:
            s += " (आपकी पॉलिसी में कोई सीमा नहीं है)"
        out.append(s + (", और नर्सिंग को किराए में जोड़ा गया" if rule.nursing_in_cap else ""))
    if rule.icu_cap:
        out.append(f"आईसीयू की {rs(rule.icu_cap)} प्रतिदिन सीमा")
    if rule.no_non_medical:
        out.append("गैर-चिकित्सा मदें हटाई गईं")
    if rule.no_consumables:
        out.append("उपभोग्य सामग्री हटाई गई")
    if rule.sublimit:
        out.append(f"इलाज की {rs(rule.sublimit)} सीमा")
    if rule.deductible:
        out.append(f"{rs(rule.deductible)} की कटौती योग्य राशि")
    if rule.copay:
        out.append(f"{rule.copay:g}% सह-भुगतान")
    text = "; ".join(out) or "कोई कटौती नहीं"
    return text + (f"; और “{dropped}” का भुगतान नहीं किया गया" if dropped else "")
