"""Invented policy wording for training the clause reader, with the meaning of every number known.

Templates use {a|b|c} for a random choice, nested freely. <r%> is a percentage that means `r`, <r#> an amount of rupees.
Letters: r room limit, i ICU limit, c co-payment, d deductible, t limit for one treatment, s sum insured, o anything else.
A capital letter means the rule holds only for some people, choices or places, so it must not be filled in for everybody.
"""
from __future__ import annotations

import random
import re

MARK = {c: chr(0xE000 + i) for i, c in enumerate("oricdtsRICDTS")}
NAME = {v: k for k, v in MARK.items()}
KIND = {"o": "other", "r": "room", "i": "icu", "c": "copay", "d": "deductible", "t": "treatment", "s": "sum_insured"}
WORDS = {1: "one", 2: "two", 3: "three", 5: "five", 10: "ten", 15: "fifteen", 20: "twenty", 25: "twenty five", 30: "thirty"}
PCTS = {"r": [.5, .75, 1, 1, 1, 1, 1.25, 1.5, 2, 2, 2.5], "i": [1, 1.5, 2, 2, 2, 2.5, 3, 4, 4, 5], "c": [5, 10, 10, 10, 15, 20, 20, 20, 25, 30, 12.5, 35, 50], "d": [5, 10, 15, 20], "t": [5, 10, 10, 15, 20, 25, 25, 30, 50], "s": [100, 50], "o": [1, 2, 5, 7, 10, 10, 15, 20, 25, 25, 30, 40, 50, 50, 70, 75, 80, 90, 100, 100]}
AMTS = {"r": [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 7000, 7500, 8000, 9000, 10000, 12000, 15000], "i": [3000, 4000, 5000, 6000, 7500, 8000, 9000, 10000, 12000, 14000, 15000, 18000, 20000, 25000], "c": [1000, 5000],
        "d": [3000, 5000, 7500, 8000, 10000, 12000, 15000, 20000, 25000, 30000, 40000, 50000, 100000, 200000, 300000, 500000], "t": [15000, 20000, 24000, 25000, 30000, 35000, 40000, 45000, 50000, 60000, 75000, 80000, 100000, 120000, 150000, 200000, 250000, 300000],
        "s": [100000, 200000, 300000, 400000, 500000, 600000, 700000, 750000, 800000, 1000000, 1500000, 2000000, 2500000, 5000000], "o": [100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 5000, 7500, 10000, 15000, 20000, 25000, 50000, 60000, 100000, 200000, 500000, 1000000]}


def indian(n):
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    return re.sub(r"(?<=\d)(?=(\d\d)+$)", ",", head) + "," + tail


def pct(r, k, style):
    v = r.choice(PCTS[k.lower()])
    if v in WORDS and r.random() < .1:
        return MARK[k] + WORDS[v] + " " + r.choice(["per cent", "percent"])
    return MARK[k] + f"{v:g}" + (".0" if v == int(v) and r.random() < .04 else "") + style["pct"]


def amount(r, k, style):
    v = r.choice(AMTS[k.lower()])
    if k.lower() in "or" and v < 60000 and r.random() < .2:
        v = v + r.choice([50, 100, 250])
    if v >= 100000 and r.random() < .4:
        return MARK[k] + style["rs"] + f"{v / 1e5:g}" + r.choice([" lakh", " lakhs", " Lakh", " lac", " lacs"])
    return MARK[k] + style["rs"] + (indian(v) if style["comma"] else str(int(v))) + style["end"]


def style(r):
    return {"pct": r.choice(["%", "%", "%", "%", " %", " per cent", " percent"]), "rs": r.choice(["Rs. ", "Rs.", "Rs ", "INR ", "₹", "₹ ", "Rupees "]), "comma": r.random() < .85, "end": r.choice(["", "", "", "/-"])}


def expand(r, t, st):
    while (m := re.search(r"\{([^{}]*)\}", t)):
        t = t[:m.start()] + r.choice(m[1].split("|")) + t[m.end():]
    t = re.sub(r"<n(?:(\d+)-(\d+))?>", lambda m: str(r.randint(int(m[1] or 2), int(m[2] or 90))), t)
    t = re.sub(r"<([a-zA-Z])([%#])>", lambda m: (pct if m[2] == "%" else amount)(r, m[1], st), t)
    return re.sub(r"\s+([,.;:])", r"\1", re.sub(r" {2,}", " ", t)).strip()


YOU = "{the insured|the Insured Person|You|the insured member|the policyholder|you|the patient|the beneficiary|the claimant|the member|the family}"
WE = "{the Company|We|the insurer|we|the Insurer|us|the company}"
SI = "{the sum insured|Sum Insured|the Sum Insured|SI|the base sum insured|Base Sum Insured|the basic sum insured|your cover amount|the sum assured|the cover}"
DAY = "{per day|a day|each day|for each day|per 24 hours|daily|for every day of stay|/day|for a day}"
ROOM = "{Room rent|Room Rent, boarding and nursing expenses|Room charges|Ward or room charges|Bed charges|Hospital accommodation|Room, Boarding and Nursing Expenses as provided by the Hospital|The room you stay in|Accommodation in a room or ward|Boarding and lodging in hospital|Rent of the hospital room|Normal room|General or private room|Room and board|Non-ICU accommodation|Stay in an ordinary room|Bed and nursing|Hospital bed}"
ICU = "{ICU|Intensive Care Unit|ICU/ICCU|Intensive Care Unit (ICU) / Intensive Cardiac Care Unit (ICCU) expenses|Intensive care|ICU charges|Critical care bed|High dependency or intensive care|Intensive Care Unit charges|Stay in intensive care|A bed in the ICU|I.C. Unit expenses|I.C.U.|If admitted in IC Unit|I.C.C.U. charges|Intensive Care/Therapeutic Unit expenses|Intensive Therapeutic Unit|If admitted into Intensive Care Unit}"
UPTO = "{up to|upto|limited to|subject to a maximum of|not exceeding|capped at|restricted to|at most|no more than|to the extent of|subject to a limit of|within|shall not exceed|is payable up to|is paid up to|covered up to|cannot go beyond|maximum|payable subject to a ceiling of|reimbursed to a maximum of}"
OF = "{of|of|of|out of}"
ALLCLAIMS = "{each and every claim|every claim|all claims|each claim|every admissible claim|all admissible claims|each and every admissible claim|any claim|whatever is admissible|the admissible amount of every claim|every bill we approve|the claim amount admissible and payable|each hospitalisation claim|the approved amount, whoever the patient is}"
COPAY = "{co-payment|copayment|co-pay|Co-payment|copay|Co-Pay|cost sharing|co pay}"
BEAR = "{shall bear|will bear|has to bear|must bear|pays|will pay|has to pay|contributes|is responsible for|shall contribute|bears|must meet|puts in|settles directly with the hospital|absorbs}"
SICK = "{Cataract|Cataract surgery (each eye)|Knee replacement|Hernia repair|Hysterectomy|Treatment of piles, fissure or fistula|Angioplasty|Kidney stone removal|Appendicectomy|Gall bladder surgery|Tonsillectomy|Sinus surgery|Dialysis|Joint replacement, per joint|Hydrocele|Benign prostate surgery|Robotic surgery|Stem cell therapy|Bypass surgery|Cancer treatment|Varicose veins|Maternity, normal delivery|Caesarean delivery|Dengue|Psychiatric illness|Spinal surgery|Chemotherapy|Hip replacement|Thyroid surgery|Ligament repair}"

ROOMS = [
    f"{ROOM} {UPTO} <r%> {OF} {SI} {DAY}.",
    f"{ROOM} {UPTO} <r%> {OF} {SI}{{, subject to a maximum of|, or|, but not over| or up to}} <r#> {DAY}{{, whichever is less|, whichever is lower||}}.",
    f"{ROOM} {UPTO} <r#> {DAY}.",
    f"{ROOM} {{:|-|–|\n|}} <r%> {OF} {SI} {DAY}",
    f"{ROOM} {{:|-|–|\n|}} {{Up to |Upto |Max. |}}<r#> {DAY}",
    f"{WE} {{will pay|shall pay|pays|shall reimburse|will meet|covers|agrees to pay}} {{for }}{ROOM} {UPTO} {{<r#>|<r%> {OF} {SI}}} {DAY}{{| and {YOU} meets anything over that| while the patient is admitted}}.",
    f"{{The most|The maximum|The highest amount|Up to how much}} {WE} {{pay|will pay|shall pay|reimburses}} {{for|towards}} {ROOM} {{is|shall be|stands at}} {{<r#>|<r%> {OF} {SI}}} {DAY}.",
    f"{{Daily|Per day}} {{limit|ceiling|cap|entitlement|allowance|eligibility}} {{for|on|towards}} {ROOM}{{:| is| -| shall be|}} {{<r#>|<r%> {OF} {SI}}}{{| and for {ICU} {{<i#>|<i%> {OF} {SI}}}}}.",
    f"{ROOM} {UPTO} {{<r%>|<r%> {OF} {SI}}} {{and|;|, and|whereas for|and in case of}} {ICU} {{||{UPTO}|the limit is}} <i%> {OF} {SI} {DAY}.",
    f"{ROOM} and {ICU} {UPTO} <r%> and <i%> {OF} {SI} {DAY}{{| respectively}}.",
    f"{ROOM} {{|{UPTO}}} <r#>, {ICU} {{|{UPTO}}} <i#> {DAY}.",
    f"{{Wherever you are admitted|During an admission|For every day spent in hospital}}, {{rent up to|room rent of up to|a tariff of|room charges of}} {{<r#>|<r%> {OF} {SI}}} {{is|are|will be}} {{payable|admissible|met|reimbursed|allowed}}{{, or <i#> if in {ICU}|, and <i%> {OF} {SI} in {ICU}|}}.",
    f"{{Room rent|Room charges}} {{eligibility|entitlement}} {{: |- |of }}<r%> {OF} {SI}",
    f"Sum insured per person <s#> <s#> <s#> {{||\n}}{ROOM} {DAY} <R#> <R#> <R#> {{\n|}}{ICU} {DAY} <I#> <I#> <I#>",
    f"{{Limits of covered expense|Expenses covered and limits|What we pay}} {{\n|:|}} {{a)|i.|(1)|A.|}} {ROOM} <r%> {OF} {SI} {DAY} {{\n|}} {{b)|ii.|(2)|B.|}} {ICU} <i%> {OF} {SI} {DAY}",
    f"{ROOM} are payable at actuals or <r%> {OF} {SI} {DAY}, whichever is less.",
    f"{{A|Any}} {{room|ward}} {{costing|with a tariff of|priced}} {{up to|under|not more than}} <r#> {DAY} {{is within your entitlement|may be chosen|is allowed|will be paid in full}}.",
    f"{{In respect of|As regards|Towards}} {ROOM}, {{the liability of {WE}|{WE}'s liability|the payable amount}} {{shall be|is|will be}} {{limited|restricted|confined}} to {{<r#>|<r%> {OF} {SI}}} {DAY}.",
]
ICUS = [
    f"{ICU} {UPTO} <i%> {OF} {SI} {DAY}.",
    f"{ICU} {UPTO} <i%> {OF} {SI}{{, subject to a maximum of|, or}} <i#> {DAY}{{, whichever is less|}}.",
    f"{ICU} {{:|-|–|\n|}} {{<i#>|<i%> {OF} {SI}}} {DAY}",
    f"{{If admitted|In case of admission|Where the patient is moved|When shifted}} {{to|into|in}} {ICU}, {{the limit|the per day limit|this|the ceiling|the cap}} {{is|will be|shall be|rises to|becomes|goes up to}} {{<i#>|<i%> {OF} {SI}}}{{| {DAY}}}.",
    f"{WE} {{will pay|shall pay|allows|reimburses}} {{<i#>|<i%> {OF} {SI}}} {DAY} {{for|towards|in}} {ICU}.",
    f"{{For days spent in|While in}} {ICU}, {{the daily limit|the allowance|the admissible charge}} {{is|shall be}} {{<i#>|<i%> {OF} {SI}}}.",
]
COPAYS = [
    f"{{A |Compulsory |Mandatory |This policy has a |There is a |Every claim carries a |}}{COPAY} of <c%> {{applies|shall apply|is applicable|will be applied|will be deducted|is levied}} {{on|to|from}} {ALLCLAIMS}.",
    f"{{Each and every claim|All claims|Every claim|Any claim payable}} under {{the|this}} {{Policy|policy}} {{shall be|is|will be|are}} subject to {{a |}}{COPAY} of <c%>{{| applicable to claim amount admissible and payable as per the terms and conditions of the policy| of the admissible amount}}.",
    f"{YOU} {BEAR} <c%> of {ALLCLAIMS}{{ and {WE} pays the balance| and the rest is ours|, irrespective of age|, whatever the hospital| before we settle the balance|}}.",
    f"{WE} {{will pay|shall pay|pays|settles|shall be liable for}} {{only |}}<o%> of {{the admissible amount|the approved claim|every admissible claim}} {{and|, and|;}} {{the remaining|the balance|the other}} <c%> {{is|shall be|will be}} {{borne|paid|met}} by {YOU}.",
    f"<c%> {{of the approved amount|of every claim|of what is admissible|of each bill}} {{comes|is payable|is to be paid|is met}} {{out of {YOU}'s own pocket|by {YOU}|from your own funds}}{{| on every claim}}.",
    f"{{Co-payment|Co-pay|Copayment|Compulsory co-payment|Your share of each claim|Policyholder's share|Self share|Cost sharing}} {{:|-|–|\n|}} <c%>{{| on all claims| of each claim| of admissible claim amount}}",
    f"{COPAY}: <c%> {{co-payment |}}on {ALLCLAIMS}.",
    f"{{After all other deductions|From the amount found payable|Once the bill has been assessed|Out of the final amount}}, <c%> {{is|will be|shall be}} {{deducted|held back|subtracted|charged to {YOU}|left for {YOU} to pay}}{{| as {COPAY}}}{{| in every claim}}.",
    f"{YOU} and {WE} share {{every claim|all admissible expenses}} in the ratio of <c%> and <o%>{{| respectively}}.",
    f"{{Sharing of claims|Loss sharing|Participation in claims|Claim contribution}}: {YOU} {BEAR} <c%>, {WE} {{pays|bears}} <o%>.",
]
NOBODY = "{persons aged 61 years and above|insured persons whose age at entry is above 60 years|senior citizens|members older than 65|persons who joined after the age of 60|anyone above 70 years}"
PLACE = "{a non-network hospital|a hospital outside the network|Zone I|Zone A cities|Delhi NCR or Mumbai|a hospital in a higher zone|a metro city|a hospital not on the preferred list|a tier 1 city}"
COPAY_SOME = [
    f"{{A |}}{COPAY} of <C%> {{applies|shall apply|is applicable|will be applied}} {{for|to claims of|in respect of|to}} {NOBODY}.",
    f"{{In respect of|For}} {NOBODY}, {{a |}}<C%> {{co-payment|deductible|copay}} {{will be applied|applies|shall apply}} on {ALLCLAIMS}.",
    f"{{If|Where|In case|Whenever}} {{treatment is taken|{YOU} is treated|you are admitted}} in {PLACE}, {{{YOU} {BEAR} <C%> of the admissible claim|a {COPAY} of <C%> {{applies|shall be applicable}}|<C%> of the claim is not paid}}.",
    f"{COPAY} of <C%> {{for|if treated in|for treatment in}} {PLACE}{{ and nil elsewhere| only|}}.",
    f"{{If {YOU} opts for|Where the proposer has chosen|On selecting}} {{the voluntary co-payment|this option|voluntary cost sharing}}, <C%> {{or <C%> |}}of {ALLCLAIMS} {{shall be borne by {YOU}|will be deducted}} {{and a discount of <o%> on premium is allowed|}}.",
    f"{{The following Co-pay options are available|Voluntary co-payment options|Choose your {COPAY}}}: <C%>, <C%>{{| or <C%>}}.",
    f"{YOU} {{paying|who pays}} Zone {{II|III|B|C}} premium {{but |and }}{{availing|taking}} treatment in Zone {{I|A}} {{will have to bear|shall pay|has to pay}} <C%> {{as Co-Pay|co-payment}} {{for each admissible claim|on admissible claim amount|of each and every claim}}.",
    f"Age at entry {{|and}} co-payment: 61 to 65 years <C%>, 66 to 70 years <C%>, above 70 years <C%>.",
    f"{{Under the|For the|In the}} {{Silver|Gold|Classic|Basic|Economy}} plan {YOU} {BEAR} <C%> of admissible claim amount in each and every claim.",
    f"{{Each claim|Every claim}} {{for|arising from|relating to}} {{a pre-existing disease|diabetes or hypertension|cataract|maternity|modern treatments|out-patient care|dental work}} {{is subject to|carries|attracts}} {{a |}}{COPAY} of <C%>.",
    f"{{An additional|A further|An extra}} {COPAY} of <C%> {{applies|will be charged|shall be applied}} {{if|when}} {{{YOU} occupies a room above the entitled category|the claim is intimated late|bills are submitted after 30 days|{YOU} moves to a costlier room|pre-authorisation was not taken}}.",
    f"This policy is subject to {COPAY} of <C%> of each and every claim amount for fresh as well as renewal policies for {NOBODY}.",
    f"{{Waiver of|Removal of|You may buy out the}} {{the |}}<C%> {COPAY} {{is available |}}{{on payment of extra premium|as an optional cover}}.",
    f"{{Health check-up|Out-patient consultation|Pharmacy}} {{up to|worth}} <o#> {{a year|per year}} after applying <C%> {COPAY}{{| in non-network centres}}.",
]
ONCE = "{per claim|on each claim|each claim|for every claim|per policy year|a year|in a policy year|per hospitalisation|on every claim|for each admission|in aggregate during the policy year}"
DEDS = [
    f"{{A |An aggregate |A compulsory |}}{{deductible|Deductible|excess}} of <d#> {{applies|shall apply|is applicable|will be deducted|is taken off}} {ONCE}.",
    f"{{Deductible|Annual deductible|Aggregate deductible|Excess|Franchise|Threshold|Amount borne by you first}} {{:|-|–|\n|of|}} <d#>{{| {ONCE}}}",
    f"{WE} {{is|are|shall be|will be}} {{not liable for|not responsible for|not going to pay}} the first <d#> {{of any claim|of every claim|of admissible expenses|{ONCE}}}.",
    f"{{The first|The initial}} <d#> {{of each claim|of the admissible amount|of hospital expenses}} {{is|shall be|must be|will be}} {{borne|paid|met|settled}} by {YOU}{{| before {WE} pays anything|, and {WE} pays the rest}}.",
    f"{{Our liability begins|We start paying|Cover starts|Claims become payable|The policy responds}} {{only |}}{{once|after|when}} {{the admissible expenses|the bills|the approved amount|eligible costs}} {{exceed|exceeds|cross|go past|have crossed|are over}} <d#>{{| {ONCE}}}.",
    f"{WE} {{pays|will pay}} {{only |}}the {{part|portion|amount}} of {{every|each}} claim {{above|over|in excess of|beyond}} <d#>.",
    f"{YOU} {BEAR} <d#> {ONCE} as deductible.",
    f"<d#> {{is|will be}} {{subtracted|deducted|reduced|knocked off|taken}} from {{every claim|the approved amount of each claim|each settlement}}{{ before payment| as an excess|}}.",
    f"{{This is a top-up policy|This is a super top-up plan}}{{.| and}} {{The deductible chosen is|deductible opted:|it pays only over a threshold of}} <d#>.",
]
DED_SOME = [
    f"{{Deductible options|Optional deductible|Voluntary deductible available}}: <D#>, <D#>{{| or <D#>}}{{| with a premium discount of <o%>}}.",
    f"{{If|Where}} {YOU} {{opts for|has chosen}} the voluntary deductible, the first <D#> {ONCE} {{is|shall be}} borne by {YOU} {{in return for a lower premium|}}.",
    f"{{Each admissible claim will be|Claims under this benefit are}} subject to a deductible of {{USD |}}<D#>.",
    f"{{Claims made outside India|Treatment abroad|Claims under the worldwide cover|Out-patient claims|Dental claims}} {{carry|are subject to|have}} a deductible of <D#>.",
    f"{{Illustration|Example|Case 1}}: {{Sum Insured <o#>, |}}Deductible <o#>, {{Claim|Admissible expenses}} <o#>, {{Payable|amount payable}} <o#>.",
]
TREATS = [
    f"{SICK} {UPTO} <t#>{{| per policy year| per eye| for each illness| per claim}}.",
    f"{SICK} {{:|-|–|\n|}} <t#>",
    f"{SICK} {UPTO} <t%> {OF} {SI}{{|, subject to a maximum of <t#>| or <t#>, whichever is lower}}.",
    f"{WE} {{will pay|shall pay|limits its liability to|pays not more than}} <t#> {{for|towards|in respect of}} {SICK}.",
    f"{{Sub-limits|Disease wise limits|Limits on certain treatments|Package limits}}{{: |\n}}{SICK} <t#>{{, |\n|; }}{SICK} <t#>{{, |\n|; }}{SICK} <t#>",
    f"{{The liability for|Expenses on|The amount payable for}} {SICK} {{shall be|is|will be}} {{restricted|limited|capped}} to {{<t#>|<t%> {OF} {SI}}}.",
]
SUMS = [
    f"{{Sum Insured|Base Sum Insured|Sum insured (individual)|Cover amount|Sum Assured|Total cover|Amount of cover}} {{:|-|\n|}} <s#>",
    f"{{This policy covers|The family is covered for|Your cover is|The policy is issued for}} {{a sum insured of |}}<s#> {{for the year|in all|per policy year|on floater basis}}.",
    f"{{The sum insured|Your cover}} {{of|is}} <s#> {{is shared by the family|applies to each person|is restored once|is the most {WE} will pay in a year}}.",
]
OTHERS = [
    f"{{Road ambulance|Ambulance charges|Emergency ambulance}} {UPTO} <o#> {{per hospitalisation|per trip|per claim}}.",
    f"{{Ambulance charges}} {UPTO} <o%> {OF} {SI}, {{maximum|not exceeding}} <o#>.",
    f"{{Cumulative bonus|No claim bonus|Bonus}} of <o%> {OF} {SI} {{for every claim-free year|is added at renewal}}, {{maximum|up to}} <o%>.",
    f"{{A |}}{{discount|loading|rebate}} of <o%> {{on|in}} {{the |}}premium {{for long term policies|is allowed for two year policies|if bought online|for family cover|for insuring more than one person}}.",
    f"{{Hospital cash|Daily cash|Daily allowance}} of <o#> {DAY} {{for shared accommodation|if admitted for more than three days|for up to 10 days|in a government hospital|when you choose a shared room|for each day in hospital, <o#> in ICU}}.",
    f"{{Pre-hospitalisation|Post-hospitalisation|Pre and post hospitalisation}} expenses {UPTO} <o%> of {{hospitalisation expenses|the admissible claim}}.",
    f"{{Health check-up|Preventive check-up}} {UPTO} <o#> {{once in|after every block of}} <n2-4> claim-free years.",
    f"{{If you cancel within|On cancellation after}} <n1-9> months, <o%> of the premium {{is|will be}} refunded.",
    f"{{Organ donor expenses|Home nursing|Vaccination|Second opinion|Attendant allowance|Funeral expenses|Air ambulance}} {UPTO} <o#>.",
    f"{{Domiciliary treatment|AYUSH treatment|Treatment at home}} {UPTO} <o%> {OF} {SI}.",
    f"Premium {{:|\n|}} <o#> {{GST|Tax}} <o%> {{:|}} <o#> {{Total|Gross premium}} <o#>",
    f"{{Accidental death|Personal accident cover|Permanent total disability}} {{:|-|pays|benefit}} <o#>{{| or <o%> of the capital sum insured}}.",
    f"{{Loss of|Total loss of}} {{one eye|one limb|a thumb|hearing in one ear}} <o%>{{, |; }}{{a toe|index finger}} <o%>",
    f"{{The sum insured can be increased at renewal by|Enhancement of cover up to}} <o%> {{without a medical test|subject to underwriting}}.",
    f"{{{WE} shall reimburse|We bear}} <o%> of the cost of the pre-policy medical check-up.",
    f"{{Interest at|A penal rate of}} <o%> above the bank rate {{is payable|shall be paid}} if a claim is delayed{{ beyond 30 days|}}.",
    f"{{On payment of|By paying}} <o%> extra premium the {{room rent limit|co-payment|deductible|sub-limits}} {{is|are|stands}} {{removed|waived|deleted}}.",
    f"{{The deductible|Your deductible|The co-payment}} {{reduces by|falls by|comes down by}} <o%> {{for each claim-free year|at every renewal}}.",
    f"{{If the bill is|Suppose the bill is|Example: bill of}} <o#> and {{the eligible rent is|the room costs}} <o#> {{against|while the hospital charged}} <o#>, {{the amount paid is|we pay}} <o#>.",
    f"{{Total admissible expenses|Admissible expenses|Total incurred expenses|The aggregate of all claims}} {{is|=|are}} <o#>, which {{has|have}} exceeded the {{Deductible|threshold}} by <o#>{{, so the amount payable is <o#>|; hence nothing is payable|}}.",
    f"{{Inpatient hospitalisation|Pre and post expenses|Hospital bill}} = <o#> {{Deductible|Less deductible}} = <o#> {{Payable|Balance sum insured}} = <o#>",
    f"{{For|Under|In case of}} {{Sum Insured|sum insured options|policies with a sum insured}} {{of |up to |above |}}<o#>{{ and above| to <o#>|, <o#> and <o#>|}} {{the room rent limit may be enhanced|a single private room is allowed|there is no room limit|this cover is built in|the medical check-up is free}}.",
    f"{{Pre hospitalisation|Post hospitalisation}} <n15-90> days {{\n|:|}} <o%> of hospitalisation expenses",
    f"{{Tax benefit|Income tax deduction}} of up to <o#> under Section 80D.",
    f"{{A fee of|Duplicate policy charge}} <o#> {{is payable for a duplicate card|applies}}.",
    f"{{Claims above|For bills over}} <o#> {{need a cancelled cheque and PAN card|must have original bills}}.",
    f"{{Restoration|Recharge|Refill}} of <o%> {OF} {SI} once a year.",
    f"{{Room rent|Copay|Deductible|Accommodation}} {{waiver|upgrade|modification}} {{add-on|rider}} {{premium|charge}}: <o#>.",
    f"{{Dental|Spectacles|Hearing aids|OPD consultation|Physiotherapy}} {UPTO} <o#> {{per year|a year}}.",
    f"{{Daily cash|Hospital cash|Cash allowance}} for {{choosing |}}{{shared accommodation|a shared room|a general ward}} <o#> per day, {{maximum|up to a maximum of}} <o#>{{| <o#> per day, maximum <o#>}}",
    f"If {YOU} {{occupies|opts for|stays in}} a {{shared accommodation|shared room|twin sharing room}} {{during in-patient hospitalisation|in a network hospital|}}, {{an amount of|a sum of}} <o#> {DAY} {{will be payable|shall be paid|is given}}{{ for each completed day| subject to a maximum of <o#> per hospitalisation|}}.",
    f"{{Nursing at home|Home nursing|Private nurse|Attendant}}: {{expenses|charges}} {{for a qualified nurse |for a companion |}}up to <o#> {{for each day|per day|a day}} {{up to a maximum of|for at most}} <n5-30> days{{ after discharge|}}.",
    f"{{School|College|Hostel}} {{boarding and lodging|fees}} not exceeding <o%> of the Sum Insured{{ and <o%> for university education|}}.",
    f"{ICU} up to <i#> per day subject to a maximum of <o#> per hospitalisation.", f"{ROOM} at <r%> {OF} {SI} subject to a maximum of <r#> per day and <o#> per hospitalisation.",
    f"{{You must stay at least|Hospitalisation of at least}} <n12-24> hours; {{package charges are paid up to|unlisted hospitals are paid}} <o%> of {{the rate|such amount}}.",
]
SLABS = [
    f"{ROOM} as per the {{table|limits}} given below{{:|;|:-}} Sum Insured {{Rs. |(Rs.) |}}{{Limit|Limits|Room Rent Limit (per day)}} <s#> {{and|&|to|-}} <s#> {{Up to |Upto |}}{{<R#>|<R%> of the sum insured.}}{{ per day|}} <s#> {{and|&|to}} <s#> {{Up to |Upto |}}<R#>{{ per day|}} <s#> {{to|and}} <s#> {{Single Standard A/C Room|Private Single A/c Room|Up to <R#>|Actuals}}{{ {ICU} as per the table given below: Sum Insured Limit (per day) <s#> to <s#> Up to <I%> of the sum insured. <s#> and above Actuals|}}",
    f"{ROOM} SI {{- |– |}}<s#> {{Single Room|AC Single Room|Non AC Room}} upto <R#> per day SI {{- |– |}}<s#> and above {{- |– |}}Max <R%> of the Sum Insured",
    f"For a Sum Insured of <s#> the maximum room rent {{allowed |}}is <R#>, for <s#> it is <R#>{{ and {ICU} <I#>|}}.",
    f"{{Options for room rent|Room rent options|Room rent modification}}: Option 1. <R%> of SI max up to <R#> Option 2. <R%> of SI max up to <R#> Option 3. {{Twin sharing|Actual room rent up to single private room|No limit}}",
    f"Room, Boarding & Nursing: Normal Room covered up to <R%> of Sum Insured, Min {{- |– |}}<R%> of Principal SI, Max {{- |– |}}<R%> of Principal SI; ICU covered up to <I%> of Sum Insured",
    f"{ROOM}: in respect of class A cities a limit of <R%> of the sum insured {{per day|on per day basis}}, in {{other cities|respect of cities other than class A cities}} a limit of <R%>. For {ICU}: class A cities <I%>, other cities <I%>.",
    f"Plan A Plan B {{Coverage |}}Room - <R%> of SI per day subject to maximum of <R#> per day Room - <R%> of SI per day subject to maximum of <R#> per day ICU - <I%> of SI per day subject to maximum of <I#> ICU - <I%> of SI per day subject to maximum of <I#>",
    f"Sum insured per person <s#> <s#> <s#> a) Room rent per day [Rs.] <R#> <R#> <R#> b) ICU rent per day [Rs.] <I#> <I#> <I#>",
    f"Applicable room rent <o#> <o#> above <o#> to <o#> <C%> <C%> above <o#> <C%> <C%> {{co-payment for a room with higher rent|}}",
    f"On availing this option, {{limits|the limits}} {{will stand modified|change}} as below. i. {ROOM} – limit of <R%> of the Basic Sum Insured subject to maximum of <R#> per day ii. {ICU} – limit of <I%> of the Basic Sum Insured subject to maximum of <I#> per day",
]
ROOM_SOME = [
    f"{{If|Where}} {YOU} {{opts for|chooses|has opted for}} {{the room rent capping discount|a lower room limit|the economy option}}, {{room rent is limited to|the room limit falls to}} {{<R%> {OF} {SI}|<R#>}} {DAY} {{and the premium reduces by <o%>|}}.",
    f"{ROOM}: {{Silver|Basic}} plan <R#>, {{Gold|Standard}} plan <R#>, {{Platinum|Premier}} plan {{<R#>|no limit}} {DAY}.",
    f"If the Policy Schedule states 'up to <R%> of the Sum Insured per day' as eligible Room Rent, it means the maximum eligible Room Rent is limited to <R%> of the Sum Insured per day.",
    f"If the Policy Schedule states 'up to <I%> of the Sum Insured per day' as eligible ICU Charges, it means the maximum eligible ICU Charges {WE} will pay are limited to <I%> of the Sum Insured per day.",
    f"{{This optional cover|The upgrade add-on}} {{changes|raises|upgrades}} the {{room rent limit|room category}} from <R%> {OF} {SI} per day to {{a single private room|<R%> per day|no limit}}.",
    f"{{Option A|Option 1}}: <R%> {OF} {SI} per day; {{Option B|Option 2}}: {{a twin sharing room|a single private room}}.",
]
PLAIN = ["This policy is subject to the terms, conditions and exclusions printed overleaf.", "Intimate us within 24 hours of admission.", "Grievances may be sent to the nodal officer.", "Pre-existing diseases are covered after {24|36|48} months.", "{Any one illness|Hospital|Day care centre|Reasonable and customary charges} means {the meaning given in the regulations|as defined by the Authority}.",
         "Original bills and the discharge summary must be submitted within {15|30} days.", "The policy may be renewed for life.", "Cosmetic surgery and experimental treatment are excluded.", "{Items listed in Annexure I|Personal comfort items|Registration charges} are not payable.", "The proposer must disclose every known illness.", "Cashless treatment is available at network hospitals.",
         "The cover is available to persons between 18 and 65 years.", "Surgeon, anaesthetist, medical practitioner and consultant fees are payable at actuals.", "Medicines, oxygen, blood and operation theatre charges are covered.", "Room categories differ between hospitals; ask at the desk.", "{Schedule of benefits|Table of limits|Key features|What you share|Limits that apply|Important conditions}"]
GROUPS = [(ROOMS, 3), (ICUS, 1.6), (COPAYS, 2.4), (COPAY_SOME, 2.6), (DEDS, 2.2), (DED_SOME, .8), (TREATS, 1.6), (SUMS, .8), (OTHERS, 3.6), (ROOM_SOME, .9), (SLABS, 1.5), (PLAIN, 2.4)]


def numbered(r, i):
    return r.choice(["", "", "", f"{i}. ", f"{i}) ", f"({'abcdefghij'[i % 10]}) ", f"{r.randint(1, 9)}.{i} ", "• ", f"{['i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x'][i % 10]}. "])


def scramble(r, t):
    """Scanned and two-column pages: a stray heading or number lands inside the sentence."""
    w = t.split(" ")
    if len(w) > 8:
        i = r.randrange(3, len(w) - 1)
        w.insert(i, r.choice(["|", "| |", "4.2", "Policy Wordings", "Page 7 of 31", "subject to the terms of", "2.14", "the insured person", "| Note:", "whichever is lower"]))
    return " ".join(w)


def two_columns(r, a, b):
    """Text taken from a page with two columns: the lines of both run into one another."""
    w = [x.split(" ") for x in (a.replace("\n", " "), b.replace("\n", " "))]
    n, out = r.randint(6, 11), []
    for i in range(0, max(map(len, w)), n):
        out += [" ".join(x[i:i + n]) for x in w if x[i:i + n]]
    return " ".join(out)


def passage(r):
    return two_columns(r, _passage(r), _passage(r)) if r.random() < .14 else _passage(r)


def _passage(r):
    st, n = style(r), r.randint(2, 6)
    pick = r.choices(GROUPS, [w for _, w in GROUPS], k=n)
    num, parts, sep = r.random() < .5, [], r.choice([" ", "\n", "\n", "\n\n"])
    for i, (g, _) in enumerate(pick, 1):
        x = expand(r, r.choice(g), st)
        x = x[:1].upper() + x[1:] if r.random() < .9 else x
        parts.append((numbered(r, i) if num else "") + (scramble(r, x) if r.random() < .12 else x))
    return sep.join(parts)


# What a room above the limit cuts. The sentence in question goes in square brackets, with its neighbours outside.
OVER = f"{{If|Where|In case|When|Should}} {YOU} {{occupies|chooses|takes|is admitted to|moves to|picks|stays in}} a {{room|ward|room category}} {{above|dearer than|costlier than|higher than|beyond|that costs more than|priced over|exceeding}} {{the limit|the eligible limit|the entitlement|the daily cap|the category in the schedule|what this policy allows|the permitted rent}}"
OTHER_ALL = "{all other charges|the entire hospital bill|every other item on the bill|all other expenses incurred at the hospital|the whole claim|the total expenses|all heads of the bill, medicines included|the rest of the bill|the full bill including medicines and tests|every charge other than rent|the remaining items, whatever the head|the claim}"
OTHER_ASSOC = "{associated medical expenses|the Associate Medical Expenses|the total Associated Medical Expenses|doctor, nursing and theatre charges|professional fees, operation theatre and nursing charges|only those charges that vary with the room, such as surgeon and theatre fees|all other expenses except the cost of medicines, consumables, implants and diagnostics|the other charges, leaving out pharmacy, implants and tests|charges for doctors, nursing and procedures but not medicines or investigations|every other expense, with the exception of cost of pharmacy, consumables, implants, medical devices and diagnostics|surgeon and anaesthetist fees and theatre charges}"
SAME = "{in the same proportion|proportionately|on a pro-rata basis|in the ratio of the eligible rent to the actual rent|in the same proportion as the admissible rate per day bears to the actual rate per day of Room Rent|by the same percentage|rateably|at the rate the permitted rent bears to the rent charged|scaled down to match|in that ratio|to the same extent}"
CUT = "{shall be paid|will be reduced|are payable|will be settled|shall be effected|are scaled down|will be cut|is reduced|shall be reimbursed|get reduced|will be paid}"
SCOPES = {
    "all": [f"{OVER}, {OTHER_ALL} {CUT} {SAME}.", f"{{In case of admission to a room|In case of admission to a room/ICU/ICCU}} at rates exceeding the {{aforesaid limits|limits mentioned under 2.1}}, the {{reimbursement/payment|reimbursement}} of all other expenses incurred at the Hospital, with the exception of cost of medicines, shall be {{effected|payable}} in the same proportion as the admissible rate per day bears to the actual rate per day of {{Room Rent|room rent charges}}.", f"{OTHER_ALL} {CUT} {SAME} {{if|when|where}} the {{room|room rent|accommodation}} {{exceeds the limit|is above the entitlement|costs more than the cap}}.",
            f"{OVER}, {YOU} {BEAR} a rateable proportion of {OTHER_ALL}.", f"{{Expenses relating to the hospitalisation|All hospitalisation expenses|The hospital bill as a whole}} will be considered in proportion to the {{room rent stated in the policy|eligible room category}}{{| or actuals, whichever is less}}.",
            f"{OVER}, {WE} will pay only a pro-rated portion of {{the total expenses|the whole bill|everything billed}}.", f"{{Proportionate deduction|A proportionate cut}} {{shall apply|applies|will be made}} {{on|to}} {OTHER_ALL}{{, medicines and tests included|, without exception|}} {{if a higher room is taken|where the rent is over the limit}}.",
            f"{{A costlier room cuts more than the rent:|Please choose your room with care:}} {OTHER_ALL} {CUT} {SAME}."],
    "associated": [f"{OVER}, {OTHER_ASSOC} {CUT} {SAME}.", f"{OTHER_ASSOC} {CUT} {SAME} {{if|when|where}} the {{room|room rent|accommodation}} {{exceeds the limit|is above the entitlement|costs more than the cap}}.",
                   f"{OVER}, {YOU} {BEAR} a rateable proportion of {OTHER_ASSOC}{{| (including surcharge or taxes thereon)}}.", f"{{Proportionate deduction|A proportionate cut|Pro-rata deduction}} {{shall apply|applies|will be made|is applicable}} {{on|to}} {OTHER_ASSOC} {{if a higher room is taken|where the rent is over the limit|if {YOU} opts for a higher room than eligible}}.",
                   f"{OVER}, {WE} {{shall be liable to pay only|will pay only}} a pro-rated portion of {OTHER_ASSOC}{{| as per the following formula}}.",
                   f"{OTHER_ASSOC} {{incurred by the Insured Person pertaining to a Hospitalisation |}}shall be proportionately reduced in deriving at the payable amount.",
                   f"{OVER}, all other charges {CUT} {SAME}{{, but medicines, implants and tests are paid in full|. Pharmacy, consumables, implants and diagnostics are not reduced|, except medicines, disposables and investigations}}."],
    "room_only": [f"{OVER}, {YOU} {{pays|bears|has to pay|meets}} {{only |just |}}{{the difference in rent|the extra rent|the excess room rent|the balance of the rent}}{{ and nothing else| and other charges are not reduced|; all other charges are paid in full| and no other item is touched|, no proportionate deduction is made}}.",
                  f"{{No proportionate deduction|No pro-rata cut|No proportionate reduction}} {{shall be made|applies|is made|will be applied}} {{on any other charge|on the rest of the bill|under this policy}} {{if|when|even if}} {{a costlier room is taken|{YOU} chooses a higher room|the room rent exceeds the limit}}.",
                  f"{{Only|Just}} {{the excess rent|the rent above the limit|the difference between the actual rent and the limit}} {{is|shall be|will be}} {{deducted|disallowed|payable by {YOU}|recovered}}{{; doctor, theatre and medicine charges are paid in full| and nothing else is cut|}}.",
                  f"{OVER}, {{the rest of the bill is unaffected|other expenses are payable without any reduction|doctor fees, theatre charges and medicines are still paid as billed|this does not change what we pay for anything else}}.",
                  f"{{The effect of a costlier room is limited to the rent itself|A room above the limit affects room rent alone|The limit works on room rent alone}}{{; other heads are paid as billed|, and the remaining charges are not scaled down|}}."],
    "none": [f"{OVER}, the following co-payment will be applicable on the {{admissible claim|Associated Medical Expenses}}: <C%>.", "{Room Rent|Room rent} {means|shall mean} the amount charged by a {Hospital|hospital} {towards Room and Boarding expenses|for the occupancy of a bed on per day (24 hours) basis} and shall include {the |}associated medical expenses.",
             "AYUSH Hospital, standalone or co-located with an in-patient healthcare facility, registered with the local authorities, wherever applicable.", "The maximum amount under this Benefit shall be restricted to the difference between the Balance Sum Insured and the payable claims amount.", "Extra diet of patient other than that which forms part of bed charge is not payable.",
             f"{{Proportionate deductions|Such deductions|This clause}} {{shall not apply|are not applied|will not be applied}} in respect of hospitals which do not follow differential billing {{or for expenses where differential billing is not adopted based on the room category|}}.",
             f"Proportionate {{deductions|reduction}} {{shall|will}} not {{apply|be applicable}} {{for|to|on}} ICU charges{{| in all cases| if admitted to ICU}}.",
             "{Where only a part of the insurance coverage has commenced|On cancellation}, such proportionate premium {commensurate with the insurance coverage during such period|for the period on risk} {shall be retained|is refunded}.",
             "{If two or more policies cover the same loss|Where another policy covers the claim}, {each insurer shall pay its rateable proportion|we shall not pay more than our rateable proportion of the claim}.",
             "On payment of additional premium, it is agreed that the clause on proportionate {deduction|payment} stands deleted for the members named in the Schedule.",
             "Associated Medical Expenses {means|shall include} {Room Rent, |}nursing charges, fees of medical practitioners and operation theatre charges.", "Associated Medical Expenses {do not include|shall not include} cost of pharmacy and consumables, implants, medical devices and diagnostics.",
             "The bonus {is|shall be} reduced in the same proportion in which it was earned.", f"{{Room rent|ICU charges}} {UPTO} <r%> of the Sum Insured per day.", f"{{A higher room category means|Single private room means}} {{a room in which the rent is more than the eligible room|an air conditioned room for one patient with attached toilet}}.",
             f"{COPAY} of <C%> applies {{if a higher room category is chosen|for treatment in a higher zone}}.", "The Sum Insured will be reduced by the amount of any claim paid.", "We pay the difference between the rent of the alternative accommodation and the rent of Your Home.", "If the actual cost incurred is lower than the benefit amount, the policyholder is entitled to the difference as cash.",
             "Room rent does not include {nursing charges|doctor visits}.", "The company will pay for a higher room when the entitled room is not available{, for up to three days|}."],
}


def scope_example(r):
    st = style(r)
    k = r.choices(list(SCOPES), [3, 3, 3.4, 4])[0]
    x = expand(r, r.choice(SCOPES[k]), st)
    x = x[:1].upper() + x[1:]
    if r.random() < .15:
        x = scramble(r, x)

    def near():
        if r.random() < .25:
            return ""
        g = r.choice([PLAIN, ROOMS, ICUS, OTHERS, COPAYS, COPAY_SOME, SCOPES["none"], SCOPES["none"]])
        return expand(r, r.choice(g), st)
    text = " ".join(re.sub(r"\s+", " ", f"{near()[-160:]} [ {x[:420]} ] {near()[:220]}").split())
    return re.sub("[\ue000-\ue00f]", "", text), k


def mention_examples(r, mentions, flatten):
    """[(text, kind, conditional)] from one invented passage."""
    out = []
    flat = flatten(passage(r))
    for m in mentions(flat):
        k = NAME.get(flat[m["at"] - 1]) if m["at"] else None
        if k:
            out.append((re.sub("[\ue000-\ue00f]", "", m["text"]), KIND[k.lower()], k.isupper()))
    return out


LOOKALIKE = {"l": "1", "e": "c", "rn": "m", "o": "0", "i": "l", "a": "o", "h": "b", "t": "f", "s": "5", "u": "n"}


def scuff(r, text, strength=.03):
    """What a poor scan or a mixed-up column does to a sentence: joined words, stray spaces, look-alike letters, a line
    of the next column in the middle. The number in square brackets is left alone."""
    a, b = text.index("[ "), text.index(" ]") + 2
    def worn(t):
        out = ""
        for c in t:
            x = r.random()
            out += "" if c == " " and x < strength * 1.5 else LOOKALIKE.get(c, c) if x < strength else c + " " if c.isalpha() and x > 1 - strength / 3 else c
        return out
    return worn(text[:a]) + text[a:b] + worn(text[b:])
