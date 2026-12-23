export type Lang = "en" | "hi";
export const CATS = ["room", "icu", "nursing", "professional", "ot", "pharmacy", "consumable", "implant", "diagnostic", "non_medical"] as const;
export type Cat = (typeof CATS)[number];
export type Line = { description: string; amount: number; qty: number; probs: Partial<Record<Cat, number>> | null; confirmed: boolean; section?: Cat[] | null };
export type Scope = "room_only" | "associated" | "all" | "unspecified";
export type Policy = {
  name: string; sum_insured: number; room_cap: number | null; room_cap_pct: number | null; cap_includes_nursing: boolean; icu_cap: number | null; icu_cap_pct: number | null;
  copay_pct: number; deductible: number; sublimit: number | null; excludes_non_medical: boolean; excludes_consumables: boolean; room_scope: Scope; filed_on: string | null;
};
export type Claim = { policy: Policy; lines: Line[]; paid: number; policy_start: string | null; admitted_on: string | null; differential_billing: boolean | null };
export type Case = { claim: Claim; insurer: string | null; clauses: string[] };
export type Sample = Case & { id: string; title: string; note: string };
export type Calc = { lines: { description: string; category: Cat; billed: number; allowed: number; share: number }[]; gross: number; payable: number };
export type Doc = { id: string; title: string; text: string; quote: string | null; source: string; outcome?: string };
export type Question = { kind: "category" | "differential_billing"; line: number | null; text: string; amount: number | null; options: string[]; spread_before: number; spread_after: number };
export type Result = {
  billed: number; paid: number; entitled: { likely: number; low: number; high: number }; disputable: { likely: number; low: number; high: number };
  verdict: "underpaid" | "underpaid_unexplained" | "insurer_correct" | "overpaid" | "cannot_tell"; warnings: string[]; p_unexplained: number; p_underpaid: number;
  explanations: { probability: number; text: string; text_hi: string; predicted_paid: number; same_result_as: string[] }[];
  questions: Question[]; fair_rule: string; basis: { scope: string; basis: string; note: string }; fair_calculation: Calc; insurer_calculation: Calc | null;
  headline: Record<Lang, string>; advice: Record<Lang, string>; documents: Doc[]; disputes: Doc[]; lines: Line[]; line_posteriors: Partial<Record<Cat, number>>[];
};

export type Cell = { state: string; value: number | null; values?: number[] | null; text: string; quote: string | null; page: number | null };
export type PolicyRead = {
  policy: Policy; terms: Record<string, { value: number | boolean | string | null; quote: string }>; aspects: Record<string, Cell>; limits: { name: string; value: number; quote: string }[];
  sometimes: { field: string; value: number | boolean | string | null; quote: string }[]; room_by_category: boolean; insurer: string | null; starts: string | null; ends: string | null;
  clauses: { page: number; text: string }[]; pages: number; example: boolean; file?: string; id?: string;
};
export type Row = { key: string; name: string; better: number; cells: Cell[]; best: number[]; differs: boolean };
export type Compared = {
  names: string[]; groups: { name: string; rows: Row[] }[]; differences: { key: string; name: string; ahead: string[]; text: string }[]; found: number[]; facts: number; note: string | null;
  stays: { id: string; name: string; billed: number; results: { pays: number; you_pay: number; notes: string[] }[] }[];
};
/** The clauses are only needed for searching, so they stay behind when the rules are sent. */
export const slim = ({ clauses: _c, pages: _p, example: _e, file: _f, id: _i, ...rest }: PolicyRead) => rest;
export const day = (d: string) => new Date(`${d}T00:00:00`).toLocaleDateString("en-IN", { day: "numeric", month: "long", year: "numeric" });
export async function readPolicies(files: File[], say: (s: string) => void): Promise<{ read: PolicyRead[]; failed: string[] }> {
  const read: PolicyRead[] = [], failed: string[] = [];
  for (const [i, f] of files.entries()) {
    say(`Reading ${files.length > 1 ? `${i + 1} of ${files.length}: ` : ""}${f.name}. A long policy takes about 10 seconds.`);
    const b = new FormData();
    b.append("file", f);
    try { read.push({ ...(await api<PolicyRead>("policy", b)), id: crypto.randomUUID?.() ?? `${Date.now()}-${i}` }); } catch (e) { failed.push(`${f.name}: ${(e as Error).message}`); }
  }
  say("");
  return { read, failed };
}
export async function download(path: string, body: unknown, name: string) {
  const r = await fetch(`/api/${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error("The PDF could not be made. Try again.");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(await r.blob());
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export async function api<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const init: RequestInit = body === undefined ? {} : body instanceof FormData ? { method: "POST", body } : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let r: Response;
  try {
    r = await fetch(`/api/${path}`, { ...init, signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new Error("We could not reach the server. Check your connection and try again.");
  }
  if (!r.ok) {
    const d = await r.json().catch(() => null);
    const m = d?.detail;
    throw new Error(typeof m === "string" ? m : Array.isArray(m) ? m.map((x: { msg: string }) => x.msg.replace(/^Value error, /, "")).join(". ") : `The server returned an error (${r.status}).`);
  }
  return r.json();
}

export const rs = (v: number) => `${v < 0 ? "-" : ""}₹${Math.abs(Math.round(v)).toLocaleString("en-IN")}`;
export const pct = (v: number) => (v > 0.995 && v < 1 ? "99%+" : `${Math.round(v * 100)}%`);
export const top = (p: Line["probs"]): Cat => (Object.entries(p ?? { pharmacy: 1 }) as [Cat, number][]).sort((a, b) => b[1] - a[1])[0][0];
export const emptyPolicy: Policy = {
  name: "Your policy", sum_insured: 500000, room_cap: null, room_cap_pct: null, cap_includes_nursing: false, icu_cap: null, icu_cap_pct: null, copay_pct: 0, deductible: 0, sublimit: null,
  excludes_non_medical: true, excludes_consumables: false, room_scope: "unspecified", filed_on: null,
};

export const catName: Record<Cat, [string, string]> = {
  room: ["Room", "कमरा"], icu: ["ICU", "आईसीयू"], nursing: ["Nursing", "नर्सिंग"], professional: ["Doctors and surgeons", "डॉक्टर और सर्जन"], ot: ["Theatre and procedures", "ऑपरेशन थिएटर और प्रक्रियाएँ"],
  pharmacy: ["Medicines", "दवाइयाँ"], consumable: ["Consumables", "उपभोग्य सामग्री"], implant: ["Implants", "इम्प्लांट"], diagnostic: ["Tests and scans", "जाँच और स्कैन"], non_medical: ["Non-medical", "गैर-चिकित्सा"],
};

const words = {
  check: ["Check a claim", "दावा जाँचें"], compare: ["Compare policies", "पॉलिसी तुलना"], port: ["Switch insurer", "कंपनी बदलें"], examples: ["Examples", "उदाहरण"], ask: ["Ask about the rules", "नियम पूछें"], tested: ["How it was tested", "जाँच के नतीजे"],
  billed: ["Hospital bill", "अस्पताल का बिल"], paid: ["Insurer paid", "बीमा कंपनी ने दिया"], due: ["Policy allows", "पॉलिसी के अनुसार"], dispute: ["To dispute", "विवाद योग्य"], rest: ["Your share", "आपका हिस्सा"],
  why: ["How the insurer probably got its number", "बीमा कंपनी ने यह रकम कैसे निकाली होगी"], none: ["None of the usual rules explains it", "कोई सामान्य नियम कारण नहीं बताता"],
  questions: ["Answer this to narrow the result", "नतीजा पक्का करने के लिए जवाब दें"], lines: ["Every line of the bill", "बिल की हर मद"], item: ["Bill line", "मद"], type: ["Type", "प्रकार"],
  insurer: ["Insurer allowed", "कंपनी ने माना"], rules: ["Rules that apply", "लागू नियम"], disputes: ["Similar disputes, won and lost", "मिलते-जुलते विवाद, जीते और हारे"], pack: ["Download evidence pack", "सबूत का PDF लें"],
  own: ["Check your own claim", "अपना दावा जाँचें"], whatif: ["What if the room had cost less?", "अगर कमरा सस्ता होता तो?"], mine: ["Your claim", "आपका दावा"], another: ["Check another claim", "दूसरा दावा जाँचें"],
  example: ["Example", "उदाहरण"], notyours: ["Made-up figures, not your files.", "ये काल्पनिक आँकड़े हैं, आपकी फ़ाइलें नहीं।"], yes: ["Yes", "हाँ"], no: ["No", "नहीं"],
  diff: ["Does this hospital charge more for doctors and surgery in costlier rooms?", "क्या इस अस्पताल में महँगे कमरे पर डॉक्टर और सर्जरी का शुल्क भी बढ़ता है?"], what: ["What is this charge?", "यह किस चीज़ का शुल्क है?"],
} as const;
export const t = (k: keyof typeof words, l: Lang) => words[k][l === "hi" ? 1 : 0];
