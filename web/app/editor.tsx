"use client";

import { useState } from "react";
import { api, type Case, CATS, type Cat, catName, emptyPolicy, type Lang, type Line, type Policy, rs, top } from "./lib";

type Fix = { row: number; from: number; to: number; why: string };
type Extra = { name: string; amount: number };
type BillCheck = { sum: number; total: number | null; matches: boolean; fixes: Fix[]; suggestions: Fix[][]; category_totals: Extra[]; not_charges: Extra[] };
type Term = { value: number | boolean | string | null; quote: string };
type Terms = { terms: Record<string, Term>; sometimes: (Term & { field: string })[]; left_out: string[]; limits: { name: string; value: number; quote: string }[]; room_by_category: boolean; starts: string | null; ends: string | null; insurer: string | null; model: string };
const blank: Line = { description: "", amount: 0, qty: 1, probs: null, confirmed: false };

const numeric: [keyof Policy, string, string][] = [
  ["sum_insured", "Sum insured (₹)", "500000"], ["room_cap", "Room limit per day (₹)", "No limit"], ["room_cap_pct", "or room limit (% of sum insured)", "No limit"], ["icu_cap", "ICU limit per day (₹)", "No limit"],
  ["icu_cap_pct", "or ICU limit (% of sum insured)", "No limit"], ["copay_pct", "Co-payment (%)", "0"], ["deductible", "Deductible (₹)", "0"], ["sublimit", "Limit for this treatment (₹)", "No limit"],
];

const day = (d: string) => new Date(`${d}T00:00:00`).toLocaleDateString("en-IN", { day: "numeric", month: "long", year: "numeric" });
const termName: Record<string, string> = {
  sum_insured: "Sum insured", room_cap: "Room limit per day", room_cap_pct: "Room limit per day", cap_includes_nursing: "Room limit also covers nursing", icu_cap: "ICU limit per day", icu_cap_pct: "ICU limit per day", copay_pct: "Co-payment",
  deductible: "Deductible", sublimit: "Limit for one treatment", excludes_non_medical: "Non-medical items", excludes_consumables: "Consumables", room_scope: "If the room costs more than the limit",
};
const scopeName: Record<string, string> = { room_only: "only the room charge is cut", associated: "room, doctor, nursing and theatre charges are cut", all: "every charge is cut" };
const termValue = (k: string, v: Term["value"]) => {
  if (v === null) return "no limit in rupees";
  if (k === "room_scope") return scopeName[String(v)];
  if (k.startsWith("excludes")) return v ? "not covered" : "covered";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (k === "copay_pct") return v ? `${v}%` : "none";
  if (k.endsWith("_pct")) return `${v}% of the sum insured`;
  return v ? rs(Number(v)) : "none";
};

export default function Editor({ start, busy, serverError, onDone, lang }: { start: Case | null; busy: boolean; serverError: string; onDone: (c: Case) => void; lang: Lang }) {
  const [lines, setLines] = useState<Line[]>([{ ...blank }]);
  const [policy, setPolicy] = useState<Policy>({ ...emptyPolicy });
  const [meta, setMeta] = useState({ paid: "", start: "", admitted: "", insurer: "" });
  const [quotes, setQuotes] = useState<string[]>([]);
  const [check, setCheck] = useState<BillCheck | null>(null);
  const [days, setDays] = useState<number[]>([]);
  const [wording, setWording] = useState("");
  const [wait, setWait] = useState("");
  const [note, setNote] = useState("");
  const [read, setRead] = useState<Terms | null>(null);
  const [err, setErr] = useState("");
  const total = lines.reduce((s, l) => s + (l.amount || 0), 0);
  const edit = (i: number, p: Partial<Line>) => setLines(lines.map((l, k) => (k === i ? { ...l, ...p } : l)));

  const work = async (label: string, fn: () => Promise<void>) => {
    setWait(label);
    setErr("");
    try { await fn(); } catch (e) { setErr((e as Error).message); } finally { setWait(""); }
  };
  const readBill = (f?: File) => f && work("Reading the bill. A scan can take about 10 seconds a page.", async () => {
    const b = new FormData();
    b.append("file", f);
    const r = await api<{ lines: Line[]; check: BillCheck; days_needed: number[] }>("read-bill", b);
    setDays(r.days_needed);
    setLines(r.lines);
    setCheck(r.check);
  });
  const applyTerms = (r: Terms, whole: boolean) => {
    const keys = Object.keys(r.terms);
    setRead(r);
    // Limits from an earlier policy must not stay behind when another one is read.
    if (keys.length) setPolicy((p) => ({ ...(whole ? { ...emptyPolicy, sum_insured: p.sum_insured } : p), ...Object.fromEntries(keys.map((k) => [k, r.terms[k].value])) }));
    setMeta((m) => ({ ...m, start: r.starts ?? m.start, insurer: r.insurer ?? m.insurer }));
    setQuotes(keys.map((k) => r.terms[k].quote));
    setNote(keys.length ? "Here is what we read. Check each rule against its quote, and change anything that is wrong below." : "We found no payment rules in this wording. Fill in the fields yourself.");
  };
  const readPolicy = (f?: File) => f && work("Reading the policy. A long wording can take a few minutes.", async () => {
    const b = new FormData();
    b.append("file", f);
    applyTerms(await api<Terms>("read-policy", b), true);
  });
  const submit = () => {
    const good = lines.filter((l) => l.description.trim() && l.amount > 0);
    if (!good.length) return setErr("Add at least one bill line with an amount.");
    if (meta.paid === "" || Number.isNaN(+meta.paid)) return setErr("Enter the amount the insurer paid.");
    if (!(policy.sum_insured > 0)) return setErr("Enter the sum insured.");
    setErr("");
    onDone({ claim: { policy, lines: good, paid: +meta.paid, policy_start: meta.start || null, admitted_on: meta.admitted || null, differential_billing: null }, insurer: meta.insurer.trim() || null, clauses: quotes });
  };
  const fill = () => {
    if (!start) return;
    setLines(start.claim.lines);
    setPolicy(start.claim.policy);
    setQuotes(start.clauses);
    setRead(null);
    setMeta({ paid: String(start.claim.paid), start: start.claim.policy_start ?? "", admitted: start.claim.admitted_on ?? "", insurer: start.insurer ?? "" });
  };

  return (
    <div className="wrap">
      <section style={{ borderTop: 0 }}>
        <h1>Check your own claim</h1>
        <p style={{ marginTop: 14 }}>You need the hospital bill, the policy wording and the amount the insurer paid. Files are read in memory and not kept.</p>
        {start && <button className="plain" onClick={fill}>Start from the claim you were just looking at</button>}
        {wait && <p className="note" role="status">{wait}</p>}
      </section>
      <section>
        <h2>The bill</h2>
        <label>Upload a PDF or photo<input id="bill-file" type="file" accept=".pdf,image/*" disabled={!!wait} onChange={(e) => { void readBill(e.target.files?.[0]); e.target.value = ""; }} /></label>
        {check && (check.total === null ? <p className="note">We found no printed total, so we could not check the sum. Compare the lines with your bill.</p>
          : check.matches ? <p className="note">The lines add up to the printed total of {rs(check.total)}.{check.fixes.map((f) => ` We corrected line ${f.row + 1} from ${rs(f.from)} to ${rs(f.to)}, because quantity × rate gives that amount.`)}</p>
            : <div className="note"><p>The lines add up to {rs(check.sum)}, but the bill says {rs(check.total)}. Check the amounts below.</p>
              {check.suggestions.map((s, i) => <p key={i}><button className="plain" onClick={() => { setLines(lines.map((l, k) => { const f = s.find((x) => x.row === k); return f ? { ...l, amount: f.to } : l; })); setCheck({ ...check, sum: check.total!, matches: true, suggestions: [], fixes: [] }); }}>Use {s.map((f) => `${rs(f.to)} for line ${f.row + 1}`).join(" and ")}</button> <span className="soft">({s.map((f) => f.why).join(", ")})</span></p>)}</div>)}
        {check && check.category_totals.length > 0 && <p className="note">We left out {check.category_totals.map((c) => `${c.name} (${rs(c.amount)})`).join(", ")}, because {check.category_totals.length > 1 ? "these are category totals and their items are" : "this is a category total and its items are"} already listed.</p>}
        {check && check.not_charges.length > 0 && <p className="note">We did not count these as charges, because they are payments, balances or lines below the total: {check.not_charges.map((c) => `${c.name} (${rs(c.amount)})`).join(", ")}.</p>}
        {days.length > 0 && <p className="note"><strong>Enter the number of days for {days.map((i) => lines[i]?.description).filter(Boolean).join(" and ")}.</strong> The bill doesn&apos;t show it, and the daily room limit depends on it.</p>}
        <div className="scroll"><table style={{ marginTop: 14, minWidth: 760 }}><thead><tr><th>Description</th><th style={{ width: 224 }}>Type</th><th style={{ width: 90 }}>Qty/days</th><th style={{ width: 130 }}>Amount (₹)</th><th style={{ width: 70 }} /></tr></thead>
          <tbody>{lines.map((l, i) => (
            <tr key={i}><td><input id={`d${i}`} aria-label={`Description, line ${i + 1}`} value={l.description} placeholder="Room rent" onChange={(e) => edit(i, l.confirmed ? { description: e.target.value } : { description: e.target.value, probs: null })} /></td>
              <td><select id={`t${i}`} aria-label={`Type, line ${i + 1}`} value={l.probs ? top(l.probs) : ""} onChange={(e) => edit(i, e.target.value ? { probs: { [e.target.value]: 1 }, confirmed: true } : { probs: null, confirmed: false })}><option value="">Work it out</option>{CATS.map((c: Cat) => <option key={c} value={c}>{catName[c][lang === "hi" ? 1 : 0]}</option>)}</select></td>
              <td><input id={`q${i}`} aria-label={`Quantity, line ${i + 1}`} type="number" min={0.01} step="any" value={l.qty || ""} onChange={(e) => edit(i, { qty: +e.target.value })} /></td>
              <td><input id={`a${i}`} aria-label={`Amount, line ${i + 1}`} type="number" min={0} step="any" value={l.amount || ""} onChange={(e) => edit(i, { amount: +e.target.value })} /></td>
              <td><button className="plain small" aria-label={`Remove line ${i + 1}`} onClick={() => setLines(lines.length > 1 ? lines.filter((_, k) => k !== i) : [{ ...blank }])}>Remove</button></td></tr>))}</tbody></table></div>
        <div className="row" style={{ marginTop: 12 }}><button className="chip" onClick={() => setLines([...lines, { ...blank }])}>Add a line</button><strong>Total {rs(total)}</strong><span className="small soft">For room rent, put the number of days in Qty.</span></div>
      </section>
      <section>
        <h2>The policy</h2>
        <div className="two"><label>Upload the policy wording (PDF)<input id="policy-file" type="file" accept=".pdf" disabled={!!wait} onChange={(e) => { void readPolicy(e.target.files?.[0]); e.target.value = ""; }} /></label>
          <label>or paste the room rent and co-payment clauses<textarea id="wording" rows={3} value={wording} onChange={(e) => setWording(e.target.value)} /><button className="chip" style={{ justifySelf: "start", marginTop: 6 }} disabled={!!wait || wording.trim().length < 10} onClick={() => work("Reading the clauses.", async () => applyTerms(await api<Terms>("read-policy-text", { text: wording }), false))}>Read these clauses</button></label></div>
        {note && <div className="note" role="status"><p>{note}</p>
          {read && Object.entries(read.terms).map(([k, t]) => <p key={k}><strong>{termName[k] ?? k}: {termValue(k, t.value)}</strong><br /><span className="small">“{t.quote.length > 320 ? `${t.quote.slice(0, 320)}…` : t.quote}”</span></p>)}
          {!read && quotes.map((q, i) => <p key={i} className="small">“{q}”</p>)}
          {read && read.starts && <p><strong>Policy period: {day(read.starts)}{read.ends ? ` to ${day(read.ends)}` : ""}</strong></p>}
          {read && read.room_by_category && <p>This policy sets your room by category, not by a rupee limit. If the insurer says your room was above your category, enter that category&apos;s daily rent as the room limit.</p>}
          {read && read.left_out.length > 0 && <p>We skipped the clauses for {read.left_out.join(", ")}, because your certificate does not show them as chosen.</p>}
          {read && read.limits.length > 0 && <><p><strong>This policy pays only up to a limit for some treatments. Was this stay for one of them?</strong></p>
            <div className="row" role="group" aria-label="Treatment limits">{read.limits.map((x) => <button key={x.name} className="chip" aria-pressed={policy.sublimit === x.value} onClick={() => setPolicy({ ...policy, sublimit: policy.sublimit === x.value ? null : x.value })}>{x.name}: {rs(x.value)}</button>)}</div>
            <p className="small">If it was none of these, leave them unselected.</p></>}
          {read && read.sometimes.length > 0 && <><p>We did not fill these in, because they apply only in some cases. Add them below if they apply to you.</p>{read.sometimes.map((t, i) => <p key={i}><strong>{termName[t.field]}: {termValue(t.field, t.value)}</strong><br /><span className="small">“{t.quote}”</span></p>)}</>}
        </div>}
        {read?.ends && meta.admitted && (meta.admitted > read.ends || (read.starts && meta.admitted < read.starts)) && <p className="err">The admission date is outside this policy&apos;s period, so this policy may not cover the stay.</p>}
        <div className="grid">{numeric.map(([k, name, ph]) => <label key={k}>{name}<input id={k} type="number" min={0} step="any" placeholder={ph} value={(policy[k] as number | null) || ""} onChange={(e) => setPolicy({ ...policy, [k]: e.target.value === "" ? (k === "copay_pct" || k === "deductible" || k === "sum_insured" ? 0 : null) : +e.target.value })} /></label>)}
          <label>If the room costs more than the limit, the policy cuts<select id="room_scope" value={policy.room_scope} onChange={(e) => setPolicy({ ...policy, room_scope: e.target.value as Policy["room_scope"] })}><option value="unspecified">I don&apos;t know</option><option value="associated">Room, nursing, doctors and theatre</option><option value="room_only">Room rent only</option><option value="all">Every charge on the bill</option></select></label></div>
        {([["cap_includes_nursing", "The room limit also covers nursing (“room, boarding and nursing”)"], ["excludes_non_medical", "Non-medical items are not covered"], ["excludes_consumables", "Consumables are not covered"]] as const).map(([k, name]) => <label key={k} className="check"><input id={k} type="checkbox" checked={policy[k]} onChange={(e) => setPolicy({ ...policy, [k]: e.target.checked })} />{name}</label>)}
      </section>
      <section>
        <h2>The payment</h2>
        <div className="grid"><label>Amount the insurer paid (₹)<input id="paid" type="number" min={0} step="any" value={meta.paid} onChange={(e) => setMeta({ ...meta, paid: e.target.value })} /></label>
          <label>Policy start or last renewal<input id="start" type="date" value={meta.start} onChange={(e) => setMeta({ ...meta, start: e.target.value })} /></label>
          <label>Date of admission<input id="admitted" type="date" value={meta.admitted} onChange={(e) => setMeta({ ...meta, admitted: e.target.value })} /></label>
          <label>Insurer<input id="insurer" value={meta.insurer} onChange={(e) => setMeta({ ...meta, insurer: e.target.value })} /></label></div>
        <p className="small soft">The start date decides which IRDAI rules applied to your policy.</p>
        {(err || serverError) && <p className="err" role="alert">{err || serverError}</p>}
        <button className="btn" disabled={busy || !!wait} onClick={submit}>{busy ? "Checking…" : "Check this claim"}</button>
      </section>
    </div>
  );
}
