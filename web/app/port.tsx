"use client";

import { type Dispatch, type SetStateAction, useEffect, useMemo, useState } from "react";
import { AddPolicies } from "./compare";
import { api, type Cell, day, type PolicyRead, rs, slim } from "./lib";

type Part = { amount: number; since: string; kind: "carried" | "bonus" | "extra"; over: string };
type Change = { key: string; name: string; old: string; new: string };
type Plan = {
  tranches: Part[]; new_sum: number; carried: number; extra: number; lost_cover: number; moratorium: Part[]; steps: { on: string; amount: number }[]; cannot_know: string[];
  waits: { key: string; for: string; wait: string | null; note: string | null; parts: Part[]; fresh?: string }[];
  timeline: { days_left: number; warning: string | null; steps: { on: string; what: string }[] }; changes: Record<"better" | "worse" | "check", Change[]>;
  claim: { known: boolean; text: string; ready?: number; pays?: number; you_pay?: number; if_bought_new?: number } | null;
};
const iso = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const shift = (s: string, days: number, months = 0) => { const d = new Date(`${s}T00:00:00`); d.setMonth(d.getMonth() + months); d.setDate(d.getDate() + days); return iso(d); };
const partName = { carried: "carried over", bonus: "bonus, carried over", extra: "new cover" };
const WAITS: [string, string][] = [["ped_wait", "Illnesses you already have (months)"], ["specific_wait", "Listed treatments (months)"], ["maternity_wait", "Maternity (months)"]];

export default function Port({ policies, setPolicies, example }: { policies: PolicyRead[]; setPolicies: Dispatch<SetStateAction<PolicyRead[]>>; example?: boolean }) {
  const [ids, setIds] = useState<[string, string]>(["", ""]);
  const old = policies.find((p) => p.id === ids[0]) ?? policies[0], next = policies.find((p) => p.id === ids[1] && p !== old) ?? policies.find((p) => p !== old);
  return (
    <div className="wrap">
      {!example && <section style={{ borderTop: 0 }}><h1>Switch insurer without starting again</h1>
        <p style={{ marginTop: 14 }}>When you move your policy to another insurer at renewal, called porting, the waiting time you have served moves too, but only up to your old cover. This shows what carries over, what starts again, and when.</p>
        <AddPolicies policies={policies} setPolicies={setPolicies} label="Add your old and new policy PDFs" />
        {policies.length === 1 && <p><strong>Now add the policy you want to move to.</strong></p>}
      </section>}
      {old && next && <Plans key={`${old.id}-${next.id}`} old={old} next={next} policies={policies} setIds={setIds} setPolicies={setPolicies} example={!!example} />}
    </div>
  );
}

function Plans({ old, next, policies, setIds, setPolicies, example }: { old: PolicyRead; next: PolicyRead; policies: PolicyRead[]; setIds: (x: [string, string]) => void; setPolicies: Dispatch<SetStateAction<PolicyRead[]>>; example: boolean }) {
  const [today] = useState(() => iso(new Date()));
  const [renewal, setRenewal] = useState(() => {
    if (!old.ends || example) return shift(today, 50);
    return shift(old.ends, 1);
  });
  const [since, setSince] = useState(() => (old.starts && !example ? old.starts : shift(today, 50, -24)));
  const [raised, setRaised] = useState<{ amount: string; since: string }>({ amount: "", since: "" });
  const [bonus, setBonus] = useState("");
  const [test, setTest] = useState({ amount: "800000", on: shift(today, 50, 14), what: "ped_wait" });
  const [plan, setPlan] = useState<Plan | null>(null);
  const [err, setErr] = useState("");
  const body = useMemo(() => {
    const total = old.policy.sum_insured, up = Math.min(+raised.amount || 0, total - 1);
    const layers = up > 0 && raised.since ? [{ amount: total - up, since }, { amount: up, since: raised.since }] : [{ amount: total, since }];
    return { old: slim(old), new: slim(next), layers, bonus: +bonus || 0, renewal, claim_amount: +test.amount || null, claim_on: test.on || null, claim_for: test.what };
  }, [old, next, since, raised, bonus, renewal, test]);
  useEffect(() => {
    if (!body.renewal || !since) return;
    const ctl = new AbortController();
    const id = setTimeout(() => api<Plan>("port", body, ctl.signal).then((p) => { setPlan(p); setErr(""); }, (e: Error) => { if (e.name !== "AbortError") { setErr(e.message); setPlan(null); } }), 150);
    return () => { clearTimeout(id); ctl.abort(); };
  }, [body, since]);
  const change = (p: PolicyRead, f: (x: PolicyRead) => PolicyRead) => setPolicies((a) => a.map((x) => (x.id === p.id ? f(x) : x)));
  const setSum = (p: PolicyRead, v: string) => +v > 0 && change(p, (x) => ({ ...x, policy: { ...x.policy, sum_insured: +v } }));
  const setWait = (key: string, v: string) => change(next, (x) => ({ ...x, aspects: { ...x.aspects, [key]: (v === "" ? { state: "missing", value: null, text: "Not found", quote: null, page: null } : { state: "value", value: +v, text: `${v} months (entered)`, quote: null, page: null }) satisfies Cell } }));
  const waitValue = (key: string) => { const c = next.aspects[key]; return c?.value ?? (c?.values?.length ? Math.max(...c.values) : ""); };
  const pick = (label: string, me: PolicyRead, other: PolicyRead, set: (id: string) => void) => <label>{label}<select value={me.id} onChange={(e) => set(e.target.value)}>{policies.filter((p) => p !== other || policies.length === 2).map((p) => <option key={p.id} value={p.id}>{p.policy.name}</option>)}</select></label>;
  const full = plan?.steps.at(-1);
  return (
    <>
      <section style={example ? { borderTop: 0, paddingTop: 0 } : undefined}><h2>Your switch</h2>
        <div className="grid">
          {pick("You have now", old, next, (id) => setIds([id, id === next.id ? old.id! : next.id!]))}
          {pick("You want to move to", next, old, (id) => setIds([id === old.id ? next.id! : old.id!, id]))}
          <label>Renewal date of the old policy<input type="date" value={renewal} onChange={(e) => setRenewal(e.target.value)} /></label>
          <label>Covered without a break since<input type="date" value={since} onChange={(e) => setSince(e.target.value)} /><span className="small soft">The first policy, not the last renewal</span></label>
          <label>Old sum insured (₹)<input type="number" min={1} value={old.policy.sum_insured || ""} onChange={(e) => setSum(old, e.target.value)} /></label>
          <label>New sum insured (₹)<input type="number" min={1} value={next.policy.sum_insured || ""} onChange={(e) => setSum(next, e.target.value)} /></label>
          <label>Bonus earned so far (₹)<input type="number" min={0} placeholder="0" value={bonus} onChange={(e) => setBonus(e.target.value)} /></label>
        </div>
        <details><summary>You raised the old sum insured at some point, or a waiting period is wrong</summary><div className="grid">
          <label>Raised by (₹)<input type="number" min={0} placeholder="0" value={raised.amount} onChange={(e) => setRaised({ ...raised, amount: e.target.value })} /></label>
          <label>Raised on<input type="date" value={raised.since} onChange={(e) => setRaised({ ...raised, since: e.target.value })} /></label>
          {WAITS.map(([k, n]) => <label key={k}>New policy: {n}<input type="number" min={0} max={120} value={waitValue(k)} placeholder="Not found" onChange={(e) => setWait(k, e.target.value)} /></label>)}
        </div></details>
        {err && <p className="err" role="alert">{err}</p>}
      </section>
      {plan && <>
        <section aria-live="polite"><h2>For an illness you already had</h2>
          {plan.steps.length === 0 ? <p>We did not find this waiting period in the new policy. Enter it above to see the dates.</p> : <>
            <p className="lead">{full && plan.steps.length === 1 ? (full.on <= renewal ? `The full ${rs(plan.new_sum)} works from the first day.` : `Nothing is covered until ${day(full.on)}.`)
              : `${plan.steps[0].amount ? `${rs(plan.steps[0].amount)} works from the first day` : `Nothing is covered on the first day`}. The full ${rs(plan.new_sum)} is ready on ${day(full!.on)}.`}</p>
            <div className="cmp">{plan.steps.map((s) => <div key={s.on}><strong>From {day(s.on)}:</strong> {rs(s.amount)} usable<i><b style={{ width: `${(100 * s.amount) / plan.new_sum}%` }} /></i></div>)}</div></>}
          {plan.extra > 0 && <p className="note">You are adding {rs(plan.extra)} of new cover. It starts every waiting period again. The {rs(plan.carried)} you already had keeps its time.</p>}
          {plan.lost_cover > 0 && <p className="note"><strong>The new cover is {rs(plan.lost_cover)} smaller than what you have now, counting your bonus.</strong> Ask for at least {rs(plan.carried + plan.lost_cover)} to keep all your credit.</p>}
        </section>
        <section><h2>When each wait ends</h2>
          <div className="scroll"><table className="matrix" style={{ minWidth: 640 }}><thead><tr><th>Part of the cover</th>{plan.waits.map((w) => <th key={w.key}>{w.for[0].toUpperCase() + w.for.slice(1)}{w.wait && <span className="small soft"><br />Wait: {w.wait}</span>}</th>)}<th>Claims can no longer be refused for non-disclosure</th></tr></thead>
            <tbody>{plan.tranches.map((p, i) => <tr key={i}><th scope="row">{rs(p.amount)}<span className="small soft"><br />{partName[p.kind]}, since {day(p.since)}</span></th>{plan.waits.map((w) => <td key={w.key}>{!w.parts[i] ? <span className="soft">Not found</span> : w.parts[i].over <= renewal ? <strong>Done</strong> : day(w.parts[i].over)}</td>)}<td>{plan.moratorium[i].over <= renewal ? <strong>Already</strong> : `From ${day(plan.moratorium[i].over)}`}</td></tr>)}</tbody></table></div>
          {plan.waits.filter((w) => w.note).map((w) => <p key={w.key} className="small soft" style={{ marginTop: 10 }}><strong>{w.for[0].toUpperCase() + w.for.slice(1)}:</strong> {w.note}</p>)}
          <p className="small soft" style={{ marginTop: 10 }}>Fraud can always be a reason to refuse. The five-year rule and the credit for time served come from paragraphs 12 and 13 of the <a href="https://irdai.gov.in/document-detail?documentId=4942918" target="_blank" rel="noreferrer">IRDAI Master Circular on Health Insurance, 29 May 2024</a>.</p>
        </section>
        <section><h2>Try a claim after the switch</h2>
          <div className="grid"><label>Claim amount (₹)<input type="number" min={1} value={test.amount} onChange={(e) => setTest({ ...test, amount: e.target.value })} /></label><label>Admitted on<input type="date" value={test.on} min={renewal} onChange={(e) => setTest({ ...test, on: e.target.value })} /></label>
            <label>For<select value={test.what} onChange={(e) => setTest({ ...test, what: e.target.value })}>{[["ped_wait", "An illness you already had"], ["specific_wait", "A listed treatment, such as cataract"], ["maternity_wait", "Maternity"], ["initial_wait", "A new illness"]].map(([k, n]) => <option key={k} value={k}>{n}</option>)}</select></label></div>
          {plan.claim && (plan.claim.known ? <><p className="lead">The waiting periods let it pay {rs(plan.claim.pays!)}. You would pay {rs(plan.claim.you_pay!)}.</p><p>{plan.claim.text} If you bought the same policy new instead of porting, it would be {rs(plan.claim.if_bought_new!)}.</p></> : <p>{plan.claim.text}</p>)}
        </section>
        <section className="two"><ChangeList title="Better in the new policy" rows={plan.changes.better} none="Nothing we could compare is better." /><ChangeList title="Worse in the new policy" rows={plan.changes.worse} none="Nothing we could compare is worse." /></section>
        {plan.changes.check.length > 0 && <section><details><summary><strong>{plan.changes.check.length} more points differ, but need a closer look</strong></summary><p className="small soft" style={{ marginTop: 8 }}>One policy doesn&apos;t mention these, or its figure depends on the plan.</p><ChangeList title="" rows={plan.changes.check} none="" /></details></section>}
        <section className="two"><div><h2>When to apply</h2>{plan.timeline.warning && <p className="err">{plan.timeline.warning}</p>}<ul className="diffs">{plan.timeline.steps.map((s) => <li key={s.on}><strong>{day(s.on)}</strong><span>{s.what}</span></li>)}</ul>
          <p className="small soft" style={{ marginTop: 12 }}>Your old insurer has 72 hours to send your records, and the new one has 5 days after that to decide. IRDAI sets those two limits. The days for applying are what insurers publish, so check with yours.</p></div>
          <div><h2>What only the insurer can tell you</h2><ul>{plan.cannot_know.map((x) => <li key={x}>{x}</li>)}</ul><p><strong>Do not let the old policy lapse while you wait.</strong> A gap can lose all your credit.</p></div></section>
      </>}
    </>
  );
}

function ChangeList({ title, rows, none }: { title: string; rows: Change[]; none: string }) {
  return <div>{title && <h2>{title}</h2>}{rows.length ? <ul className="diffs">{rows.map((r) => <li key={r.key}><strong>{r.name}</strong><span>{r.old} → {r.new}</span></li>)}</ul> : <p className="soft">{none}</p>}</div>;
}
