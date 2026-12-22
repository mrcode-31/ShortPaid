"use client";

import { useEffect, useState } from "react";
import { api, type Case, emptyPolicy, type Policy, rs } from "./lib";

type Sim = { billed: number; results: { name: string; pays: number; you_pay: number }[] };

export default function Compare({ current }: { current: Case | null }) {
  const [pols, setPols] = useState<Policy[]>([
    { ...emptyPolicy, name: "Policy A", room_cap: 5000, room_scope: "associated" }, { ...emptyPolicy, name: "Policy B", copay_pct: 10 }, { ...emptyPolicy, name: "Policy C" }]);
  const [sim, setSim] = useState<Sim | null>(null);
  const [err, setErr] = useState("");
  const lines = current?.claim.lines;
  useEffect(() => {
    if (!lines) return;
    const ctl = new AbortController();
    const id = setTimeout(() => api<Sim>("simulate", { lines, policies: pols }, ctl.signal).then((s) => { setSim(s); setErr(""); }, (e: Error) => e.name !== "AbortError" && setErr(e.message)), 150);
    return () => { clearTimeout(id); ctl.abort(); };
  }, [lines, pols]);
  const set = (i: number, p: Partial<Policy>) => setPols(pols.map((x, k) => (k === i ? { ...x, ...p } : x)));
  return (
    <div className="wrap">
      <section style={{ borderTop: 0 }}><h1>The same bill under different policies</h1><p style={{ marginTop: 14 }}>This uses the {sim ? rs(sim.billed) : ""} bill from “Check a claim”. It shows what each policy would pay for this one stay. It does not recommend a policy.</p>
        {err && <p className="err" role="alert">{err}</p>}
        <div className="cmp" style={{ marginTop: 26 }}>{sim?.results.map((r, i) => <div key={i}><strong>{r.name}</strong> pays {rs(r.pays)}. You pay {rs(r.you_pay)}.<i><b style={{ width: `${(100 * r.pays) / sim.billed}%` }} /></i></div>)}</div></section>
      {pols.map((p, i) => (
        <section key={i}><div className="row"><h2 style={{ margin: 0 }}>{p.name || `Policy ${i + 1}`}</h2>{pols.length > 1 && <button className="plain small" onClick={() => setPols(pols.filter((_, k) => k !== i))}>Remove</button>}</div>
          <div className="grid"><label>Name<input id={`n${i}`} value={p.name} maxLength={60} onChange={(e) => set(i, { name: e.target.value })} /></label>
            <label>Sum insured (₹)<input id={`s${i}`} type="number" min={1} value={p.sum_insured || ""} onChange={(e) => set(i, { sum_insured: +e.target.value })} /></label>
            <label>Room limit per day (₹)<input id={`r${i}`} type="number" min={0} placeholder="No limit" value={p.room_cap ?? ""} onChange={(e) => set(i, { room_cap: +e.target.value || null })} /></label>
            <label>Co-payment (%)<input id={`c${i}`} type="number" min={0} max={100} value={p.copay_pct} onChange={(e) => set(i, { copay_pct: +e.target.value })} /></label>
            <label>Deductible (₹)<input id={`e${i}`} type="number" min={0} value={p.deductible} onChange={(e) => set(i, { deductible: +e.target.value })} /></label></div>
          <label className="check"><input id={`x${i}`} type="checkbox" checked={p.excludes_consumables} onChange={(e) => set(i, { excludes_consumables: e.target.checked })} />Consumables are not covered</label></section>))}
      {pols.length < 5 && <button className="chip" style={{ marginBottom: 32 }} onClick={() => setPols([...pols, { ...emptyPolicy, name: `Policy ${"ABCDE"[pols.length]}` }])}>Add a policy</button>}
    </div>
  );
}
