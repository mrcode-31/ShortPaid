"use client";

import { type FormEvent, useState } from "react";
import { Docs } from "./check";
import { api, type Case, type Doc } from "./lib";

type Answer = { answer: string | null; refused: boolean; reason?: string; citations: Doc[]; hits: Doc[] };
const examples = ["Can they cut my medicines because I took a costlier room?", "Must the insurer explain a partial payment?", "How long do I have to go to the Ombudsman?", "Has anyone lost a complaint about proportionate deduction?"];

export default function Ask({ current }: { current: Case | null }) {
  const [q, setQ] = useState(examples[0]);
  const [on, setOn] = useState(current?.claim.policy_start ?? "2023-04-01");
  const [insurer, setInsurer] = useState(current?.insurer ?? "");
  const [a, setA] = useState<Answer | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const ask = async (text: string) => {
    setBusy(true);
    setErr("");
    try { setA(await api<Answer>("ask", { question: text, on: on || null, insurer: insurer || null })); } catch (e) { setErr((e as Error).message); setA(null); } finally { setBusy(false); }
  };
  const submit = (e: FormEvent) => { e.preventDefault(); void ask(q); };
  return (
    <div className="wrap">
      <section style={{ borderTop: 0 }}><h1>Ask about the rules</h1><p style={{ marginTop: 14 }}>Answers come from a small library of IRDAI rules, policy clauses and Ombudsman decisions. Only rules in force on your date are used. If the library doesn&apos;t cover your question, you&apos;ll be told so.</p>
        <form onSubmit={submit}><label>Your question<input id="q" value={q} maxLength={600} onChange={(e) => setQ(e.target.value)} /></label>
          <div className="grid"><label>Rules in force on<input id="on" type="date" value={on} onChange={(e) => setOn(e.target.value)} /></label><label>Insurer<select id="ins" value={insurer} onChange={(e) => setInsurer(e.target.value)}><option value="">Any</option><option>New India</option></select></label></div>
          <button className="btn" disabled={busy || q.trim().length < 3}>{busy ? "Looking…" : "Ask"}</button></form>
        <div className="samples">{examples.map((x) => <button key={x} className="chip" onClick={() => { setQ(x); void ask(x); }}>{x}</button>)}</div>
        {err && <p className="err" role="alert">{err}</p>}</section>
      {a && <section aria-live="polite">{a.refused ? <><h2>We can&apos;t answer that reliably</h2><p>{a.reason}</p>{a.hits.length > 0 && <Docs title="Closest entries in the library" docs={a.hits.slice(0, 2)} />}</> : <><p style={{ fontSize: 21, lineHeight: 1.45 }}>{a.answer}</p><Docs title="Where this comes from" docs={a.citations} /></>}</section>}
    </div>
  );
}
