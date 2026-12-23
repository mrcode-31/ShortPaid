"use client";

import { useEffect, useState } from "react";
import { Report, useAudit } from "./check";
import Compare from "./compare";
import { api, type Lang, type PolicyRead, type Sample } from "./lib";
import Port from "./port";

const KINDS = [["claims", "Claims that were cut"], ["compare", "Three policies compared"], ["port", "Switching insurer"]] as const;
type Kind = (typeof KINDS)[number][0];

export default function Examples({ lang }: { lang: Lang }) {
  const [kind, setKind] = useState<Kind>("claims");
  const [policies, setPolicies] = useState<PolicyRead[]>([]);
  const [err, setErr] = useState("");
  useEffect(() => { api<PolicyRead[]>("example-policies").then((p) => setPolicies(p.map((x, i) => ({ ...x, id: `example-${i}` }))), (e: Error) => setErr(e.message)); }, []);
  return (
    <>
      <div className="wrap"><section style={{ borderTop: 0, paddingBottom: 18 }}>
        <h1>Examples</h1>
        <p style={{ marginTop: 14 }}>Made-up claims and policies, to show what the app does. None of these figures are yours.</p>
        <div className="row" role="group" aria-label="Kind of example">{KINDS.map(([k, name]) => <button key={k} className="chip" aria-pressed={k === kind} onClick={() => setKind(k)}>{name}</button>)}</div>
        {err && <p className="err" role="alert">{err}</p>}
      </section></div>
      {kind === "claims" ? <Claims lang={lang} /> : !policies.length ? !err && <div className="wrap"><p>Reading the example policies…</p></div>
        : kind === "compare" ? <Compare example policies={policies} setPolicies={setPolicies} current={null} /> : <Port example policies={policies} setPolicies={setPolicies} />}
    </>
  );
}

function Claims({ lang }: { lang: Lang }) {
  const { data, res, error, busy, run } = useAudit();
  const [samples, setSamples] = useState<Sample[]>([]);
  const [on, setOn] = useState<Sample | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { api<Sample[]>("samples").then(setSamples, (e: Error) => setErr(e.message)); }, []);
  const pick = async (s: Sample) => { if (await run({ claim: s.claim, insurer: s.insurer, clauses: s.clauses })) setOn(s); };
  return (
    <>
      <div className="wrap" style={{ paddingBottom: 26 }}>
        <div className="cards">{samples.map((s) => <button key={s.id} className="card" aria-pressed={on?.id === s.id} onClick={() => void pick(s)}><strong>{s.title}</strong><span className="small soft">{s.note}</span></button>)}</div>
        {(err || error) && <p className="err" role="alert">{err || error}</p>}
      </div>
      {on && res && data && <Report r={res} data={data} lang={lang} busy={busy} example={on} onChange={(c) => void run(c)} onEdit={null} />}
    </>
  );
}
