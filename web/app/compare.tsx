"use client";

import { type Dispatch, type DragEvent, Fragment, type SetStateAction, useEffect, useMemo, useState } from "react";
import { api, type Case, type Cell, type Compared, day, download, emptyPolicy, type Policy, type PolicyRead, readPolicies, rs, slim } from "./lib";

type Shared = { policies: PolicyRead[]; setPolicies: Dispatch<SetStateAction<PolicyRead[]>>; example?: boolean };
const MOST = 5;
const NEEDS: [string, string[]][] = [
  ["An illness you already have", ["ped_wait", "moratorium", "copay_pct"]], ["Planning a baby", ["maternity", "maternity_wait", "newborn"]], ["Cover for older parents", ["copay_pct", "copay_cases", "ped_wait", "specific_wait", "home_care"]],
  ["A private room", ["room", "room_scope", "icu"]], ["Small, regular costs", ["opd", "day_care", "checkup", "deductible"]], ["A very large bill", ["sum_insured", "restore", "bonus_max", "modern", "donor"]]];
const HELD: [number, string][] = [[0, "Just bought"], [12, "1 year"], [24, "2 years"], [36, "3 years"], [48, "4 years or more"]];

export default function Compare({ policies, setPolicies, current, example }: Shared & { current: Case | null }) {
  const [out, setOut] = useState<Compared | null>(null);
  const [err, setErr] = useState("");
  const [held, setHeld] = useState(48);
  const [needs, setNeeds] = useState<string[]>([]);
  const [only, setOnly] = useState(false);
  const lines = current?.claim.lines ?? null;
  const body = useMemo(() => ({ policies: policies.map(slim), held_months: held, lines }), [policies, held, lines]);
  useEffect(() => {
    if (!body.policies.length) { setOut(null); return; }
    const ctl = new AbortController();
    const id = setTimeout(() => api<Compared>("compare", body, ctl.signal).then((s) => { setOut(s); setErr(""); }, (e: Error) => e.name !== "AbortError" && setErr(e.message)), 150);
    return () => { clearTimeout(id); ctl.abort(); };
  }, [body]);
  const edit = (i: number, p: Partial<Policy>) => setPolicies((a) => a.map((x, k) => (k === i ? { ...x, policy: { ...x.policy, ...p } } : x)));
  const wanted = new Set(NEEDS.filter(([n]) => needs.includes(n)).flatMap(([, k]) => k));
  const ready = out && out.names.length === policies.length ? out : null;   // while a new policy is on its way, the old table no longer fits
  const pinned = ready ? ready.groups.flatMap((g) => g.rows).filter((r) => wanted.has(r.key)) : [];
  const groups = ready ? [...(pinned.length ? [{ name: "What matters to you", rows: pinned }] : []), ...ready.groups.map((g) => ({ ...g, rows: g.rows.filter((r) => !wanted.has(r.key) && (!only || r.differs)) }))].filter((g) => g.rows.length) : [];
  const many = policies.length > 1;
  return (
    <div className="wrap">
      {!example && <section style={{ borderTop: 0 }}><h1>Compare policies</h1>
        <p style={{ marginTop: 14 }}>Add the PDF of each policy. You&apos;ll see room limits, waiting periods, benefits and deadlines side by side, with the clause behind each one. Files are read in memory and not kept.</p>
        <AddPolicies policies={policies} setPolicies={setPolicies} />
      </section>}
      {err && <p className="err" role="alert">{err}</p>}
      {policies.length > 0 && <section style={example ? { borderTop: 0, paddingTop: 0 } : undefined}><h2>{many ? "The policies" : "The policy"}</h2>
        <div className="cards">{policies.map((p, i) => <PolicyCard key={p.id ?? i} p={p} found={ready ? `${ready.found[i]} of ${ready.facts} points found` : ""} onEdit={(x) => edit(i, x)} onRemove={example ? null : () => setPolicies((a) => a.filter((_, k) => k !== i))} />)}</div>
        {!many && <p style={{ marginTop: 16 }}><strong>Add at least one more policy to compare.</strong> Until then, this shows what we read in the first one.</p>}
      </section>}
      {ready && <>
        {ready.differences.length > 0 && <section><h2>Where they differ most</h2>
          <ul className="diffs">{ready.differences.map((d) => <li key={d.key}><strong>{d.name}</strong><span>{d.text}.</span><span className="soft">{d.ahead.length ? `Ahead: ${d.ahead.join(" and ")}` : "Depends on your plan or needs. Read the clauses below."}</span></li>)}</ul></section>}
        <section><h2>What each would pay for the same stay</h2>
          <p className="soft">{lines ? "The first bill is the one from “Check a claim”. The others are made up." : "These bills are made up. Check a claim first and your own bill appears here too."} A policy pays nothing for a stay that falls in its waiting period, so choose how long you would have held it.</p>
          <div className="row" role="group" aria-label="How long the policy has been held" style={{ marginBottom: 20 }}>{HELD.map(([m, n]) => <button key={m} className="chip" aria-pressed={held === m} onClick={() => setHeld(m)}>{n}</button>)}</div>
          <div className="two">{ready.stays.map((s) => <div key={s.id}><h3>{s.name}, bill {rs(s.billed)}</h3><div className="cmp" style={{ marginTop: 12 }}>
            {s.results.map((r, i) => <div key={i}><strong>{ready.names[i]}</strong> pays {rs(r.pays)}. You pay {rs(r.you_pay)}.<i><b style={{ width: `${(100 * r.pays) / s.billed}%` }} /></i>{r.notes.length > 0 && <span className="small soft">{r.notes.join(" ")}</span>}</div>)}</div></div>)}</div></section>
        <section><div className="row" style={{ justifyContent: "space-between" }}><h2 style={{ margin: 0 }}>Every point, side by side</h2>{many && <Pdf body={body} />}</div>
          <p className="soft" style={{ marginTop: 10 }}>Open any answer to read its clause. Highlighted answers are ahead on that point. “Not found” means we did not find it, not that it isn&apos;t covered.</p>
          {ready.note && <p className="note">{ready.note}</p>}
          <div className="row" role="group" aria-label="What matters to you"><span className="small">Put first what matters to you:</span>{NEEDS.map(([n]) => <button key={n} className="chip small" aria-pressed={needs.includes(n)} onClick={() => setNeeds((a) => (a.includes(n) ? a.filter((x) => x !== n) : [...a, n]))}>{n}</button>)}</div>
          {many && <label className="check"><input id={example ? "only-x" : "only"} type="checkbox" checked={only} onChange={(e) => setOnly(e.target.checked)} />Show only the points that differ</label>}
          <div className="scroll" tabIndex={0} role="region" aria-label="Comparison table"><table className="matrix" style={{ minWidth: 200 + 210 * policies.length }}><thead><tr><th scope="col">Point</th>{ready.names.map((n, i) => <th key={i} scope="col">{n}</th>)}</tr></thead>
            <tbody>{groups.map((g) => <Fragment key={g.name}><tr className="group"><th colSpan={policies.length + 1} scope="colgroup">{g.name}</th></tr>
              {g.rows.map((r) => <tr key={r.key}><th scope="row">{r.name}</th>{r.cells.map((c, i) => <td key={i} className={r.best.includes(i) ? "best" : ""}><Answer c={c} best={r.best.includes(i)} /></td>)}</tr>)}</Fragment>)}</tbody></table></div></section>
        <AskThem policies={policies} />
      </>}
    </div>
  );
}

function Answer({ c, best }: { c: Cell; best: boolean }) {
  const label = <>{c.text}{best && <span className="sr"> (ahead)</span>}</>;
  if (!c.quote) return <span className={c.state === "missing" ? "soft" : ""}>{label}</span>;
  return <details><summary>{label}</summary><p className="small">“{c.quote}”{c.page ? ` Page ${c.page}.` : ""}</p></details>;
}

function Pdf({ body }: { body: unknown }) {
  const [state, set] = useState<"" | "busy" | "failed">("");
  const get = async () => { set("busy"); try { await download("compare-pdf", body, "policy-comparison.pdf"); set(""); } catch { set("failed"); } };
  return <span>{state === "failed" && <span role="alert" className="err">The PDF could not be made. Try again. </span>}<button className="btn" disabled={state === "busy"} onClick={get}>{state === "busy" ? "Preparing…" : "Download the comparison"}</button></span>;
}

export function AddPolicies({ policies, setPolicies, label = "Add policy PDFs" }: Shared & { label?: string }) {
  const [wait, setWait] = useState("");
  const [err, setErr] = useState("");
  const [over, setOver] = useState(false);
  const room = MOST - policies.length;
  const add = async (list: FileList | null) => {
    const files = [...(list ?? [])];
    if (!files.length || wait) return;
    setErr("");
    const { read, failed } = await readPolicies(files.slice(0, room), setWait);
    setPolicies((a) => [...a, ...read].slice(0, MOST));
    setErr([...failed, ...(files.length > room ? [`You can compare up to ${MOST} policies. We left out ${files.slice(room).map((f) => f.name).join(", ")}.`] : [])].join(" "));
  };
  const drop = (e: DragEvent) => { e.preventDefault(); setOver(false); void add(e.dataTransfer.files); };
  if (room <= 0) return <p className="note">You have added {MOST} policies, which is the most we compare at once. Remove one to add another.</p>;
  return (
    <>
      <div className={`drop ${over ? "over" : ""}`} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={drop}>
        <label>{label}, one file for each policy<input type="file" accept=".pdf" multiple disabled={!!wait} onChange={(e) => { const f = e.target.files; void add(f).finally(() => { e.target.value = ""; }); }} /></label>
        <button className="plain" disabled={!!wait} onClick={() => setPolicies((a) => [...a, { policy: { ...emptyPolicy, name: `Policy ${a.length + 1}` }, terms: {}, aspects: {}, limits: [], sometimes: [], room_by_category: false, insurer: null, starts: null, ends: null, clauses: [], pages: 0, example: false, id: `typed-${Date.now()}` }])}>No PDF? Type in the main rules</button>
      </div>
      {wait && <p className="note" role="status">{wait}</p>}
      {err && <p className="err" role="alert">{err}</p>}
    </>
  );
}

function PolicyCard({ p, found, onEdit, onRemove }: { p: PolicyRead; found: string; onEdit: (p: Partial<Policy>) => void; onRemove: (() => void) | null }) {
  const x = p.policy, k = p.id ?? x.name;
  const num = (key: keyof Policy, name: string, empty: number | null, ph?: string) => <label>{name}<input id={`${key}-${k}`} type="number" min={0} step="any" placeholder={ph} value={(x[key] as number | null) || ""} onChange={(e) => onEdit({ [key]: e.target.value === "" ? empty : +e.target.value })} /></label>;
  return (
    <div className="card">
      <label>Name<input id={`name-${k}`} value={x.name} maxLength={60} onChange={(e) => onEdit({ name: e.target.value })} /></label>
      <p className="small soft">{[p.insurer, p.pages ? `${p.pages} pages` : "typed in", p.starts && `from ${day(p.starts)}`, p.pages ? found : ""].filter(Boolean).join(", ")}</p>
      {!("sum_insured" in p.terms) && p.pages > 0 && <p className="small"><strong>The PDF doesn&apos;t say what sum insured you chose.</strong> Enter it, because limits given in percent depend on it.</p>}
      <label>Sum insured (₹)<input id={`sum-${k}`} type="number" min={1} value={x.sum_insured || ""} onChange={(e) => +e.target.value > 0 && onEdit({ sum_insured: +e.target.value })} /></label>
      <details><summary>Correct the payment rules</summary><div className="grid">
        {num("room_cap", "Room limit per day (₹)", null, "No limit")}{num("room_cap_pct", "or room limit (% of sum insured)", null, "No limit")}{num("icu_cap", "ICU limit per day (₹)", null, "No limit")}{num("icu_cap_pct", "or ICU limit (% of sum insured)", null, "No limit")}{num("copay_pct", "Co-payment (%)", 0, "0")}{num("deductible", "Deductible (₹)", 0, "0")}
        <label>If the room costs more, the policy cuts<select id={`scope-${k}`} value={x.room_scope} onChange={(e) => onEdit({ room_scope: e.target.value as Policy["room_scope"] })}><option value="unspecified">I don&apos;t know</option><option value="associated">Room, nursing, doctors and theatre</option><option value="room_only">Room rent only</option><option value="all">Every charge on the bill</option></select></label></div></details>
      <div className="row">{onRemove && <button className="plain small" onClick={onRemove}>Remove</button>}{p.file && <a className="small" href={`/api/example-policies/${p.file}`}>Download this example PDF</a>}</div>
    </div>
  );
}

type Clause = { page: number; text: string };
type Found = { name: string; found: boolean; hits: Clause[]; maybe?: Clause };
const QUESTIONS = ["Is dental treatment covered?", "Is treatment outside India covered?", "Is mental illness covered?", "Can I cancel and get my premium back?"];

function Clauses({ x }: { x: Found }) {
  const quote = (h: Clause) => <p key={h.text} className="small">“{h.text}” Page {h.page}.</p>;
  if (!x.found) return <><p className="small soft">No clause clearly answers this. That doesn&apos;t mean it isn&apos;t covered.</p>{x.maybe && <details><summary>See the closest clause</summary>{quote(x.maybe)}</details>}</>;
  return <>{quote(x.hits[0])}{x.hits.length > 1 && <details><summary>{x.hits.length === 2 ? "One more clause" : "Two more clauses"} that may help</summary>{x.hits.slice(1).map(quote)}</details>}</>;
}

function AskThem({ policies }: { policies: PolicyRead[] }) {
  const [q, setQ] = useState("");
  const [a, setA] = useState<{ q: string; answers: Found[] } | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const have = policies.filter((p) => p.clauses.length);
  if (!have.length) return null;
  const ask = async (text: string) => {
    setBusy(true);
    setErr("");
    try { setA({ q: text, ...(await api<{ answers: Found[] }>("ask-policies", { question: text, policies: have.map((p) => [p.policy.name, p.clauses]) })) }); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  return (
    <section><h2>Ask {have.length > 1 ? "all of them" : "this policy"} a question</h2>
      <p className="soft">For anything the table leaves out. You get the closest clause from each policy, word for word. The search can pick the wrong clause, so read it before you rely on it.</p>
      <form onSubmit={(e) => { e.preventDefault(); void ask(q); }}><label>Your question<input value={q} maxLength={400} onChange={(e) => setQ(e.target.value)} /></label><button className="btn" style={{ marginTop: 12 }} disabled={busy || q.trim().length < 3}>{busy ? "Searching…" : "Search the policies"}</button></form>
      <div className="row" style={{ marginTop: 14 }}>{QUESTIONS.map((x) => <button key={x} className="chip small" disabled={busy} onClick={() => { setQ(x); void ask(x); }}>{x}</button>)}</div>
      {busy && <p className="small soft" role="status">The first question takes longer, because every clause is read once.</p>}
      {err && <p className="err" role="alert">{err}</p>}
      {a && <div aria-live="polite" style={{ marginTop: 22 }}><h3>{a.q}</h3><div className="cards">{a.answers.map((x, i) => <div key={i} className="card"><strong>{x.name}</strong><Clauses x={x} /></div>)}</div></div>}
    </section>
  );
}
