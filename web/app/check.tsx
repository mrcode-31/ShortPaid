"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Editor from "./editor";
import { api, CATS, type Case, catName, type Cat, type Lang, pct, type Question, type Result, rs, type Sample, t } from "./lib";

export default function Check({ lang, onCase }: { lang: Lang; onCase: (c: Case) => void }) {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [example, setExample] = useState<Sample | null>(null);   // the example on screen; null when it is the person's own claim
  const [data, setData] = useState<Case | null>(null);
  const [res, setRes] = useState<Result | null>(null);
  const [own, setOwn] = useState<{ data: Case; res: Result } | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState(false);
  const [form, setForm] = useState(0);   // 0 until the form is first opened; a new number gives an empty form
  const last = useRef<AbortController | null>(null);

  const show = useCallback((c: Case, r: Result, s: Sample | null) => {
    setRes(r);
    setData(c);
    setExample(s);
    onCase(c);
  }, [onCase]);

  const run = useCallback(async (c: Case, s: Sample | null) => {
    last.current?.abort();
    const ctl = (last.current = new AbortController());
    setBusy(true);
    setError("");
    try {
      const r = await api<Result>("audit", c, ctl.signal);
      const full = { ...c, claim: { ...c.claim, lines: r.lines } };
      show(full, r, s);
      if (!s) setOwn({ data: full, res: r });
      return true;
    } catch (e) {
      if ((e as Error).name !== "AbortError") setError((e as Error).message);
      return false;
    } finally {
      if (last.current === ctl) setBusy(false);
    }
  }, [show]);

  const pick = useCallback((s: Sample) => {
    setEditing(false);
    void run({ claim: s.claim, insurer: s.insurer, clauses: s.clauses }, s);
  }, [run]);

  useEffect(() => {
    api<Sample[]>("samples").then((s) => { setSamples(s); pick(s[0]); }, (e: Error) => setError(e.message));
  }, [pick]);

  const open = (fresh = false) => {
    setError("");
    setForm((n) => (fresh || !n ? n + 1 : n));
    setEditing(true);
  };
  const back = () => {
    if (!own) return;
    last.current?.abort();
    setBusy(false);
    setError("");
    setEditing(false);
    show(own.data, own.res, null);
  };
  const setCat = (i: number, cat: Cat) => data && run({ ...data, claim: { ...data.claim, lines: data.claim.lines.map((l, k) => (k === i ? { ...l, probs: { [cat]: 1 }, confirmed: true } : l)) } }, example);
  const answer = (q: Question, v: string) =>
    q.kind === "category" ? setCat(q.line!, v as Cat) : data && run({ ...data, claim: { ...data.claim, differential_billing: v === "yes" } }, example);

  return (
    <>
      <div className="wrap picker">
        <div className="row">
          {own ? <>
            <button className="chip" aria-pressed={!editing && !example} onClick={back}>{t("mine", lang)}: {rs(own.res.billed)}</button>
            <button className="chip" onClick={() => open(true)}>{t("another", lang)}</button>
          </> : <button className="btn" aria-pressed={editing} onClick={() => open()}>{t("own", lang)}</button>}
        </div>
        <div className="row examples" role="group" aria-labelledby="examples-label">
          <span id="examples-label" className="small soft">{t("samples", lang)}</span>
          {samples.map((s) => <button key={s.id} className="chip small" aria-pressed={!editing && example?.id === s.id} onClick={() => pick(s)}>{s.title}</button>)}
        </div>
      </div>
      {error && !editing && <div className="wrap" role="alert"><p className="err">{error}</p></div>}
      {form > 0 && <div hidden={!editing}>
        <Editor key={form} lang={lang} start={data} busy={busy} serverError={error} onDone={async (c) => { if (await run(c, null)) { setEditing(false); scrollTo(0, 0); } }} />
      </div>}
      {editing ? null : res && data ? (
        <div className={busy ? "busy" : ""} aria-busy={busy}><Report r={res} data={data} lang={lang} example={example} onBack={own ? back : null} onOwn={() => open()} onCat={setCat} onAnswer={answer} onEdit={() => open()} /></div>
      ) : !error && <div className="wrap answer"><p>Checking an example claim…</p></div>}
    </>
  );
}

function Report({ r, data, lang, example, onBack, onOwn, onCat, onAnswer, onEdit }: { r: Result; data: Case; lang: Lang; example: Sample | null; onBack: (() => void) | null; onOwn: () => void; onCat: (i: number, c: Cat) => void; onAnswer: (q: Question, v: string) => void; onEdit: () => void }) {
  const found = r.verdict.startsWith("underpaid");
  const gap = Math.max(r.entitled.likely - r.paid, 0);
  const w = (v: number) => ({ width: `${(100 * v) / r.billed}%` });
  const ins = r.insurer_calculation;
  return (
    <>
      <div className={`answer ${found ? "found" : ""}`} aria-live="polite">
        <div className="wrap">
          <div className="whose">
            {example ? <><strong>{t("example", lang)}: {example.title}.</strong> <span>{t("notyours", lang)}</span> <button className="plain" onClick={onBack ?? onOwn}>{t(onBack ? "back" : "own", lang)}</button></>
              : <strong>{t("mine", lang)}</strong>}
          </div>
          <h1>{r.headline[lang]}</h1>
          <p>{r.advice[lang]}</p>
          {r.warnings.map((x) => <p key={x} role="alert"><strong>{lang === "hi" ? "दिनों की संख्या जाँचें।" : "Check the number of days."}</strong> {x}</p>)}
          <div className="flow">
            <div><span>{t("billed", lang)}<strong>{rs(r.billed)}</strong></span><i><b style={w(r.billed)} /></i></div>
            <div><span>{t("due", lang)}<strong>{rs(r.entitled.likely)}</strong></span><i><b style={w(r.entitled.likely)} /></i></div>
            <div><span>{t("paid", lang)}<strong>{rs(r.paid)}</strong></span><i><b style={w(r.paid)} />{found && <b className="gap" style={w(gap)} title={`${t("dispute", lang)} ${rs(gap)}`} />}</i></div>
          </div>
          <div className="row" style={{ marginTop: 26 }}><Pack data={data} lang={lang} /><button className="plain" style={{ color: "inherit" }} onClick={onEdit}>{lang === "hi" ? "जानकारी बदलें" : "Change the details"}</button></div>
        </div>
      </div>
      <div className="wrap">
        <section className="two">
          <div>
            <h2>{t("why", lang)}</h2>
            <ul className="why">
              {r.explanations.slice(0, 4).map((e) => (
                <li key={e.text}><strong>{pct(e.probability)}</strong><div>{lang === "hi" ? e.text_hi : e.text}.<span className="meter"><i style={{ width: `${100 * e.probability}%` }} /></span>
                  {e.same_result_as.length > 0 && <details className="small soft"><summary>Other rules give the same amount on this bill</summary>{e.same_result_as.map((s) => <p key={s}>{s}.</p>)}</details>}</div></li>
              ))}
              {r.p_unexplained > 0.02 && <li><strong>{pct(r.p_unexplained)}</strong><div>{t("none", lang)}.<span className="meter"><i style={{ width: `${100 * r.p_unexplained}%` }} /></span></div></li>}
            </ul>
          </div>
          <div>
            {r.questions.length > 0 ? <><h2>{t("questions", lang)}</h2>{r.questions.slice(0, 2).map((q) => (
              <div key={q.kind + q.line} style={{ marginBottom: 20 }}>
                <p>{q.kind === "category" ? <>{t("what", lang)} <strong>{q.text}</strong>, {rs(q.amount!)}</> : t("diff", lang)}</p>
                <div className="row">{q.options.map((o) => <button key={o} className="chip" onClick={() => onAnswer(q, o)}>{o === "yes" || o === "no" ? t(o, lang) : catName[o as Cat][lang === "hi" ? 1 : 0]}</button>)}</div>
                <p className="small soft" style={{ marginTop: 8 }}>{lang === "hi" ? `इस जवाब से अनिश्चितता लगभग ${pct(1 - q.spread_after / q.spread_before)} घटेगी।` : `We expect your answer to remove about ${pct(1 - q.spread_after / q.spread_before)} of the uncertainty.`}</p>
              </div>))}</> : <WhatIf data={data} lang={lang} />}
          </div>
        </section>
        {r.questions.length > 0 && data.claim.policy.room_cap_pct || r.questions.length > 0 && data.claim.policy.room_cap ? <section><WhatIf data={data} lang={lang} /></section> : null}
        <section>
          <h2>{t("lines", lang)}</h2>
          <p className="soft">{lang === "hi" ? "पीली मदों में कंपनी ने कम माना है। प्रकार गलत हो तो बदलें, नतीजा तुरंत बदलेगा।" : "Highlighted lines are where the insurer allowed less than the policy does. If a type is wrong, change it and the result updates."}</p>
          <table className="bill"><thead><tr><th>{t("item", lang)}</th><th style={{ width: 230 }}>{t("type", lang)}</th><th className="n">{t("billed", lang)}</th><th className="n">{t("due", lang)}</th>{ins && <th className="n">{t("insurer", lang)}*</th>}</tr></thead>
            <tbody>{r.fair_calculation.lines.map((f, i) => {
              const got = ins?.lines[i].allowed;
              const sure = r.lines[i].confirmed ? 1 : (r.line_posteriors[i][f.category] ?? 0);
              return (
                <tr key={i} className={got !== undefined && f.allowed - got > 1 ? "hit" : ""}>
                  <td>{f.description}</td>
                  <td><select id={`cat-${i}`} aria-label={`${t("type", lang)}: ${f.description}`} value={f.category} onChange={(e) => onCat(i, e.target.value as Cat)}>
                    {CATS.map((c) => <option key={c} value={c}>{catName[c][lang === "hi" ? 1 : 0]}{c === f.category && sure < 0.9 ? ` (${pct(sure)} ${lang === "hi" ? "पक्का" : "sure"})` : ""}</option>)}</select></td>
                  <td className="n" data-l={t("billed", lang)}>{rs(f.billed)}</td><td className="n" data-l={t("due", lang)}>{rs(f.allowed)}</td>{ins && <td className="n" data-l={t("insurer", lang)}>{rs(got!)}</td>}
                </tr>);
            })}
              <tr className="sum"><td>{lang === "hi" ? "कुल देय" : "Total payable"}</td><td /><td className="n" data-l={t("billed", lang)}>{rs(r.billed)}</td><td className="n" data-l={t("due", lang)}>{rs(r.fair_calculation.payable)}</td>{ins && <td className="n" data-l={t("insurer", lang)}>{rs(ins.payable)}</td>}</tr></tbody></table>
          <p className="small soft" style={{ marginTop: 10 }}>{r.fair_rule}. {r.basis.note}{ins && " *Worked out from the most likely explanation, not confirmed by the insurer."}</p>
        </section>
        <section className="two">
          <Docs title={t("rules", lang)} docs={r.documents} />
          <Docs title={t("disputes", lang)} docs={r.disputes} />
        </section>
      </div>
    </>
  );
}

const outcome: Record<string, string> = { won: "Policyholder won", "partly won": "Partly won", lost: "Policyholder lost", settled: "Settled" };

export function Docs({ title, docs }: { title: string; docs: Result["documents"] }) {
  return (
    <div><h2>{title}</h2><div className="docs">{docs.map((d) => (
      <article key={d.id}><h3>{d.title}{d.outcome && <span className={`tag ${d.outcome}`}>{outcome[d.outcome]}</span>}</h3><p>{d.text}</p><a href={encodeURI(decodeURI(d.source))} target="_blank" rel="noreferrer">Open the source</a></article>
    ))}</div></div>
  );
}

function Pack({ data, lang }: { data: Case; lang: Lang }) {
  const [state, set] = useState<"" | "busy" | "failed">("");
  const get = async () => {
    set("busy");
    try {
      const r = await fetch("/api/evidence", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
      if (!r.ok) throw new Error();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(await r.blob());
      a.download = "shortpaid-evidence.pdf";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      set("");
    } catch {
      set("failed");
    }
  };
  return <><button className="btn" disabled={state === "busy"} onClick={get}>{state === "busy" ? "Preparing…" : t("pack", lang)}</button>{state === "failed" && <span role="alert">The PDF could not be made. Try again.</span>}</>;
}

type Sim = { billed: number; room_rent: number | null; results: { name: string; pays: number; you_pay: number }[] };

function WhatIf({ data, lang }: { data: Case; lang: Lang }) {
  const { claim } = data;
  const [base, setBase] = useState<Sim | null>(null);
  const [rent, setRent] = useState<number | null>(null);
  const [sim, setSim] = useState<Sim | null>(null);
  useEffect(() => {
    const ctl = new AbortController();
    api<Sim>("simulate", { lines: claim.lines, policies: [claim.policy], policy_start: claim.policy_start }, ctl.signal).then((s) => { setBase(s); setSim(s); setRent(s.room_rent); }, () => {});
    return () => ctl.abort();
  }, [claim]);
  useEffect(() => {
    if (!base || rent === null || rent === base.room_rent) { if (base) setSim(base); return; }
    const ctl = new AbortController();
    const id = setTimeout(() => api<Sim>("simulate", { lines: claim.lines, policies: [claim.policy], policy_start: claim.policy_start, room_rent: rent }, ctl.signal).then(setSim, () => {}), 90);
    return () => { clearTimeout(id); ctl.abort(); };
  }, [rent, base, claim]);
  if (!base?.room_rent || !sim || rent === null) return null;
  const max = Math.max(base.room_rent * 1.6, 6000);
  return (
    <div><h2>{t("whatif", lang)}</h2><div className="what">
      <label htmlFor="rent">{lang === "hi" ? "कमरे का किराया प्रतिदिन" : "Room rent per day"}: {rs(rent)}</label>
      <input id="rent" type="range" min={1000} max={Math.ceil(max / 500) * 500} step={100} value={rent} onChange={(e) => setRent(+e.target.value)} />
      <output htmlFor="rent">{rs(sim.results[0].you_pay)}</output>
      <p className="small soft">{lang === "hi" ? `आपकी जेब से। पॉलिसी ${rs(sim.results[0].pays)} देगी।` : `from your pocket. The policy would pay ${rs(sim.results[0].pays)}. Only the room charge changes here; some hospitals also raise doctor and surgery fees with the room.`}</p>
    </div></div>
  );
}
