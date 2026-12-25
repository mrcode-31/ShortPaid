"use client";

import { useEffect, useState } from "react";
import { api, pct, rs } from "./lib";

type V = { mean_rupee_error: number; median_rupee_error: number; wrong_cuts_caught: number; false_flags: number; range_contains_truth: number; right_reason: number };
type M = { synthetic: { accuracy: number }; final_test: { accuracy: number; macro_f1: number; ece: number } };
type R = {
  claims: { claims: number; wrong_cuts: number; correct_claims: number; versions: Record<string, V> };
  classifier: { final_test_lines: number; models: Record<string, M> };
  reading: Record<string, Record<string, { bills: number; line_precision: number; line_recall: number }>>;
  rag: Record<"tuned", { questions: number; unanswerable: number; retrieval: Record<string, { top1: number; top3: number; out_of_date_or_wrong_insurer_in_top3: number }>; answers: Record<string, { refused_when_unanswerable: number }> }>;
  real_policies?: { first_runs: { group: string; version: string; policies: number; rules: number; rules_found: number; wrong_rules: number; fully_right: number }[] };
  question_tests?: { first_runs: { name: string; version: string; questions: number; right: number }[] };
  aspects?: { policies: number; facts: number; right: number; missed: number; wrong: number; first_look: { right: number; missed: number; wrong: number } };
  unseen?: Record<string, { claims: number; upload_only: number; lines_and_rules_corrected: number; types_corrected_too: number }>;
  clauses?: { tests: Record<string, number>; models: Record<string, Record<string, number>> };
};

export default function Tested() {
  const [r, setR] = useState<R | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { api<R>("results").then(setR, (e: Error) => setErr(e.message)); }, []);
  if (!r) return <div className="wrap answer"><p>{err || "Loading results…"}</p></div>;
  const full = r.claims.versions["full system"], odd = r.claims.versions["full system, unfamiliar item names"];
  return (
    <>
      <div className="answer found"><div className="wrap"><h1>It caught {pct(full.wrong_cuts_caught)} of wrong deductions and wrongly flagged {pct(full.false_flags)} of correct ones</h1>
        <p>Measured on {r.claims.claims} synthetic claims: {r.claims.wrong_cuts} with a planted error and {r.claims.correct_claims} settled correctly. With item names the model had never seen, it caught {pct(odd.wrong_cuts_caught)} and wrongly flagged {pct(odd.false_flags)}. These are generated claims, not real ones, so expect real bills to be closer to the second pair, or worse.</p></div></div>
      <div className="wrap">
        {r.unseen && <section><h2>New bills and policies it had never seen</h2><p className="soft">Four sets of 24 made-up claims, each with new policy wording and new bill designs. A claim is right when the verdict is right and the amount is within 2% or ₹100. Only a first run is a fair score, because the mistakes it showed were then fixed.</p><div className="scroll"><table style={{ minWidth: 720 }}><thead><tr><th>Set and run</th><th className="n">Right from the upload alone</th><th className="n">After you correct lines and rules</th><th className="n">After you correct line types too</th></tr></thead>
          <tbody>{Object.entries(r.unseen).map(([k, v]) => <tr key={k} className={k.includes("fair score") ? "hit" : ""}><td>{k}</td><td className="n">{v.upload_only} of {v.claims}</td><td className="n">{v.lines_and_rules_corrected} of {v.claims}</td><td className="n">{v.types_corrected_too} of {v.claims}</td></tr>)}</tbody></table></div></section>}
        {r.real_policies && <section><h2>Real policies it had never read</h2><p className="soft">Published wordings of Indian insurers. The right answers were written down before each run. A policy counts only when every payment rule is right and nothing wrong is filled in.</p><div className="scroll"><table style={{ minWidth: 720 }}><thead><tr><th>Group</th><th>Version</th><th className="n">Rules found</th><th className="n">Wrong rules</th><th className="n">Policies with no mistake</th></tr></thead>
          <tbody>{r.real_policies.first_runs.map((v) => <tr key={v.group + v.version}><td>{v.group}</td><td>{v.version[0].toUpperCase() + v.version.slice(1)}</td><td className="n">{v.rules_found} of {v.rules}</td><td className="n">{v.wrong_rules}</td><td className="n">{v.fully_right} of {v.policies} ({pct(v.fully_right / v.policies)})</td></tr>)}</tbody></table></div></section>}
        {r.question_tests && <section><h2>Answering questions it had never seen</h2><p className="soft">Questions copied from public FAQ pages, each asked once. An answer is right when the first source or clause shown answers the question, or when nothing answers it and the app says so.</p><div className="scroll"><table style={{ minWidth: 640 }}><thead><tr><th>Test</th><th>Version</th><th className="n">Right</th></tr></thead>
          <tbody>{r.question_tests.first_runs.map((v) => <tr key={v.name + v.version}><td>{v.name}</td><td>{v.version}</td><td className="n">{v.right} of {v.questions} ({pct(v.right / v.questions)})</td></tr>)}</tbody></table></div></section>}
        <section><h2>What happens when a part is removed</h2><div className="scroll"><table style={{ minWidth: 720 }}><thead><tr><th>Version</th><th className="n">Average rupee error</th><th className="n">Wrong cuts caught</th><th className="n">False flags</th><th className="n">Right reason</th><th className="n">Range holds the truth</th></tr></thead>
          <tbody>{Object.entries(r.claims.versions).map(([k, v]) => <tr key={k} className={k === "full system" ? "hit" : ""}><td>{k[0].toUpperCase() + k.slice(1)}</td><td className="n">{rs(v.mean_rupee_error)}</td><td className="n">{pct(v.wrong_cuts_caught)}</td><td className="n">{pct(v.false_flags)}</td><td className="n">{pct(v.right_reason)}</td><td className="n">{pct(v.range_contains_truth)}</td></tr>)}</tbody></table></div></section>
        <section><h2>Sorting bill lines into types</h2><p className="soft">{r.classifier.final_test_lines} lines written separately from the training generator, with wording it had not seen. Calibration error is the gap between how sure the model is and how often it is right.</p><div className="scroll"><table><thead><tr><th>Model</th><th className="n">Accuracy</th><th className="n">Macro F1</th><th className="n">Calibration error</th></tr></thead>
          <tbody>{Object.entries(r.classifier.models).map(([k, v]) => <tr key={k}><td>{k[0].toUpperCase() + k.slice(1)}</td><td className="n">{pct(v.final_test.accuracy)}</td><td className="n">{v.final_test.macro_f1.toFixed(2)}</td><td className="n">{(100 * v.final_test.ece).toFixed(1)}%</td></tr>)}</tbody></table></div></section>
        <section className="two"><div><h2>Reading bills</h2><table><thead><tr><th>Bills and method</th><th className="n">Lines found</th></tr></thead><tbody>{Object.entries(r.reading).filter(([k]) => k.includes("layouts")).flatMap(([k, v]) => Object.entries(v).map(([m, x]) => <tr key={k + m}><td>{k[0].toUpperCase() + k.slice(1)}, {m}</td><td className="n">{pct(x.line_recall)}</td></tr>))}</tbody></table></div>
          <div><h2>Finding the right rule</h2><p className="soft">{r.rag.tuned.questions} practice questions with an answer in the rules library. Practice questions are kinder than new ones.</p><table><thead><tr><th>Search method</th><th className="n">Right first</th><th className="n">In the first three</th></tr></thead><tbody>{Object.entries(r.rag.tuned.retrieval).map(([k, v]) => <tr key={k}><td>{k[0].toUpperCase() + k.slice(1)}</td><td className="n">{pct(v.top1)}</td><td className="n">{pct(v.top3)}</td></tr>)}</tbody></table></div></section>
        {r.aspects && <section><h2>Reading policies for a comparison</h2><p className="soft">{r.aspects.facts} facts in {r.aspects.policies} published policy wordings, written down by hand first. Only the first row is a fair score, because the mistakes it showed were then fixed.</p><table><thead><tr><th>Run</th><th className="n">Right</th><th className="n">Missed</th><th className="n">Wrong</th></tr></thead><tbody>{([["First time read", r.aspects.first_look], ["After the fixes", r.aspects]] as const).map(([k, v]) => <tr key={k}><td>{k}</td><td className="n">{v.right}</td><td className="n">{v.missed}</td><td className="n">{v.wrong}</td></tr>)}</tbody></table></section>}
        {r.clauses && <section><h2>Turning policy wording into rules</h2><p className="soft">Share of clauses where every rule was read exactly right.</p><div className="scroll"><table><thead><tr><th>Method</th>{Object.entries(r.clauses.tests).map(([k, n]) => <th key={k} className="n">{k} ({n})</th>)}</tr></thead><tbody>{Object.entries(r.clauses.models).map(([k, v]) => <tr key={k}><td>{k}</td>{Object.keys(r.clauses!.tests).map((c) => <td key={c} className="n">{v[c] === undefined ? "" : pct(v[c])}</td>)}</tr>)}</tbody></table></div></section>}
      </div>
    </>
  );
}
