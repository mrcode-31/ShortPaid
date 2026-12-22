"use client";

import { useEffect, useState } from "react";
import Ask from "./ask";
import Check from "./check";
import Compare from "./compare";
import Tested from "./tested";
import { type Case, type Lang, t } from "./lib";

const VIEWS = ["check", "compare", "ask", "tested"] as const;
type View = (typeof VIEWS)[number];

export default function Page() {
  const [view, setView] = useState<View>("check");
  const [lang, setLang] = useState<Lang>("en");
  const [current, setCurrent] = useState<Case | null>(null);
  useEffect(() => {
    const read = () => setView(VIEWS.find((v) => v === location.hash.slice(1)) ?? "check");
    read();
    addEventListener("hashchange", read);
    return () => removeEventListener("hashchange", read);
  }, []);
  useEffect(() => { document.documentElement.lang = lang; }, [lang]);
  return (
    <>
      <header>
        <div className="wrap">
          <span className="logo">ShortPaid</span>
          <nav aria-label="Main">
            {VIEWS.map((v) => (
              <button key={v} aria-current={v === view ? "page" : undefined} onClick={() => { location.hash = v; }}>{t(v, lang)}</button>
            ))}
          </nav>
          <button className="plain" lang={lang === "en" ? "hi" : "en"} onClick={() => setLang(lang === "en" ? "hi" : "en")}>{lang === "en" ? "हिंदी" : "English"}</button>
        </div>
      </header>
      <main>
        <div hidden={view !== "check"}><Check lang={lang} onCase={setCurrent} /></div>
        {view === "compare" && <Compare current={current} />}
        {view === "ask" && <Ask current={current} />}
        {view === "tested" && <Tested />}
      </main>
      <footer><div className="wrap small soft">
        <p>ShortPaid estimates what a policy should pay. It is not legal advice, and it does not recommend any policy. Check every clause against your own documents before you act.</p>
      </div></footer>
    </>
  );
}
