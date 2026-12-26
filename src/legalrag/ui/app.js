import { call, fill, html, toast } from "./dom.js";
import { createSplash } from "./splash.js";

const MAX_CONTRACTS = 4;
const SIDE = 468; // width of the left column, as in app.css
const GAP = 74; // from the left column to the page, bridged by the pointer
const NARROW = 1000;

const main = document.getElementById("main");
const state = { view: "start", docs: [], q: "", result: null, error: null, saved: false };
const library = new Map(); // doc_id -> company, kind, year, pages
const details = new Map(); // doc_id -> page sizes
let about = { model: "", result: null };
let model = { state: "unknown", model: "" };
let reviews = [];
let example = null;
let turn = 0; // an answer that arrives after the person moved on is dropped
let slow = 0;

/* ---- names */
const info = (id) => library.get(id) || { company: id, kind: "Contract", year: null, pages: 0 };
const label = (id) => {
  const c = info(id);
  return html`<b>${c.company}</b>, ${c.kind.toLowerCase()}${c.year ? ` (${c.year})` : ""}`;
};
const joined = (ids) =>
  ids.map((id, i) => html`${i === 0 ? "" : i === ids.length - 1 ? " and " : ", "}${label(id)}`);
const plain = (text) => text.replace(/\s+/g, " ").trim();
const statements = () => state.result?.statements || [];

/* ---- the question, shown in every asking view */
const field = () => html`<label class="hide" for="q">Your question</label>
  <textarea class="question" id="q" rows="1" maxlength="500" placeholder="What do you want to know?">${state.q}</textarea>`;
const go = () => html`<button class="go" data-ask ${state.docs.length && state.view !== "busy" ? "" : html`disabled`}>${
  state.docs.length > 1 ? "Compare the clauses" : "Find the clause"}</button>`;
const chosen = (change) => html`<ul class="chosen">${
  state.docs.length
    ? state.docs.map((d, i) => html`<li><span class="name">${label(d)}</span>${
        change && !i && html`<button class="quiet" data-go="start">Change</button>`}</li>`)
    : html`<li class="empty">No contract chosen yet</li>`}</ul>`;

const WARNINGS = ["not_running", "model_missing"];
function modelWarning() {
  const text = {
    not_running: html`<p>The language model is not running, so new questions cannot be answered. Start Ollama, then check again.</p>`,
    model_missing: html`<p>The language model is not installed. Run <code>ollama pull ${model.model}</code>, then check again.</p>`,
  }[model.state];
  return text && html`<div class="warn" role="alert">${text}<button class="quiet" data-recheck>Check again</button></div>`;
}
const DISCLAIMER = "Quotes from the contract, found automatically. This is not legal advice.";

/* ---- an answer: a red flag whose pointer runs to the marked words */
function flag(st, k, mine) {
  const at = mine ? mine.indexOf(st) : 0;
  const text = plain(st.text);
  const next = mine && mine.length > 1 && statements().indexOf(mine[(at + 1) % mine.length]);
  return html`<article class="flag ${text.length > 330 ? "long" : ""} ${st.unsure ? "unsure" : ""}" data-flag="${k}" ${at ? html`hidden` : ""}>
    ${mine && html`<h2>${info(st.doc_id).company}<span>, ${info(st.doc_id).kind.toLowerCase()}</span></h2>`}
    ${st.unsure && html`<p class="doubt"><b>Not sure, please check this yourself</b>These are the contract's words, but a second check doubts that they answer your question.</p>`}
    <blockquote>${text}</blockquote>
    ${!st.exact_quote && html`<p class="own">These are not the contract's own words. Read the marked clause.</p>`}
    <footer><button data-show="${k}">Page ${st.evidence[0].page_start} of ${info(st.doc_id).pages}</button>
      <button data-copy="${k}">Copy with source</button>
      ${mine && mine.length > 1 && html`<button data-next="${next}" data-from="${k}">Clause ${at + 1} of ${mine.length}, show next</button>`}
    </footer></article>`;
}

function marks(st, k, hidden, page, ratio, left) {
  const boxes = st.evidence.flatMap((e) => e.boxes).filter((b) => b.page === page.no);
  if (!boxes.length) return "";
  // Point at the first line that starts at the margin, so the pointer never covers other words.
  const edge = Math.min(...boxes.map((b) => b.x0));
  const first = boxes.find((b) => b.x0 < edge + 4);
  const tip = Math.min(edge, boxes.length > 1 ? edge : page.width * 0.09) * ratio - 8;
  const middle = ((first.y0 + first.y1) / 2) * ratio;
  const bottom = (b, n) => {
    const next = boxes[n + 1];
    return next && next.y0 > b.y0 + 2 && next.y0 < b.y1 + 4 ? next.y0 * ratio - 1.5 : b.y1 * ratio + 1.5;
  };
  const target = st.evidence[0].page_start === page.no;
  return html`${boxes.map((b, n) => html`<span class="mark ${st.unsure ? "unsure" : ""}" data-css="--i:${n};left:${b.x0 * ratio - 3}px;top:${
      b.y0 * ratio - 1.5}px;width:${(b.x1 - b.x0) * ratio + 6}px;height:${bottom(b, n) - b.y0 * ratio + 1.5}px"></span>`)}
    ${target && html`<span class="pointer ${st.unsure ? "unsure" : ""}" data-target="${k}" ${hidden ? html`hidden` : ""} data-css="left:${-left}px;top:${
      middle - 12}px;width:${left + tip}px"></span>`}`;
}

/* every page of the contract; the pictures load when they come into view */
function sheets(doc, width, mine, left) {
  const pages = details.get(doc)?.pages || [];
  return pages.map((size, i) => {
    const page = { no: i + 1, width: size.width };
    const ratio = width / size.width;
    return html`<div class="page" data-page="${page.no}" data-css="width:${width}px;height:${size.height * ratio}px">
      <img alt="Page ${page.no}" loading="lazy" src="/contracts/${encodeURIComponent(doc)}/pages/${page.no}.png">
      ${mine.map((s, at) => marks(s, statements().indexOf(s), state.docs.length > 1 && at, page, ratio, left))}
      <span class="no">Page ${page.no} of ${pages.length}</span></div>`;
  });
}

/* ---- no answer: a white slip without a flag, and what to do next */
function slip() {
  const { reason, review_id: saved } = state.result;
  const kept = saved !== null && html`<p>The question is saved under Questions to check.</p>`;
  if (state.docs.length > 1) {
    return html`<div class="slip"><h2>No fair comparison possible</h2>
      <p>At least one of these contracts has no clear clause on this. Showing only one side could mislead you.</p>${kept}
      <div class="do">${state.docs.map((d) => html`<button class="act" data-only="${d}">Ask only ${info(d).company}</button>`)}</div></div>`;
  }
  if (reason === "model_found_no_evidence") {
    return html`<div class="slip"><h2>Nothing found in this contract</h2>
      <p>No clause seems to deal with this. The search can miss things, so read the contract before you rely on it.</p>
      <div class="do"><button class="act" data-read>Read the contract</button></div></div>`;
  }
  return html`<div class="slip"><h2>No clear answer</h2>
    <p>Some clauses come close, but none of them clearly answers the question, so none is shown as an answer.</p>${kept}
    <div class="do"><button class="act" data-go="check">Open Questions to check</button><button class="act" data-read>Read the contract</button></div></div>`;
}
function failure() {
  const known = {
    BusyError: ["Another question is still being answered", "Only one question is answered at a time. Try again in a moment."],
    offline: ["The app's server does not answer", "Is the window in which you started it still open? Start it again, then ask again."],
    LLMError: model.state === "ready" || model.state === "unknown"
      ? ["The language model gave no usable reply", "Nothing is shown, because nothing could be checked. Asking again often helps."]
      : ["The language model is not running", "Start Ollama, then ask again. Your question is still here."],
  }[state.error.kind] || ["The question could not be answered", state.error.message];
  return html`<div class="slip" role="alert"><h2>${known[0]}</h2><p>${known[1]}</p>
    <div class="do"><button class="act" data-ask>Ask again</button></div></div>`;
}
const busy = () => html`<div class="busy">Reading the ${state.docs.length > 1 ? "contracts" : "contract"}, usually 3 to 10 seconds<i></i>
  <p class="note" id="slow" hidden>Still working. The first question after a start takes longer, because the language model has to load.</p></div>`;
const more = () => state.saved && html`<div class="next">
  <button class="quiet" data-example="1">Compare two contracts</button><button class="quiet" data-example="2">See it refuse</button>
  <button class="quiet" data-go="start">Ask your own</button></div>`;

/* ---- views */
const EXAMPLES = [
  ["Is consent needed to assign this agreement or transfer rights under it?", ["LoyaltyPoint"]],
  ["Compare the governing law in the two agreements. How do they differ?", ["Hemispherx", "ElectraMeccanica Vehicles"]],
  ["Does a merger or sale of one of the parties affect the contract?", ["Chaparral Resources"]],
];
const idsOf = (names) => names.map((n) => [...library.values()].find((c) => c.company === n)?.doc_id);
const usable = () => EXAMPLES.map(([q, names], i) => ({ i, q, names, docs: idsOf(names) })).filter((x) => x.docs.every(Boolean));

function renderStart() {
  fill(main, html`<div class="one"><section class="side">
      <div class="ask">${chosen(false)}${field()}${go()}${modelWarning()}</div>
      <ul class="examples">${usable().map((x) => html`<li><button data-example="${x.i}">${x.q}<small>${x.names.join(" and ")}</small></button></li>`)}</ul>
    </section>
    <section class="drawer"><h1>Choose a contract</h1>
      <p>Pick one to find a clause in it, or up to four to compare them. This demo answers only about the contracts listed here. <button class="quiet" data-why>Why only these?</button></p>
      <input class="search" type="search" placeholder="Search by company or type" aria-label="Search contracts">
      <ul class="contracts">${[...library.values()].map((c) => {
        const on = state.docs.includes(c.doc_id);
        return html`<li><button data-doc="${c.doc_id}" aria-pressed="${String(on)}"><span class="box">${on && "✓"}</span>
          <span><b>${c.company}</b><br><small>${c.kind}</small></span><small>${c.year ? `${c.year}, ` : ""}${c.pages} pages</small></button></li>`;
      })}</ul></section></div>`);
}

function renderOne(fresh) {
  const wide = innerWidth > NARROW;
  const left = wide ? GAP : 24;
  const width = Math.min(900, wide ? innerWidth - SIDE - left - 52 : innerWidth - 40);
  const found = statements();
  const body = state.view === "busy" ? busy()
    : state.error ? failure()
    : !state.result ? ""
    : html`${found.length ? found.map((s, k) => flag(s, k)) : slip()}
        ${more()}<p class="note">${DISCLAIMER}${state.saved && " This first answer is saved. Your own questions are answered live."}${
          found.some((s) => s.unsure) && " This question is also listed under Questions to check."}</p>`;
  fill(main, html`<div class="one"><section class="side"><div class="ask">${chosen(true)}${field()}${go()}${!state.error && modelWarning()}</div>
      <div class="answers" aria-live="polite">${body}</div></section>
    <section class="pane ${fresh ? "fresh" : ""}" tabindex="0" aria-label="Contract pages">
      <div class="pages ${found.length ? "" : "plain"}">${sheets(state.docs[0], width, found, left)}</div></section></div>`);
  grow(); // first: it moves the flag
  if (found.length) point(0, false);
}

function renderMany(fresh) {
  const n = state.docs.length;
  const column = Math.max(innerWidth > NARROW ? 440 : 300, (innerWidth - 64 - 20 * (n - 1)) / n);
  const width = Math.min(860, column - 44);
  const found = statements();
  fill(main, html`<div class="many"><section class="bar"><div>${field()}</div>${go()}
      <div class="links"><button class="quiet" data-go="start">Change contracts</button><span class="note">${DISCLAIMER}</span></div></section>
    <section class="cols">${state.docs.map((d) => {
      const mine = found.filter((s) => s.doc_id === d);
      return html`<div class="col"><div class="stack">${mine.map((s) => flag(s, found.indexOf(s), mine))}</div>
        <div class="pane ${fresh ? "fresh" : ""}" tabindex="0" aria-label="Pages of ${info(d).company}"><div class="pages">${sheets(d, width, mine, 26)}</div></div></div>`;
    })}</section></div>`);
  grow();
  for (const d of state.docs) point(found.findIndex((s) => s.doc_id === d), false);
}

/* scroll so that the marked line sits level with its flag */
function point(k, smooth = true) {
  const pointer = main.querySelector(`[data-target="${k}"]`);
  const card = main.querySelector(`[data-flag="${k}"]`);
  if (!pointer || !card) return;
  const pane = pointer.closest(".pane");
  const beside = card.closest(".side") && innerWidth > NARROW;
  const box = pane.getBoundingClientRect();
  const wanted = beside
    ? Math.min(Math.max(card.getBoundingClientRect().top + 20, box.top + 40), box.bottom - 120)
    : box.top + Math.min(150, pane.clientHeight * 0.4);
  const top = pane.scrollTop + pointer.getBoundingClientRect().top - wanted;
  pane.scrollTo({ top, behavior: smooth ? "smooth" : "instant" });
}

const doubted = (r) => r.reason === "shown_with_a_warning";
const VERDICTS = {
  shown: [["answer_right", "The answer is right"], ["answer_wrong", "The answer is wrong"]],
  withheld: [["should_have_answered", "There is an answer"], ["correctly_refused", "There is no answer"]],
};
const SAVED = {
  answer_right: "Saved: the answer is right.",
  answer_wrong: "Saved: the answer is wrong.",
  should_have_answered: "Saved: the contract does answer it.",
  correctly_refused: "Saved: the contract does not answer it.",
};
function renderCheck() {
  fill(main, html`<div class="queue"><div><h1>Questions to check</h1>
    <p class="intro">These had no clear answer, or one that was marked as not sure. Read the contract, then record what you found, so the same gap can be fixed.</p>
    ${reviews.length ? html`<ul class="items">${reviews.map((r) => html`<li><h2>${r.question}</h2>
        <p>${joined(r.doc_ids)}${r.times_asked > 1 ? `. Asked ${r.times_asked} times.` : "."}${doubted(r) && " An answer was shown, marked as not sure."}</p>
        ${r.done ? html`<div class="do done">${r.done}</div>` : html`<div class="do">
          ${doubted(r) && html`<button class="act" data-again="${r.id}">Show the answer</button>`}${r.doc_ids.filter((d) => library.has(d)).map((d) => html`<button class="act" data-open="${d}">Open ${info(d).company}</button>`)}<span class="spring"></span>
          ${VERDICTS[doubted(r) ? "shown" : "withheld"].map(([d, text]) => html`<button class="act" data-decide="${d}" data-id="${r.id}">${text}</button>`)}
          <button class="act" data-decide="dismissed" data-id="${r.id}">Remove</button></div>`}</li>`)}</ul>`
      : html`<p class="empty">Nothing to check. Questions without a clear answer appear here.</p>`}</div></div>`);
}

function renderHow() {
  const r = about.result;
  fill(main, html`<div class="how"><div><h1>It quotes the contract,<br>or it says no</h1>
    <section><h2>What happens to a question</h2><ol>
      <li><div><b>Search</b><span>The chosen contracts are searched by words and by meaning, and the best passages are ranked again.</span></div></li>
      <li><div><b>Quote</b><span>A small language model drafts the answer. The app replaces the draft with the contract's own words, or drops it.</span></div></li>
      <li><div><b>Check</b><span>Code checks that the quote is complete and holds what the question needs, such as a date. Then the model is asked again whether the quote answers the question.</span></div></li>
      <li><div><b>Show or refuse</b><span>What passes is highlighted on the page. ${about.warns && "If a second model doubts it, it is marked as not sure. "}If clauses come close but none passes, the question goes to a person.</span></div></li></ol></section>
    <section>${r ? html`<h2>${r.n} questions on contracts it was not tuned on</h2><table>
        <tr><td>${r.right}</td><td>answers shown where every quote is a clause that lawyers had marked</td></tr>
        <tr><td>${r.risky}</td><td>answers shown that need a second look</td></tr>
        <tr><td>${r.n - r.shown}</td><td>times it showed no answer instead of guessing</td></tr></table>
        <p class="soft">${r.refusable} of the questions had no answer in the contract. It wrongly answered ${r.false_answers} of them.</p>`
      : html`<h2>Test results</h2><p class="soft">No test result is recorded for the settings in use, so none is shown.</p>`}
      <p class="soft">Everything runs on this computer, so no contract leaves it. The contracts are public ones from CUAD, collected by The Atticus Project.</p></section>
    <section class="limits" id="limits"><h2>Which contracts it works on</h2>
      <p>The ones in its list: ${library.size} public business contracts, in English. A new PDF has to be loaded before you can ask about it. Scanned pages do not work, because they hold no text to quote.</p>
      <p>It has only been tested on contracts like these, so expect more misses on other kinds of documents.</p></section>
    <section class="limits"><h2>Why a pretrained model is fine here</h2>
      <p>The language model${about.model && ` (${about.model})`} is used as it comes. It does not have to know a contract in advance: for each question it gets the passages the search found, and only the contract's own words are shown.</p>
      <p>That is why a new contract needs loading, not training.</p></section></div></div>`);
}

function render(fresh = false) {
  const tab = state.view === "check" || state.view === "how" ? state.view : "ask";
  for (const n of ["ask", "check", "how"]) document.getElementById(`nav-${n}`).setAttribute("aria-current", n === tab ? "page" : "false");
  const count = document.getElementById("count");
  const open = reviews.filter((r) => !r.done).length;
  count.textContent = open;
  count.hidden = !open;
  if (state.view === "check") renderCheck();
  else if (state.view === "how") renderHow();
  else if (state.view === "start") renderStart();
  else if (state.docs.length > 1 && statements().length) renderMany(fresh);
  else renderOne(fresh);
  grow();
}
function grow() {
  const q = document.getElementById("q");
  if (!q) return;
  q.style.height = "auto";
  q.style.height = `${q.scrollHeight}px`;
}

/* ---- moving around: the browser's back button and a reload keep the answer */
const HASH = { check: "#check", how: "#how", start: "#ask" };
function remember(replace) {
  const kept = { ...state, view: state.view === "busy" ? "start" : state.view };
  history[replace ? "replaceState" : "pushState"](kept, "", HASH[state.view] || "#answer");
}
async function open(view, changes = {}) {
  keepQuestion();
  turn += 1;
  Object.assign(state, { view, error: null }, changes);
  if (view === "check") await loadReviews();
  render();
  remember();
}
function keepQuestion() {
  const q = document.getElementById("q");
  if (q) state.q = q.value;
}
async function loadReviews() {
  try {
    reviews = await call("/reviews");
  } catch (error) {
    toast(error.message);
  }
}
async function checkModel() {
  try {
    model = await call("/status");
  } catch {
    model = { state: "unknown", model: "" };
  }
}
const loadPages = (docs) => Promise.all(docs.filter((d) => !details.has(d)).map(async (d) => {
  details.set(d, await call(`/contracts/${encodeURIComponent(d)}`));
}));

async function ask() {
  keepQuestion();
  const question = plain(state.q);
  if (question.length < 3) return document.getElementById("q")?.focus();
  if (!state.docs.length || state.view === "busy") return undefined;
  const mine = ++turn;
  Object.assign(state, { view: "busy", q: question, result: null, error: null, saved: false });
  clearTimeout(slow);
  slow = setTimeout(() => document.getElementById("slow")?.removeAttribute("hidden"), 12000);
  let result = null;
  let error = null;
  try {
    await loadPages(state.docs);
    if (mine !== turn) return undefined;
    render();
    result = await call("/ask", { question, doc_ids: state.docs });
  } catch (problem) {
    error = { kind: problem.kind || "app", message: problem.message };
    if (problem.kind === "LLMError") await checkModel();
  }
  if (mine !== turn) return undefined;
  clearTimeout(slow);
  if (result && model.state !== "ready") await checkModel();
  if (result?.review_id !== null && result) await loadReviews();
  if (mine !== turn) return undefined;
  Object.assign(state, { view: "answer", result, error });
  render(true);
  remember();
  return document.getElementById("q")?.focus({ preventScroll: true });
}
async function read(doc) {
  try {
    await loadPages([doc]);
  } catch (error) {
    return toast(error.message);
  }
  return open("answer", { docs: [doc], q: "", result: null, saved: false });
}
async function decide(button) {
  const item = reviews.find((r) => String(r.id) === button.dataset.id);
  const { decide: decision } = button.dataset;
  try {
    await call(`/reviews/${item.id}`, { decision });
  } catch (error) {
    return toast(error.message);
  }
  if (decision === "dismissed") reviews = reviews.filter((r) => r !== item);
  else item.done = SAVED[decision];
  return render();
}
async function copy(k) {
  const s = statements()[k];
  const c = info(s.doc_id);
  try {
    await navigator.clipboard.writeText(`"${plain(s.text)}" (${c.company}, ${c.kind.toLowerCase()}, page ${s.evidence[0].page_start}${s.unsure ? ", not sure that it answers the question" : ""})`);
    toast("Copied with contract name and page.");
  } catch {
    toast("The browser did not allow copying.");
  }
}
function showNext(from, next) {
  for (const [k, hidden] of [[from, true], [next, false]]) {
    main.querySelector(`[data-flag="${k}"]`).hidden = hidden;
    const pointer = main.querySelector(`[data-target="${k}"]`);
    if (pointer) pointer.hidden = hidden;
  }
  main.querySelector(`[data-flag="${next}"] [data-next]`).focus();
  point(Number(next));
}
function toggle(doc) {
  keepQuestion();
  if (state.docs.includes(doc)) state.docs = state.docs.filter((d) => d !== doc);
  else if (state.docs.length < MAX_CONTRACTS) state.docs = [...state.docs, doc];
  else return toast(`You can compare up to ${MAX_CONTRACTS} contracts.`);
  const search = main.querySelector(".search").value;
  const { scrollTop } = main.querySelector(".drawer");
  render();
  main.querySelector(".search").value = search;
  filter(search);
  main.querySelector(".drawer").scrollTop = scrollTop;
  return main.querySelector(`[data-doc="${doc}"]`).focus({ preventScroll: true });
}
function filter(text) {
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  for (const row of main.querySelectorAll(".contracts li")) {
    const name = row.textContent.toLowerCase();
    row.hidden = !words.every((w) => name.includes(w));
  }
}

const actions = {
  go: (b) => open(b.dataset.go),
  ask: () => ask(),
  doc: (b) => toggle(b.dataset.doc),
  show: (b) => point(Number(b.dataset.show)),
  next: (b) => showNext(b.dataset.from, b.dataset.next),
  copy: (b) => copy(b.dataset.copy),
  only: (b) => { keepQuestion(); state.docs = [b.dataset.only]; return ask(); },
  open: (b) => read(b.dataset.open),
  again: (b) => { // the saved answer, or a new one if the settings have changed since
    const r = reviews.find((x) => String(x.id) === b.dataset.again);
    Object.assign(state, { docs: r.doc_ids.filter((d) => library.has(d)), q: r.question });
    return ask();
  },
  read: () => main.querySelector(".pane").focus(),
  decide: (b) => decide(b),
  recheck: async () => { keepQuestion(); await checkModel(); render(); },
  why: async () => { await open("how"); document.getElementById("limits").scrollIntoView({ block: "center" }); },
  example: (b) => {
    const [q, names] = EXAMPLES[Number(b.dataset.example)];
    const docs = idsOf(names);
    if (!docs.every(Boolean)) return open("start");
    const box = document.getElementById("q");
    if (box) box.value = q;
    Object.assign(state, { docs, q });
    return ask();
  },
};
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  const name = b && Object.keys(actions).find((a) => a in b.dataset);
  if (name) actions[name](b);
});
document.addEventListener("input", (e) => {
  if (e.target.id === "q") grow();
  if (e.target.classList.contains("search")) filter(e.target.value);
});
document.addEventListener("keydown", (e) => {
  if (e.target.id === "q" && e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    ask();
  }
});
async function restore(kept) {
  turn += 1;
  Object.assign(state, kept, { docs: kept.docs.filter((d) => library.has(d)) });
  if (state.view === "answer" && !state.docs.length) state.view = "start";
  await Promise.all([state.view === "check" ? loadReviews() : null, state.view === "answer" ? loadPages(state.docs) : null]);
  render();
}
addEventListener("popstate", (e) => { if (e.state) restore(e.state).catch((error) => toast(error.message)); });
let resized = 0;
addEventListener("resize", () => {
  clearTimeout(resized);
  resized = setTimeout(() => {
    if (state.view === "answer") { keepQuestion(); render(); }
    splash?.measure();
  }, 150);
});

/* ---- start */
let splash = null;
async function showExample() {
  if (!example) return Object.assign(state, { view: "start", docs: [], q: "", result: null });
  await loadPages(example.doc_ids);
  return Object.assign(state, {
    view: "answer", docs: example.doc_ids, q: example.reply.question, result: example.reply, error: null, saved: true,
  });
}
async function playOpening(replace = !history.state) {
  turn += 1;
  await showExample();
  render();
  splash.open();
  remember(replace);
}
async function start() {
  const optional = (path) => call(path).catch(() => null);
  const [contracts, saved, letters, facts] = await Promise.all([
    call("/contracts"), optional("/ui/example.json"), optional("/ui/letters.json"), optional("/about"), loadReviews(),
    ...["400 16px", "500 24px", "700 16px"].map((f) => document.fonts.load(`${f} "Schibsted Grotesk"`)),
    ...["400 20px", "500 20px"].map((f) => document.fonts.load(`${f} "STIX Two Text"`, "§")),
  ]);
  // Not awaited: the page must not wait for the language model.
  checkModel().then(() => {
    if (WARNINGS.includes(model.state) && (state.view === "start" || state.view === "answer")) { keepQuestion(); render(); }
  });
  for (const c of contracts) library.set(c.doc_id, c);
  if (facts) about = facts;
  if (saved?.doc_ids.every((d) => library.has(d))) example = saved;
  if (letters) splash = createSplash(document.getElementById("splash"), letters);
  document.querySelector(".brand").addEventListener("click", () => (splash ? playOpening() : open("start")));
  const view = Object.keys(HASH).find((v) => HASH[v] === location.hash);
  // A reload of the first screen plays the opening again; anywhere else it keeps your place.
  const first = splash && history.state?.view === "answer" && history.state.saved;
  if (history.state?.view && !first) return restore(history.state);
  if (!first && (view || !splash)) {
    state.view = view || "start";
    render();
    return remember(true);
  }
  return playOpening(true);
}
start().catch((error) => {
  fill(main, html`<div class="queue"><div><h1>Redletter could not start</h1><p class="intro">${error.message} Check the window in which you started the app, then reload this page.</p></div></div>`);
});
