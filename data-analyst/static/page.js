let table = null, demo = true;
const show = (value) => typeof value === "number" ? value.toLocaleString("en", { maximumFractionDigits: 6 }) : value === null ? "" : String(value);
const words = (name) => name.replaceAll("_", " ");

function el(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function svg(tag, attributes, text = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
  node.textContent = text;
  return node;
}

function drawTable(names, rows) {
  const result = el("table"), head = el("tr"), numeric = names.map((_, i) => rows.some((row) => typeof row[i] === "number"));
  head.append(...names.map((name, i) => el("th", name, numeric[i] ? "num" : "")));
  result.append(head, ...rows.map((row) => { const line = el("tr"); line.append(...row.map((value, i) => el("td", show(value), numeric[i] ? "num" : ""))); return line; }));
  return result;
}

// ---------- Charts: one colour, because there is always one series ----------

const label = (row, columns) => columns.map((i) => show(row[i])).join(", ");

function drawBars({ rows, chart }) {
  const box = el("div", "", "bars"), most = Math.max(...rows.map((row) => Math.abs(row[chart.y] ?? 0))) || 1;
  rows.forEach((row) => {
    const line = el("div"), bar = el("i");
    bar.style.width = Math.abs(row[chart.y] ?? 0) / most * 75 + "%";
    line.append(bar, el("b", row[chart.y] === null ? "no value" : show(row[chart.y])));
    box.append(el("span", label(row, chart.x)), line);
  });
  return box;
}

// Round numbers for an axis: steps of 1, 2 or 5 times a power of ten.
function ticks(low, high) {
  if (low === high) { low -= 1; high += 1; }
  const rough = (high - low) / 5, power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((n) => n * power).find((n) => n >= rough);
  const result = [];
  for (let i = Math.floor(low / step); i <= Math.ceil(high / step); i++) result.push(+(i * step).toPrecision(12));
  return result;
}

function drawPlot({ columns, rows, chart }) {
  const line = chart.kind === "line", x = chart.x[0], y = chart.y;
  const known = rows.filter((row) => row[y] !== null && (line || row[x] !== null));
  const W = 720, H = 320, left = 60, right = 16, top = 26, bottom = 44;
  const box = el("div", "", "chart"), picture = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${words(columns[y])} by ${words(columns[x])}` });
  const values = known.map((row) => row[y]), ys = ticks(Math.min(...values, line ? 0 : Infinity), Math.max(...values));
  const toY = (value) => H - bottom - (value - ys[0]) / (ys.at(-1) - ys[0]) * (H - top - bottom);
  ys.forEach((value) => picture.append(svg("line", { x1: left, x2: W - right, y1: toY(value), y2: toY(value), class: "grid-line" }), svg("text", { x: left - 8, y: toY(value) + 4, "text-anchor": "end" }, show(value))));
  let toX;
  if (line) {   // equal steps, about 8 names on the axis
    toX = (row, i) => left + (known.length < 2 ? 0.5 : i / (known.length - 1)) * (W - left - right - 20) + 10;
    const every = Math.ceil(known.length / 8);
    known.forEach((row, i) => { if (i % every === 0) picture.append(svg("text", { x: toX(row, i), y: H - bottom + 18, "text-anchor": "middle" }, String(row[x]))); });
    picture.append(svg("polyline", { class: "curve", points: known.map((row, i) => `${toX(row, i)},${toY(row[y])}`).join(" ") }));
  } else {
    const xs = ticks(Math.min(...known.map((row) => row[x])), Math.max(...known.map((row) => row[x])));
    const place = (value) => left + (value - xs[0]) / (xs.at(-1) - xs[0]) * (W - left - right);
    toX = (row) => place(row[x]);
    xs.forEach((value) => picture.append(svg("text", { x: place(value), y: H - bottom + 18, "text-anchor": "middle" }, show(value))));
  }
  if (!line || known.length <= 40) known.forEach((row, i) => picture.append(svg("circle", { cx: toX(row, i), cy: toY(row[y]), r: 4.5 })));
  picture.append(svg("text", { x: left, y: 14 }, words(columns[y])), svg("text", { x: W - right, y: H - 6, "text-anchor": "end" }, words(columns[x])));

  // The nearest point shows its values.
  const guide = svg("line", { y1: top, y2: H - bottom, class: "guide", visibility: "hidden" }), tip = el("div", "", "tip");
  tip.hidden = true;
  if (line) picture.append(guide);
  picture.addEventListener("pointermove", (event) => {
    const frame = picture.getBoundingClientRect(), mx = (event.clientX - frame.left) * W / frame.width, my = (event.clientY - frame.top) * H / frame.height;
    let best = 0, distance = Infinity;
    known.forEach((row, i) => { const d = Math.hypot(toX(row, i) - mx, line ? 0 : toY(row[y]) - my); if (d < distance) { distance = d; best = i; } });
    const row = known[best], px = toX(row, best);
    tip.hidden = !line && distance > 30;
    tip.textContent = line ? `${row[x]}: ${show(row[y])}` : `${words(columns[x])} ${show(row[x])}, ${words(columns[y])} ${show(row[y])}`;
    tip.style.left = Math.min(Math.max(px / W * 100, 15), 85) + "%";
    tip.style.top = toY(row[y]) / H * 100 + "%";
    guide.setAttribute("x1", px); guide.setAttribute("x2", px); guide.setAttribute("visibility", "visible");
  });
  picture.addEventListener("pointerleave", () => { tip.hidden = true; guide.setAttribute("visibility", "hidden"); });
  box.append(picture, tip);
  return box;
}

// ---------- Questions ----------

function more(title, node, open = false) {
  const box = el("details"), wrap = el("div", "", "scroll");
  wrap.append(node);
  box.open = open;
  box.append(el("summary", title), wrap);
  return box;
}

function drawAnswer(result) {
  const box = el("div", "", "answer"), kind = result.chart.kind;
  box.append(el("h2", result.question), el("p", result.text, "text"), el("p", `${result.seconds} s. Text by ${result.text_by}.`, "soft"));
  if (kind === "number") box.append(el("div", show(result.rows[0][0]) || "no value", "big"));
  if (kind === "bars") box.append(drawBars(result));
  if (kind === "line" || kind === "points") box.append(drawPlot(result));
  if (result.rows.length && kind !== "number") box.append(more(`Table, ${result.rows.length} rows${result.cut ? " (there are more)" : ""}`, drawTable(result.columns, result.rows), kind === "table"));
  box.append(more("SQL", el("pre", result.sql)));
  return box;
}

async function ask(question) {
  if (!question.trim()) return;
  document.querySelectorAll("button").forEach((b) => b.disabled = true);
  setStatus("Looking into the table...", "busy");
  try {
    const result = await (await callApi("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ table: table.id, question }) })).json();
    setStatus("");
    $("answers").prepend(drawAnswer(result));
  } catch (error) { setStatus(error.message, "error"); }
  document.querySelectorAll("button").forEach((b) => b.disabled = false);
}

async function load(file) {
  setStatus("Reading the file...", "busy");
  try {
    const form = new FormData();
    form.append("file", file);
    table = await (await callApi("/api/table", { method: "POST", body: form })).json();
    setStatus("");
    $("title").textContent = `${table.name}: ${table.rows.toLocaleString("en")} rows, ${table.columns.length} columns`;
    $("columns").replaceChildren(drawTable(["column", "kind", "missing", "values"], table.columns.map((c) => [c.name, c.kind, c.missing, c.examples ? c.examples.join(", ") : `${show(c.from)} to ${show(c.to)}`])));
    $("preview").replaceChildren(drawTable(table.columns.map((c) => c.name), table.preview));
    $("suggestions").replaceChildren(...table.suggestions.map((text) => { const button = el("button", text, "quiet"); button.type = "button"; button.addEventListener("click", () => ask(text)); return button; }));
    $("answers").replaceChildren();
    $("work").hidden = false;
  } catch (error) { setStatus(error.message, "error"); }
}

$("form").addEventListener("submit", (event) => { event.preventDefault(); ask($("question").value); });
setupDrop("drop", load);
document.querySelectorAll("[data-sample]").forEach((button) => button.addEventListener("click", async () => load(await loadSample(button.dataset.sample))));
callApi("/api/health").then((r) => r.json()).then((info) => {
  demo = info.mode !== "llm";
  $("mode").textContent = demo ? "Demo mode: only the suggested questions, no language model" : `Language model: ${info.model}`;
  $("form").hidden = demo;
});
