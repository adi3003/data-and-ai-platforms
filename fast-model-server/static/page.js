const busy = (on) => document.querySelectorAll("button").forEach((b) => b.disabled = on);

async function classify(file) {
  setStatus("Looking at the photo... The first time, the model is downloaded.", "busy");
  busy(true);
  $("best").replaceChildren();
  $("photo").src = URL.createObjectURL(file);
  $("photo").hidden = false;
  try {
    const form = new FormData();
    form.append("file", file);
    const result = await (await callApi("/api/classify", { method: "POST", body: form })).json();
    setStatus(`Answer after ${result.ms} ms`);
    result.best.forEach(({ label, score }) => {
      const line = document.createElement("div"), bar = document.createElement("div"), fill = document.createElement("i");
      const name = document.createElement("span"), value = document.createElement("span");
      name.textContent = label;
      value.textContent = (score * 100).toFixed(1) + "%";
      line.className = "line";
      line.append(name, value);
      bar.className = "bar";
      fill.style.width = score * 100 + "%";
      bar.append(fill);
      $("best").append(line, bar);
    });
  } catch (error) { setStatus(error.message, "error"); }
  busy(false);
}

const ROWS = { per_second: "photos per second", middle_ms: "middle waiting time (ms)", slowest_5_percent_ms: "slowest 5% wait longer than (ms)", average_batch: "photos in one batch", refused: "refused, server was full" };

async function compare() {
  busy(true);
  $("table").hidden = true;
  const results = {};
  try {
    for (const mode of ["single", "batch"]) {
      setStatus(`Measuring: ${mode === "single" ? "one by one" : "in batches"}...`, "busy");
      const body = JSON.stringify({ mode, clients: +$("clients").value, requests: +$("requests").value });
      results[mode] = await (await callApi("/api/load-test", { method: "POST", headers: { "Content-Type": "application/json" }, body })).json();
    }
    $("rows").replaceChildren(...Object.entries(ROWS).map(([key, title]) => {
      const row = document.createElement("tr");
      [title, results.single[key], results.batch[key]].forEach((text, i) => { const cell = document.createElement("td"); cell.textContent = text; if (i) cell.className = "num"; row.append(cell); });
      return row;
    }));
    $("table").hidden = false;
    const factor = results.batch.per_second / results.single.per_second, where = results.batch.device === "cuda" ? "graphics card" : "processor";
    $("answer").textContent = factor > 1.1 ? `Batches are ${factor.toFixed(1)} times faster here (${where}).`
      : `Batches do not help much here (${where}). They help when many visitors come at once, and most on a graphics card.`;
    setStatus("");
  } catch (error) { setStatus(error.message, "error"); $("answer").textContent = ""; }
  busy(false);
}

setupDrop("drop", classify);
document.querySelectorAll("[data-sample]").forEach((button) => button.addEventListener("click", async () => classify(await loadSample(button.dataset.sample))));
$("compare").addEventListener("click", compare);
