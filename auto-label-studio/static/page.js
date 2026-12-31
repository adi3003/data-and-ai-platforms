let picture = null, photo = null, chosen = -1, start = null, end = null, lastName = "";
const canvas = $("canvas"), brush = canvas.getContext("2d");
const json = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

function el(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

// The same name always gets the same colour.
function colour(name) {
  let sum = 0;
  for (const letter of name) sum = (sum * 31 + letter.codePointAt(0)) % 360;
  return `hsl(${sum} 85% 45%)`;
}

async function showList() {
  const list = await (await callApi("/api/pictures")).json();
  $("pictures").replaceChildren(...list.map((item) => {
    const button = el("button", "", item.id === picture?.id ? "open" : ""), image = el("img");
    image.src = `/api/pictures/${item.id}/image`;
    image.alt = item.name;
    image.loading = "lazy";
    const note = { new: "not labelled yet", checked: "checked" }[item.status] || (item.labels.length ? `${Math.round((1 - item.doubt) * 100)}% sure or more` : "nothing found");
    button.append(image, el("span", note));
    button.addEventListener("click", () => open(item.id));
    return button;
  }));
  $("export").hidden = !list.length;
  $("names").replaceChildren(...[...new Set(list.flatMap((item) => item.labels))].sort().map((name) => { const option = el("option"); option.value = name; return option; }));
  return list;
}

async function open(id) {
  picture = await (await callApi("/api/pictures/" + id)).json();
  photo = new Image();
  photo.src = `/api/pictures/${id}/image`;
  await photo.decode();
  chosen = -1;
  canvas.width = picture.width;
  canvas.height = picture.height;
  $("name").textContent = picture.name;
  $("empty").hidden = true;
  $("work").hidden = false;
  draw();
  drawList();
  showList();
}

function draw() {
  const thick = Math.max(2, picture.width / 400);
  brush.drawImage(photo, 0, 0);
  picture.objects.forEach((item, i) => {
    brush.beginPath();
    item.outline.forEach(([x, y]) => brush.lineTo(x, y));
    brush.closePath();
    brush.strokeStyle = brush.fillStyle = colour(item.label);
    brush.globalAlpha = i === chosen ? 0.55 : 0.25;
    brush.fill();
    brush.globalAlpha = 1;
    brush.lineWidth = i === chosen ? thick * 2 : thick;
    brush.stroke();
  });
  if (start && end) {
    brush.strokeStyle = "#fff";
    brush.lineWidth = thick;
    brush.setLineDash([thick * 4, thick * 3]);
    brush.strokeRect(start[0], start[1], end[0] - start[0], end[1] - start[1]);
    brush.setLineDash([]);
  }
}

function drawList() {
  $("objects").replaceChildren(...picture.objects.map((item, i) => {
    const row = el("div", "", i === chosen ? "open" : ""), name = el("input"), remove = el("button", "Delete", "quiet");
    row.style.borderColor = colour(item.label);
    name.type = "text";
    name.value = item.label;
    name.maxLength = 40;
    name.setAttribute("list", "names");
    name.setAttribute("aria-label", "Name of the object");
    name.addEventListener("focus", () => { chosen = i; draw(); });
    name.addEventListener("change", () => { item.label = lastName = name.value.trim(); row.style.borderColor = colour(item.label); draw(); });
    remove.addEventListener("click", () => deleteObject(i));
    row.append(name, el("span", item.score === null ? "by you" : Math.round(item.score * 100) + "% sure", "soft"), remove);
    return row;
  }));
  if (!picture.objects.length) $("objects").append(el("p", "No objects. If this is right, the photo still helps: the model learns what is not an object.", "soft"));
}

function deleteObject(i) {
  picture.objects.splice(i, 1);
  chosen = -1;
  draw();
  drawList();
}

// ---------- Mouse and finger on the photo ----------

function place(event) {
  const frame = canvas.getBoundingClientRect();
  return [(event.clientX - frame.left) * canvas.width / frame.width, (event.clientY - frame.top) * canvas.height / frame.height];
}

canvas.addEventListener("pointerdown", (event) => { start = end = place(event); canvas.setPointerCapture(event.pointerId); });
canvas.addEventListener("pointermove", (event) => { if (start) { end = place(event); draw(); } });
canvas.addEventListener("pointercancel", () => { start = end = null; draw(); });
canvas.addEventListener("pointerup", async (event) => {
  if (!start) return;
  const [x1, y1] = start, [x2, y2] = place(event), small = picture.width / 100;
  start = end = null;
  if (Math.abs(x2 - x1) > small && Math.abs(y2 - y1) > small) { await addObject([x1, y1, x2, y2]); return; }
  // A click: choose the smallest object under the finger.
  const area = ({ box }) => (box[2] - box[0]) * (box[3] - box[1]);
  const hits = picture.objects.filter(({ box }) => x1 >= box[0] && x1 <= box[2] && y1 >= box[1] && y1 <= box[3]).sort((a, b) => area(a) - area(b));
  chosen = picture.objects.indexOf(hits[0]);
  draw();
  drawList();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Delete" && chosen >= 0 && event.target.tagName !== "INPUT") deleteObject(chosen);
});

async function addObject(box) {
  const target = picture;
  setStatus("Looking for the outline...", "busy");
  try {
    const found = await (await callApi(`/api/pictures/${target.id}/outline`, json("POST", { box }))).json();
    target.objects.push({ label: lastName || "object", score: null, ...found });
    setStatus("Give the new object a name.");
    if (picture !== target) return;
    chosen = target.objects.length - 1;
    drawList();
    $("objects").lastElementChild.querySelector("input").select();
  } catch (error) { setStatus(error.message, "error"); }
  draw();
}

// ---------- Buttons ----------

async function labelAll(ids) {
  const classes = $("wanted").value.split(",");
  for (const [i, id] of ids.entries()) {
    setStatus(`Labelling photo ${i + 1} of ${ids.length}. The first time, the models are downloaded.`, "busy");
    await callApi(`/api/pictures/${id}/label`, json("POST", { classes }));
    await showList();
  }
  setStatus("");
}

async function add(url, options) {
  setStatus("Loading the photos...", "busy");
  $("samples").disabled = true;
  try {
    const { ids } = await (await callApi(url, options)).json();
    await labelAll(ids);
    if (!picture) { const list = await showList(); await open(list[0].id); }
  } catch (error) { setStatus(error.message, "error"); showList(); }
  $("samples").disabled = false;
}

function upload(files) {
  const form = new FormData();
  [...files].forEach((file) => form.append("files", file));
  if (files.length) add("/api/pictures", { method: "POST", body: form });
}

async function next() {
  const waiting = (await showList()).filter((item) => item.status !== "checked");
  if (waiting.length) await open(waiting[0].id);
  else { picture = null; $("work").hidden = true; $("empty").hidden = false; $("empty").textContent = "All photos are checked. Get your data set on the left."; showList(); }
}

$("save").addEventListener("click", async () => {
  try {
    await callApi("/api/pictures/" + picture.id, json("PUT", { objects: picture.objects }));
    setStatus("Saved.");
    await next();
  } catch (error) { setStatus(error.message, "error"); }
});
$("remove").addEventListener("click", async () => {
  if (!confirm("Remove this photo and its labels?")) return;
  try { await callApi("/api/pictures/" + picture.id, { method: "DELETE" }); await next(); } catch (error) { setStatus(error.message, "error"); }
});
async function getZip(everything) {
  try { download("data-set.zip", await (await callApi(`/api/export?shape=${$("shape").value}&everything=${everything}`)).blob()); setStatus(""); } catch (error) { setStatus(error.message, "error"); }
}
$("checked").addEventListener("click", () => getZip(false));
$("everything").addEventListener("click", () => getZip(true));
$("samples").addEventListener("click", () => add("/api/samples", { method: "POST" }));
$("files").addEventListener("change", () => { upload($("files").files); $("files").value = ""; });
["dragenter", "dragover"].forEach((name) => $("drop").addEventListener(name, (event) => { event.preventDefault(); $("drop").classList.add("over"); }));
["dragleave", "drop"].forEach((name) => $("drop").addEventListener(name, (event) => { event.preventDefault(); $("drop").classList.remove("over"); }));
$("drop").addEventListener("drop", (event) => upload(event.dataTransfer.files));
showList();
