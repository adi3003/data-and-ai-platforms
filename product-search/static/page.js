let photo = null, simple = true, last = 0;

const EXAMPLES = ["red mug", "blue lamp", "something to sit on", "a drink for the way", "black hat"];

function el(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function choosePhoto(file) {
  photo = file;
  $("photo").hidden = !file;
  $("drop-text").hidden = !!file;
  if (file) $("photo").src = URL.createObjectURL(file);
  search();
}

async function search() {
  const mine = ++last, form = new FormData(), text = $("text").value.trim();
  form.append("text", text);
  form.append("photo_weight", $("weight").value);
  form.append("kind", $("kind").value);
  if ($("price").value) form.append("max_price", $("price").value);
  if (photo) form.append("file", photo);
  $("mix").hidden = !(photo && text);
  setStatus("Searching...", "busy");
  try {
    const result = await (await callApi("/api/search", { method: "POST", body: form })).json();
    if (mine !== last) return;   // a newer search has started
    setStatus(photo || text ? `${result.products.length} best matches in ${result.ms} ms` : "");
    $("products").replaceChildren(...result.products.map(card));
    if (!result.products.length) $("products").append(el("p", "Nothing fits to these filters.", "soft"));
  } catch (error) { if (mine === last) setStatus(error.message, "error"); }
}

function card(product) {
  const box = el("article"), image = el("img"), text = el("div"), like = el("button", "More like this", "quiet");
  image.src = `/api/products/${product.id}/photo`;
  image.alt = product.name;
  image.loading = "lazy";
  like.addEventListener("click", async () => {
    choosePhoto(new File([await (await callApi(image.src)).blob()], "product.jpg", { type: "image/jpeg" }));
    $("ask").scrollIntoView({ behavior: "smooth" });
  });
  text.append(el("b", product.name), el("span", product.price === null ? "" : `₹${product.price.toLocaleString("en")}`, "soft"), el("br"), like);
  box.append(image, text);
  return box;
}

async function showState() {
  const state = await (await callApi("/api/health")).json(), kind = $("kind").value;
  simple = state.mode === "simple";
  $("about").textContent = simple ? `${state.products} products. The simple search compares colours, rough shapes and the words in the names. CLIP also understands what is in a picture, for example "something to sit on".`
    : `${state.products} products. CLIP is switched on: it understands pictures and words together.`;
  $("switch").textContent = simple ? "Switch CLIP on (downloads about 600 MB once)" : "Go back to the simple search";
  $("kind").replaceChildren(...["", ...state.kinds].map((name) => { const option = el("option", name || "all"); option.value = name; return option; }));
  $("kind").value = state.kinds.includes(kind) ? kind : "";
}

async function work(text, url, options) {
  document.querySelectorAll("button").forEach((b) => b.disabled = true);
  setStatus(text, "busy");
  let failed = "";
  try { await callApi(url, options); await showState(); } catch (error) { failed = error.message; }
  document.querySelectorAll("button").forEach((b) => b.disabled = false);
  await search();
  if (failed) setStatus(failed, "error");
}

$("form").addEventListener("submit", (event) => { event.preventDefault(); search(); });
["kind", "price", "weight"].forEach((id) => $(id).addEventListener("change", search));
$("clear").addEventListener("click", () => { $("text").value = $("price").value = $("kind").value = ""; choosePhoto(null); });
$("switch").addEventListener("click", () => work("Loading. The first time this takes some minutes.", `/api/search-with/${simple ? "clip" : "simple"}`, { method: "POST" }));
$("own").addEventListener("change", () => {
  const form = new FormData();
  [...$("own").files].forEach((file) => form.append("files", file));
  $("own").value = "";
  if (form.has("files")) work("Adding the photos...", "/api/products", { method: "POST", body: form });
});
$("examples").append(...EXAMPLES.map((text) => { const button = el("button", text, "quiet"); button.addEventListener("click", () => { $("text").value = text; search(); }); return button; }));
setupDrop("drop", choosePhoto);
showState().then(search);
