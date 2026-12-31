let overview = null, card = null;
const percent = (value) => Math.round(value * 100) + "%";

function el(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function list(texts) {
  const box = el("ul");
  box.append(...texts.map((text) => el("li", text)));
  return box;
}

async function showAlerts() {
  const perDay = $("budget").value;
  setStatus(overview ? "" : "Making the payments and training the model. This takes some seconds.", "busy");
  try {
    overview ??= await (await callApi("/api/overview")).json();
    const result = await (await callApi(`/api/alerts?per_day=${perDay}&limit=50`)).json();
    const simple = overview.largest_amounts.find((row) => row.per_day === +perDay);
    setStatus("");
    $("stats").replaceChildren(...[[`${result.caught} of ${result.frauds}`, "frauds found"], [percent(result.money_share), "of the stolen money"], [percent(result.alarms_right), "of the checks are right"],
      [`${simple.caught} of ${simple.frauds}`, "found without a model, by checking the largest amounts"]].map(([value, name]) => { const box = el("div"); box.append(el("b", value), el("span", name)); return box; }));
    $("data").textContent = `Tested on ${overview.tested.toLocaleString("en")} payments of day ${overview.first_test_day} to ${overview.last_test_day}. The model has learned only from earlier days.`;
    $("alerts").replaceChildren(...result.alerts.map((alert) => {
      const row = el("tr"), why = el("td"), truth = el("td");
      why.append(list(alert.reasons));
      truth.append(el("span", alert.fraud ? "fraud" : "was fine", alert.fraud ? "tag bad" : "tag"));
      row.append(el("td", alert.when), el("td", alert.card), el("td", alert.amount.toLocaleString("en", { maximumFractionDigits: 0 }), "num"), el("td", `${alert.shop}, ${alert.country}${alert.online ? ", online" : ""}`), why, truth);
      return row;
    }));
  } catch (error) { setStatus(error.message, "error"); }
}

async function showCard() {
  try {
    card = await (await callApi("/api/cards/" + $("card").value)).json();
    $("history").textContent = `Card ${card.card} has ${card.payments} payments. Its usual amount is ${card.usual_amount.toLocaleString("en")}, mostly for ${card.shop} in ${card.country}.`;
  } catch (error) { card = null; $("history").textContent = error.message; }
}

async function check() {
  const body = { card: +$("card").value, amount: +$("amount").value, shop: $("shop").value, country: $("country").value, online: $("online").checked, hour: +$("hour").value, before: +$("before").value };
  try {
    const result = await (await callApi("/api/score", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
    $("verdict").textContent = result.check ? "The team should look at this payment." : "This payment looks fine.";
    $("rank").textContent = `It is more suspicious than ${(result.more_suspicious_than * 100).toFixed(1)}% of all test payments.`;
    $("why").replaceChildren(...(result.check ? result.reasons : []).map((text) => el("li", text)));
  } catch (error) { $("verdict").textContent = error.message; $("rank").textContent = ""; $("why").replaceChildren(); }
}

function fill(values) {
  Object.entries(values).forEach(([id, value]) => { $(id).value = value; });
  check();
}

$("form").addEventListener("submit", (event) => { event.preventDefault(); check(); });
$("card").addEventListener("change", showCard);
$("budget").addEventListener("change", showAlerts);
$("honest").addEventListener("click", () => { $("online").checked = false; if (card) fill({ amount: card.usual_amount, shop: card.shop, country: card.country, hour: 15, before: 0 }); });
$("thief").addEventListener("click", () => {
  $("online").checked = true;
  if (card) fill({ amount: Math.round(card.usual_amount * 9), shop: "electronics", country: overview.countries.findLast((name) => name !== card.country), hour: 3, before: 3 });
});
showAlerts().then(async () => {
  if (!overview) return;
  $("shop").replaceChildren(...overview.shops.map((name) => el("option", name)));
  $("country").replaceChildren(...overview.countries.map((name) => el("option", name)));
  await showCard();
});
