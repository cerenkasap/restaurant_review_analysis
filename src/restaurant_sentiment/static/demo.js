const $ = (selector, root = document) => root.querySelector(selector);
const MODEL = "Sentence embeddings";
const BASELINE = "Word counts";
const EXAMPLES = [
  "The food was good.",
  "The food was not good.",
  "The staff were friendly.",
  "The staff were not friendly.",
  "The food was good, but the staff were rude.",
];

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function predict(text) {
  const response = await fetch("/predict", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!response.ok) throw new Error(response.status);
  return response.json();
}

const percent = (share) => `${Math.round(share * 100)}%`;
const tone = (sentiment) => (sentiment === "positive" ? "var(--pos)" : "var(--neg)");
const label = (sentiment) => (sentiment === "positive" ? "Positive" : "Negative");
const certainty = (answer) => Math.max(answer.probability, 1 - answer.probability);

function mark(sentiment) {
  const dot = make("span", "dot", sentiment === "positive" ? "+" : "−");
  dot.style.setProperty("--tone", tone(sentiment));
  dot.setAttribute("aria-hidden", "true");
  return dot;
}

function track(share, fill) {
  const outer = make("span", "track");
  const inner = make("span", "fill");
  inner.style.width = percent(share);
  inner.style.setProperty("--fill", fill);
  outer.append(inner);
  return outer;
}

function wordTile(word, scale) {
  const tile = make("span", "w", word.word);
  if (word.push) {
    const direction = word.push > 0 ? "positive" : "negative";
    tile.style.setProperty("--tint", `${Math.round((Math.abs(word.push) / scale) * 65)}%`);
    tile.style.setProperty("--tone", tone(direction));
    tile.title = `Pushes towards ${direction}`;
  }
  return tile;
}

function note(answer) {
  if (/\b(won|can|couldn|wouldn)['’]t (be (disappointed|sorry)|beat|go wrong|regret|ask for)/i.test(answer.text)) {
    return answer.sentiment === "positive"
      ? "Praise phrased with a negative is a common mistake for it. This time it got it right."
      : "This is praise, so the answer is wrong. Praise phrased with a negative is a common mistake for it.";
  }
  if (certainty(answer) < 0.65) return "This one is close. The model only knows positive and negative, not “mixed”.";
  return "Stronger colors show words that change the answer more.";
}

function showAnswer(answer) {
  const card = $("#answer");
  $(".verdict", card).replaceChildren(
    mark(answer.sentiment), make("span", "", label(answer.sentiment)),
    make("small", "", `${percent(certainty(answer))} sure`),
  );
  $(".meter i", card).style.left = `${3 + answer.probability * 94}%`;
  $(".meter", card).setAttribute("aria-label", `Chance of positive: ${percent(answer.probability)}`);
  const scale = Math.max(1, ...answer.words.map((w) => Math.abs(w.push)));
  $(".words", card).replaceChildren(...answer.words.map((w) => wordTile(w, scale)));
  $(".note", card).textContent = note(answer);
}

let latest = 0;
async function run(text) {
  const id = ++latest;
  $("#status").textContent = "Reading…";
  for (const chip of $("#chips").children) chip.setAttribute("aria-pressed", chip.textContent === text);
  const start = performance.now();
  try {
    const answer = await predict(text);
    if (id !== latest) return; // a newer review was sent meanwhile
    showAnswer(answer);
    const seconds = Math.max(0.1, (performance.now() - start) / 1000);
    $("#status").textContent = `Answered in ${seconds.toFixed(1)} seconds.`;
  } catch {
    if (id === latest) $("#status").textContent = "The demo did not answer. Please try again in a moment.";
  }
}

async function showExamples() {
  for (const text of EXAMPLES) {
    const answer = await predict(text);
    const row = make("tr");
    const head = make("th", "", text);
    head.scope = "row";
    const verdict = make("td");
    const badge = make("span", "answer");
    badge.append(mark(answer.sentiment), label(answer.sentiment));
    verdict.append(badge);
    const sure = make("td");
    const meter = make("span", "sure");
    meter.append(track(certainty(answer), tone(answer.sentiment)), percent(certainty(answer)));
    sure.append(meter);
    row.append(head, verdict, sure);
    $("#examples").append(row);
  }
}

function resultCard(title, bars) {
  const card = make("div", "result");
  card.append(make("h3", "", title));
  for (const [name, value, fill] of bars) {
    const bar = make("div", "bar");
    bar.append(make("span", "", name), track(value, fill), make("b", "", percent(value)));
    card.append(bar);
  }
  return card;
}

async function showResults() {
  const { version, metrics } = await (await fetch("/health")).json();
  const [model, baseline] = [metrics.recipes[MODEL], metrics.recipes[BASELINE]];
  const always = metrics.majority_accuracy_with_negation;
  const [grey, blue, purple] = ["var(--muted)", "var(--blue)", "var(--purple)"];
  $("#protocol").textContent = `Share of correct answers on ${metrics.reviews} short reviews, using ${metrics.protocol}.`;
  $("#results").append(
    resultCard("All reviews", [
      ["This model", model.accuracy, purple],
      ["Counting words", baseline.accuracy, blue],
      ["Always “negative”", 1 - metrics.positive / metrics.reviews, grey],
    ]),
    resultCard(`The ${metrics.with_negation} reviews with words like “not”`, [
      ["This model", model.accuracy_with_negation, purple],
      ["Counting words", baseline.accuracy_with_negation, blue],
      ["Always “negative”", always, grey],
    ]),
  );
  $("#caveat").textContent =
    `Most reviews with words like “not” are negative, so always answering “negative” already gets ${percent(always)} there. ` +
    "That is the hardest group, and the next thing to improve.";
  $("#step-train").textContent = `Fit the model on ${metrics.reviews} labelled reviews`;
  if (version !== "local") $("#step-release").textContent = `Publish a numbered model and Docker image. Live now: ${version}`;
}

$("#form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = $("#text").value.trim();
  if (text) run(text);
});
$("#chips").addEventListener("click", (event) => {
  if (!event.target.matches("button")) return;
  $("#text").value = event.target.textContent;
  run(event.target.textContent);
});

run($("#text").value).then(showExamples).catch(() => {});
showResults().catch(() => {});
