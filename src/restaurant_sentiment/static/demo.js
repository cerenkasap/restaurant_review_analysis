const $ = (selector, root = document) => root.querySelector(selector);
const OLD = "2022 cleaning + TF-IDF";
const NEW = "Sentence embeddings";
const NEGATIONS = new Set(["not", "no", "nor"]);
const PAIRS = [
  ["The food was good.", "positive"],
  ["The food was not good.", "negative"],
  ["The staff were friendly.", "positive"],
  ["The staff were not friendly.", "negative"],
];

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function compare(text) {
  const response = await fetch("/compare", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!response.ok) throw new Error(response.status);
  return response.json();
}

const bare = (word) => word.toLowerCase().replace(/[^a-z]/g, "");
const percent = (share) => `${Math.round(share * 100)}%`;
const tone = (sentiment) => (sentiment === "positive" ? "var(--pos)" : "var(--neg)");

function mark(sentiment) {
  const dot = make("span", "dot", sentiment === "positive" ? "+" : "−");
  dot.style.setProperty("--tone", tone(sentiment));
  dot.setAttribute("aria-hidden", "true");
  return dot;
}

function wordTile(word, scale) {
  const tile = make("span", "w", word.word);
  if (word.kept === false) {
    tile.classList.add("deleted");
    if (NEGATIONS.has(bare(word.word))) tile.classList.add("lost");
    tile.title = "Deleted by the 2022 cleaning";
  } else if (word.push) {
    const strength = Math.min(1, Math.abs(word.push) / scale);
    tile.style.setProperty("--tint", `${Math.round(strength * 65)}%`);
    tile.style.setProperty("--tone", tone(word.push > 0 ? "positive" : "negative"));
    tile.title = `Pushes towards ${word.push > 0 ? "positive" : "negative"}`;
  }
  return tile;
}

function showCard(card, answer, note) {
  const sure = answer.sentiment === "positive" ? answer.probability : 1 - answer.probability;
  const name = answer.sentiment === "positive" ? "Positive" : "Negative";
  $(".verdict", card).replaceChildren(
    mark(answer.sentiment), make("span", "", name), make("small", "", `${percent(sure)} sure`),
  );
  $(".meter i", card).style.left = `${3 + answer.probability * 94}%`;
  $(".meter", card).setAttribute("aria-label", `Chance of positive: ${percent(answer.probability)}`);
  const scale = Math.max(1, ...answer.words.map((w) => Math.abs(w.push)));
  $(".words", card).replaceChildren(...answer.words.map((w) => wordTile(w, scale)));
  $(".note", card).textContent = note;
}

function oldNote(answer) {
  const lost = answer.words.filter((w) => !w.kept && NEGATIONS.has(bare(w.word)));
  if (lost.length) return `“${bare(lost[0].word)}” was deleted, so all that is left is “${answer.reads}”.`;
  if (!answer.reads) return "Nothing is left after cleaning, so this is a guess.";
  if (!answer.words.some((w) => w.known)) return "It has never seen the remaining words, so this is a guess.";
  return `After cleaning, all that is left is “${answer.reads}”.`;
}

function newNote(text, answer) {
  if (/\b(won|can|couldn|wouldn)['’]t (be (disappointed|sorry)|beat|go wrong|regret|ask for)/i.test(text)) {
    return answer.sentiment === "positive"
      ? "Praise phrased with a negative is a common mistake for it. This time it got it right."
      : "This is praise, so the answer is wrong. Praise phrased with a negative is a common mistake for it.";
  }
  return "It reads every word. Stronger colors show words that change its answer more.";
}

let latest = 0;
async function run(text) {
  const id = ++latest;
  $("#status").textContent = "Reading…";
  for (const chip of $("#chips").children) chip.setAttribute("aria-pressed", chip.textContent === text);
  try {
    const result = await compare(text);
    if (id !== latest) return; // a newer review was sent meanwhile
    showCard($("#old"), result.old, oldNote(result.old));
    showCard($("#new"), result.new, newNote(result.text, result.new));
    $("#status").textContent =
      result.old.sentiment === result.new.sentiment ? "The models agree." : "The models disagree.";
  } catch {
    if (id === latest) $("#status").textContent = "The demo did not answer. Please try again in a moment.";
  }
}

function answerCell(answer, truth) {
  const cell = make("td");
  const label = make("span", "answer");
  label.append(mark(answer.sentiment), answer.sentiment === "positive" ? "Positive" : "Negative");
  cell.append(label);
  if (answer.sentiment !== truth) cell.append(make("span", "wrong", "Wrong"));
  return cell;
}

async function showPairs() {
  for (const [text, truth] of PAIRS) {
    const result = await compare(text);
    const row = make("tr");
    const head = make("th", "", text);
    head.scope = "row";
    row.append(head, answerCell(result.old, truth), answerCell(result.new, truth));
    $("#pairs").append(row);
  }
}

function resultCard(title, bars) {
  const card = make("div", "result");
  card.append(make("h3", "", title));
  for (const [label, value, fill] of bars) {
    const bar = make("div", "bar");
    const track = make("span", "track");
    const filled = make("span", "fill");
    filled.style.width = percent(value);
    filled.style.setProperty("--fill", fill);
    track.append(filled);
    bar.append(make("span", "", label), track, make("b", "", percent(value)));
    card.append(bar);
  }
  return card;
}

async function showResults() {
  const { version, metrics } = await (await fetch("/health")).json();
  const [old, rebuilt] = [metrics.recipes[OLD], metrics.recipes[NEW]];
  const guess = 1 - metrics.positive / metrics.reviews;
  const always = metrics.majority_accuracy_with_negation;
  const [grey, blue, purple] = ["var(--muted)", "var(--blue)", "var(--purple)"];
  $("#protocol").textContent = `Share of correct answers on ${metrics.reviews} short reviews, using ${metrics.protocol}.`;
  $("#results").append(
    resultCard("All reviews", [
      ["2022 model", old.accuracy, blue],
      ["Rebuilt model", rebuilt.accuracy, purple],
      ["Always “negative”", guess, grey],
    ]),
    resultCard(`The ${metrics.with_negation} reviews with a negation`, [
      ["2022 model", old.accuracy_with_negation, blue],
      ["Rebuilt model", rebuilt.accuracy_with_negation, purple],
      ["Always “negative”", always, grey],
    ]),
  );
  $("#caveat").textContent =
    `Most reviews with a negation are negative, so always answering “negative” already gets ${percent(always)} there. ` +
    "The 2022 model did worse than that. The rebuild does better, but negation is still its weak spot.";
  $("#step-train").textContent = `Fit both models on ${metrics.reviews} labelled reviews`;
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

run($("#text").value).then(showPairs).catch(() => {});
showResults().catch(() => {});
