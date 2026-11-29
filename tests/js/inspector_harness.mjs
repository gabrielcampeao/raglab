import fs from "node:fs";
import vm from "node:vm";

const [scriptPath, base] = process.argv.slice(2);
const source = fs.readFileSync(scriptPath, "utf8");

function makeElement(id) {
  return {
    id,
    value: "",
    style: {},
    textContent: "",
    innerHTML: "",
    children: [],
    handlers: {},
    appendChild(child) { this.children.push(child); },
    addEventListener(name, fn) { this.handlers[name] = fn; },
  };
}

async function run(question, filters) {
  const elements = { q: makeElement("q"), f: makeElement("f"), run: makeElement("run"), out: makeElement("out") };
  elements.q.value = question;
  elements.f.value = filters;
  const deltas = [];
  const document = {
    getElementById: (id) => elements[id],
    createElement: () => {
      const el = makeElement("live");
      let text = "";
      Object.defineProperty(el, "textContent", {
        get: () => text,
        set: (v) => { if (v.length > text.length) deltas.push(v.slice(text.length)); text = v; },
      });
      return el;
    },
  };
  const context = vm.createContext({
    document,
    fetch: (path, init) => fetch(base + path, init),
    TextDecoder,
    JSON,
    String,
    Object,
  });
  vm.runInContext(source, context);
  await elements.run.handlers.click();
  return { out: elements.out, deltas };
}

const ok = await run("How long do refunds take?", "");
const bad = await run("   ", "");
const filtered = await run("refund", "kind=nothing");
console.log(JSON.stringify({
  deltas: ok.deltas,
  html: ok.out.innerHTML,
  error: bad.out.textContent,
  filteredHtml: filtered.out.innerHTML,
  filteredText: filtered.out.textContent,
}));
