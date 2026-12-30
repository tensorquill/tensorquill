// Run the served modules against their own server. Only the browser DOM and URL base are supplied here.
import { installFakeDom, element } from "./fake-dom.mjs";
import { pathToFileURL } from "node:url";

installFakeDom();
const [, , base, modules, run] = process.argv;
const request = globalThis.fetch;
globalThis.fetch = (path, options) => request(new URL(path, base), options);
const { render } = await import(pathToFileURL(modules + "/views/run.js"));
const target = element("main");
const fail = (error) => { throw error; };
const ctx = {
  crumbs() {}, current: () => true, redraw: (draw) => draw(), onTeardown() {}, read() {}, failedRead: fail, failedDraw: fail,
};
await render(target, { run }, ctx);

// The first drawing can precede the last report. The view redraws as the reads finish.
const deadline = Date.now() + 25000;
while (target.querySelector(".reports-read")) {
  if (Date.now() >= deadline) throw new Error(target.querySelector(".reports-read").textContent);
  await new Promise((resolve) => setTimeout(resolve, 50));
}

const details = [];
for (const link of target.querySelectorAll(".incident-row")) {
  const { openRoute } = await import(pathToFileURL(modules + "/dom.js"));
  const incident = await import(pathToFileURL(modules + "/views/incident.js"));
  const detail = element("main");
  await incident.render(detail, openRoute(link.getAttribute("href")), ctx);
  details.push({
    rank: link.querySelector(".rank").textContent,
    metadata: Array.from(detail.querySelector(".incident-meta").children, (node) => node.textContent),
    rank_links: Array.from(detail.querySelectorAll(".incident-meta .affected-rank"), node => [node.textContent, node.getAttribute("href")]),
    record: JSON.parse(detail.querySelector(".observation-facts .raw-json").textContent),
    kind: detail.querySelector(".kicker .code").textContent,
    headline: detail.querySelector(".headline").textContent,
    fields: detail.querySelector(".fields").textContent,
  });
}

const text = (selector) => Array.from(target.querySelectorAll(selector), (node) => node.textContent);
console.log(JSON.stringify({
  lead: target.querySelector(".verdict").textContent,
  summary: text(".verdict-next").join(" "),
  clear: text(".checked-lists li.code"),
  limits: text(".not-checked li"),
  details,
}));
