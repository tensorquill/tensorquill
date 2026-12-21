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
  crumbs() {}, current: () => true, onTeardown() {}, read() {}, failedRead: fail, failedDraw: fail,
};
await render(target, { run }, ctx);

const details = [];
for (const link of target.querySelectorAll(".incident-row")) {
  const { parseRoute } = await import(pathToFileURL(modules + "/logic/routes.js"));
  const incident = await import(pathToFileURL(modules + "/views/incident.js"));
  const detail = element("main");
  await incident.render(detail, parseRoute(link.getAttribute("href")), ctx);
  details.push({
    kind: detail.querySelector(".kicker .code").textContent,
    headline: detail.querySelector(".headline").textContent,
    fields: detail.querySelector(".fields").textContent,
  });
}

const text = (selector) => Array.from(target.querySelectorAll(selector), (node) => node.textContent);
console.log(JSON.stringify({
  verdict: text(".verdict").concat(text(".verdict-next")).join(" "),
  clear: text(".checked-lists li.code"),
  limits: text(".not-checked li"),
  details,
}));
