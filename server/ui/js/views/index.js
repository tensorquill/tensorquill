import * as runs from "./runs.js";
import * as run from "./run.js";
import * as incident from "./incident.js";
import * as ranks from "./ranks.js";
import { routeHash } from "../logic.js";
import { h } from "../dom.js";

const missing = {
  async render(target, route, ctx) {
    ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: "Not found" }]);
    target.replaceChildren(
      h("h1", { class: "headline" }, "This page has no such view."),
      h("p", { class: "prose soft" }, "Its views are the runs, a run, an incident of a run and a run's ranks."),
    );
    ctx.read(false);
  },
};

const unavailable = {
  async render(target, route, ctx) {
    ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true }]);
    target.replaceChildren(h("h1", { class: "headline" }, "This local selection is unavailable."),
      h("p", { class: "prose" }, "It was only available in the original page. ",
        h("a", { class: "recovery-link", href: routeHash({ view: "incidents", run: route.run }) }, "Open current findings")));
    ctx.read(false);
  },
};

export function forRoute(route) {
  return { runs, run, curves: run, incidents: run, model: run, data: run, incident, ranks, unavailable }[route.view] || missing;
}
