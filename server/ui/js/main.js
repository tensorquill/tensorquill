import { apiPath, read } from "./api.js";
import { openRoute } from "./dom.js";
import { storeLabel, themeButton } from "./logic.js";
import { makeShell } from "./shell.js";
import * as views from "./views/index.js";

function showTheme() {
  const button = /** @type {HTMLElement} */ (document.getElementById("theme"));
  const words = themeButton(document.documentElement.getAttribute("data-theme"));
  button.textContent = words.text;
  button.setAttribute("aria-pressed", words.pressed);
  button.setAttribute("aria-label", words.label);
}

showTheme();
/** @type {HTMLElement} */ (document.getElementById("theme")).addEventListener("click", () => {
  toggleTheme();
  showTheme();
  window.dispatchEvent(new Event("tensorquill-theme"));
});

read(apiPath("status")).then(/** @param {import("../../types/api").ServerStatus | null} status */ (status) => {
  const label = storeLabel(status ? status.store_id : null);
  const store = /** @type {HTMLElement} */ (document.getElementById("store"));
  store.textContent = label.text;
  if (label.title) store.setAttribute("title", label.title);
}, () => {});

const main = /** @type {HTMLElement} */ (document.getElementById("main"));
const shell = makeShell(/** @satisfies {import("../../types/app").ShellOptions} */ ({
  main,
  crumbs: /** @type {HTMLElement} */ (document.getElementById("crumbs")),
  forRoute: views.forRoute,
  visible: () => document.visibilityState === "visible",
}));

/** @type {string | undefined} */
let shownHash;
async function show() {
  if (shownHash === location.hash) return;
  shownHash = location.hash;
  const route = openRoute(shownHash);
  await shell.show(route);
}

history.scrollRestoration = "manual";
window.addEventListener("hashchange", show);
window.addEventListener("popstate", show);
document.addEventListener("visibilitychange", () => shell.seen());

setInterval(() => shell.tick(), 1000);

if (!location.hash) history.replaceState(null, "", "#/runs");
show();
