/** @import { RunRoute } from "../../../types/app" */
/** @import { LocalState, LocalTable } from "../../../types/local" */
import { h, on } from "../dom.js";
import { localFiles } from "../local.js";
import { localPanel, shareView } from "../logic/local.js";

/** @param {string} label @param {() => void} act @param {Record<string, string>} [props] @returns {HTMLButtonElement} */
function button(label, act, props) {
  return on(h("button", { type: "button", ...props }, label), "click", act);
}

/** @param {LocalTable} data @param {boolean} open */
function table({ title, columns, rows }, open) {
  const body = h("tbody");
  let page = 0;
  const pageSize = 100;
  const prev = button("Previous", () => show(page - 1));
  const next = button("Next", () => show(page + 1));
  const range = h("span", { role: "status" });
  const scroll = h("div", { class: "local-scroll", tabindex: 0, role: "region", "aria-label": title },
    h("table", { "aria-label": title }, h("thead", null, h("tr", null, columns.map((col) => h("th", { scope: "col" }, col)))), body));
  /** @param {number} index */
  function show(index) {
    const active = document.activeElement;
    scroll.scrollTop = 0;
    page = index;
    const start = pageSize * page;
    body.replaceChildren(...rows.slice(start, start + pageSize).map((row) =>
      h("tr", null, row.map((cell) => h("td", null, cell)))));
    prev.disabled = !page;
    next.disabled = start + pageSize >= rows.length;
    if (active === next && next.disabled) prev.focus({ preventScroll: true });
    if (active === prev && prev.disabled) next.focus({ preventScroll: true });
    range.textContent = (start + 1) + "–" + Math.min(start + pageSize, rows.length) + " of " + rows.length;
  }
  show(0);
  return h("details", { open }, h("summary", null, title), scroll,
    rows.length > pageSize ? h("div", { class: "local-actions" }, prev, range, next) : null);
}

/** @param {string} run */
export function localEvidence(run) {
  /** @type {RunRoute} */
  let route;
  /** @type {LocalState} */
  let state = { match: "separate" };
  /** @type {LocalState["subject"]} */
  let selected;
  /** @type {string | null | undefined} */
  let fragment;
  let generation = 0;
  const files = localFiles(run, (next) => { state = next; draw(); });
  /** @type {HTMLDivElement} */
  const controls = h("div", { class: "local-actions" });
  const status = h("p", { role: "status", class: "local-status" });
  const relation = h("div");
  const evidence = h("div", { class: "local-results" });
  const share = h("div", { class: "local-share" });
  const feedback = h("span", { role: "status" });
  /** @type {HTMLElement} */
  const panel = h("section", { class: "local-panel", id: "local-panel", "aria-labelledby": "local-head" },
    h("h2", { id: "local-head" }, "Local evidence"),
    h("p", null, "User-supplied observations stay in this tab. They cannot confirm the live judgment."),
    controls, status, relation, evidence, share, feedback);
  panel.hidden = true;
  const toggle = button("Local evidence", () => {
    panel.hidden = !panel.hidden;
    toggle.setAttribute("aria-expanded", String(!panel.hidden));
    if (!panel.hidden) controls.querySelector("button")?.focus();
  }, { class: "local-toggle", "aria-expanded": "false", "aria-controls": "local-panel" });
  on(panel, "keydown", (/** @type {KeyboardEvent} */ e) => {
    if (e.key === "Escape") {
      e.stopPropagation();
      panel.hidden = true;
      toggle.setAttribute("aria-expanded", "false");
      toggle.focus();
    }
  });

  /**
   * @param {string} label
   * @param {() => string | null | undefined} read
   * @param {string} cls
   * @param {() => boolean} valid
   */
  function copy(label, read, cls, valid) {
    return button(label, async () => {
      if (!valid()) return;
      const current = generation;
      const text = read();
      if (text == null) return;
      try {
        await navigator.clipboard.writeText(text);
        if (generation === current && text === read()) feedback.textContent = "Copied.";
      } catch {
        if (generation === current && text === read()) feedback.textContent = "Clipboard unavailable. Select the preview to copy manually.";
      }
    }, { class: cls });
  }

  function draw() {
    const current = ++generation;
    const model = localPanel(state, route);
    const focus = controls.contains(document.activeElement) && document.activeElement?.getAttribute("data-choice");
    const pickers = model.roles.map(({ role, label, remove, info }) => {
      /** @type {HTMLInputElement} */
      const file = h("input", { type: "file", hidden: true, accept: ".json,application/json", class: "local-" + role, "aria-label": label });
      on(file, "change", () => {
        const chosen = file.files?.[0];
        file.value = "";
        if (generation === current && chosen) files.choose(role, chosen);
      });
      return h("div", { class: "local-choice" }, file,
        button(label, () => file.click(), { "data-choice": role }), info ? h("span", null, info) : null,
        remove && button(remove, () => files.remove(role), { "data-choice": role, "aria-label": remove + " " + role }));
    });
    /** @type {HTMLDetailsElement | null} */
    const compare = controls.querySelector(".local-references");
    const open = compare?.open || Boolean(state.busy === "reference" || focus && focus !== "subject");
    controls.replaceChildren(pickers[0], h("details", { class: "local-references", open },
      h("summary", null, "Compare offline"), h("p", null, "Select an independent reference report. Add an earlier report only when you know it precedes the reference."),
      h("div", { class: "local-actions" }, pickers.slice(1))));
    if (focus) controls.querySelector(".local-" + focus)?.parentNode?.querySelector("button")?.focus({ preventScroll: true });
    toggle.textContent = state.subject ? "Local evidence · 1" : "Local evidence";
    status.textContent = model.status;
    status.classList.toggle("local-caution", model.caution);
    feedback.textContent = "";
    relation.replaceChildren();
    if (model.preview && model.status !== model.relation) relation.append(h("strong", null, model.relation));
    if (model.hint) relation.append(h("p", null, model.hint));
    if (selected === state.subject) return;
    selected = state.subject;
    evidence.replaceChildren();
    if (model.preview) {
      const subject = selected;
      evidence.append(h("ul", { class: "local-facts" }, model.facts.map((fact) => h("li", null, fact))),
        ...model.tables.map((item, index) => table(item, !index)),
        h("details", null, h("summary", null, "Preview aggregate summary"), h("pre", null, model.preview),
          copy("Copy aggregate summary", () => model.preview, "local-copy", () => selected === subject)));
    }
  }

  const code = h("code");
  const shareDetails = h("details", null, h("summary", null, "Share this view"),
    h("p", null, "Append this fragment to the local dashboard address. Local files and filters are excluded."),
    code, copy("Copy view fragment", () => fragment, "local-link", () => Boolean(fragment)));

  function clear() {
    files.remove();
    panel.hidden = true;
    toggle.setAttribute("aria-expanded", "false");
  }
  window.addEventListener("pagehide", clear);
  return {
    run,
    focused() {
      const active = document.activeElement;
      return panel.contains(active) || toggle === active ? active : null;
    },
    /** @param {HTMLElement} header @param {RunRoute} next */
    mount(header, next) {
      const first = !route;
      // Moving the panel into another header resets overflow offsets in Chromium.
      /** @type {[Element, number, number][]} */
      const positions = Array.from(panel.querySelectorAll(".local-scroll, pre, code"),
        (node) => [node, node.scrollTop, node.scrollLeft]);
      route = next;
      header.querySelector(".context")?.append(toggle);
      header.append(panel);
      if (first) draw();
      const value = shareView(route);
      if (value !== fragment) {
        feedback.textContent = "";
        if (first || Boolean(value) !== Boolean(fragment)) {
          share.replaceChildren(value ? shareDetails : h("p", null, "This view has no shareable locator."));
        }
        code.textContent = value ?? "";
        fragment = value;
      }
      return () => {
        for (const [node, top, left] of positions) {
          node.scrollTop = top;
          node.scrollLeft = left;
        }
      };
    },
    dispose() {
      window.removeEventListener("pagehide", clear);
      files.dispose();
      fragment = null;
      generation++;
      panel.replaceChildren();
    },
  };
}
