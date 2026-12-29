import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { element } from "./fake-dom.mjs";

function open(kept, query = "") {
  const root = element("html");
  const storage = new Map([["tensorquill-theme", kept]]);
  const url = new URL("http://localhost/prefix/" + query + "#/runs/abc/ranks");
  const page = {
    document: { documentElement: root },
    location: url,
    history: { state: 9, replaceState(state, _, href) { assert.equal(state, 9); url.href = new URL(href, url).href; } },
    URL, URLSearchParams,
    get localStorage() {
      if (kept === false) throw Error("unavailable");
      return { getItem: (key) => storage.get(key), setItem: (key, value) => storage.set(key, value) };
    },
  };
  runInNewContext(readFileSync(new URL("../../ui/js/theme.js", import.meta.url), "utf8"), page);
  return { shown: () => root.getAttribute("data-theme"), toggle: () => page.toggleTheme(), storage, url };
}

export const tests = {
  "the first paint is black by default and an explicit choice outlives an appearance override"() {
    for (const initial of [null, false, "other", "dark", "light"]) {
      const page = open(initial, "?theme=bad");
      assert.equal(page.shown(), initial === "light" ? "light" : "dark");
      page.toggle();
      assert.equal(page.shown(), initial === "light" ? "dark" : "light");
      assert.equal(page.url.search, "");
    }
    const page = open("light", "?a=1&theme=dark");
    assert.equal(page.shown(), "dark");
    assert.equal(page.storage.get("tensorquill-theme"), "light");
    page.toggle();
    assert.equal(page.shown(), "light");
    assert.equal(page.url.href, "http://localhost/prefix/?a=1#/runs/abc/ranks");
    page.toggle();
    assert.deepEqual([...page.storage], [["tensorquill-theme", "dark"]]);
  },
};
