// Run synchronously before styles so that even the first paint uses the chosen palette.
var toggleTheme = (() => {
  const key = "tensorquill-theme";
  const root = document.documentElement;
  /** @param {string | null} value */
  const valid = (value) => value === "light" || value === "dark";
  let choice = new URLSearchParams(location.search).get("theme");
  if (!valid(choice)) {
    try {
      choice = localStorage.getItem(key);
    } catch {}
  }
  root.setAttribute("data-theme", valid(choice) ? choice : "dark");

  return () => {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try {
      localStorage.setItem(key, next);
    } catch {}
    const url = new URL(location.href);
    if (url.searchParams.has("theme")) {
      url.searchParams.delete("theme");
      history.replaceState(history.state, "", url.href);
    }
  };
})();
