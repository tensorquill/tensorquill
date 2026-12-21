// Runs the page's JavaScript tests with no framework: `node server/tests/page/run.mjs`. Prints one line a test and
// exits 1 when any failed.

import { readdirSync } from "node:fs";

const directory = new URL(".", import.meta.url);
const tests = new Map();
// Page tests share a document. Preserve their existing order, then run new suites.
const files = new Set(["logic", "proven", "views", "attempts", "style", "partial"].map((name) => name + ".test.mjs"));
for (const file of readdirSync(directory).sort()) {
  if (file.endsWith(".test.mjs")) files.add(file);
}
for (const file of files) {
  const suite = await import(new URL(file, directory));
  for (const [name, test] of Object.entries(suite.tests)) {
    if (tests.has(name)) throw new Error("Duplicate page test in " + file + ": " + name);
    tests.set(name, test);
  }
}

let failed = 0;
for (const [name, test] of tests) {
  try {
    await test();
    console.log("ok   " + name);
  } catch (error) {
    failed += 1;
    console.log("FAIL " + name + "\n     " + (error && error.message ? error.message : String(error)));
  }
}
console.log(tests.size - failed + " passed, " + failed + " failed");
if (failed) process.exitCode = 1;
