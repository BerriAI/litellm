import {strict as assert} from "node:assert";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";

const page = new URL("../../../litellm/ui/litellm-dashboard/public/agents/discovery/index.html", import.meta.url);
const html = readFileSync(page, "utf8");
const source = html.slice(html.indexOf("function render("), html.indexOf("async function load()"));
let checked = 0;
for (const database_backed of [true, false, undefined]) {
  for (const database_empty of [true, false, null, undefined]) {
    for (const registered of [0, 1, undefined]) {
      for (const state of ["complete", "failed", "disabled", "retired", "pending", "recovering", "overdue"]) {
        const elements = {};
        const active = {dataset: {agentId: "one"}, classList: {contains: value => value === "name"}};
        let focused;
        const cells = [];
        function el(id) {
          return elements[id] ??= {
            replaceChildren() {},
            insertRow() {
              return {insertCell() {return {append(node, id) {cells.push(node.value); if (id) assert.equal(id.value, "one")}}}};
            }
          };
        }
        const inventory = {
          provider: "vertex_ai", source: "demo", enabled: state !== "disabled",
          last_error: state === "failed" ? "unavailable" : null, retired: state === "retired",
          stale: ["recovering", "overdue"].includes(state), scanning: state === "recovering",
          agents: [{name: "sample", id: "one"}], total: 1,
          active_scan: state === "pending" ? null : "scan", published_at: "2026-01-01T00:00:00Z",
        };
        const render = runInNewContext(source + "\nrender", {
          document: {activeElement: active}, el, root: "https://example.org/", URL, providers: {vertex_ai:["Vertex", "v.svg"]},
          time: String, text: (id, value) => {el(id).textContent = value},
          offset: 0, node: (tag, value) => ({value, dataset: {}, focus() {focused = value}}),
        });
        render({inventory, registered, database_backed, database_empty});
        const known = database_backed === true && database_empty === true && registered === 0 && state === "complete";
        assert.equal(cells[1], state === "pending" ? undefined : known ? "Ungoverned in this database" : "Unknown");
        if (state === "complete" && !known && database_backed !== undefined) {
          assert.ok(elements.help.textContent.includes(database_backed ? "uses a database" : "in-memory registry"));
        }
        assert.equal(focused, state === "pending" ? undefined : "sample");
        checked++;
      }
    }
  }
}
console.log(checked, "registry and inventory combinations");
