import {strict as assert} from "node:assert";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";

const page = new URL("../../../litellm/ui/litellm-dashboard/public/agents/discovery/index.html", import.meta.url);
const html = readFileSync(page, "utf8");
const source = html.slice(html.indexOf("function render("), html.indexOf('el("login").onsubmit'));
let checked = 0;
for (const database_backed of [true, false, undefined]) {
  for (const database_empty of [true, false, null, undefined]) {
    for (const registered of [0, 1, undefined]) {
      for (const state of ["complete", "failed", "disabled", "retired", "pending", "recovering", "overdue"]) {
        const elements = {};
        const active = {dataset: {agentId: "one"}, classList: {contains: value => value === "name"}};
        let focused;
        let action;
        const cells = [];
        function el(id) {
          return elements[id] ??= {
            dataset: {},
            showModal() {this.open = true},
            close() {this.open = false},
            replaceChildren() {},
            insertRow() {
              return {insertCell() {return {append(node, id) {cells.push(node.value); if (id) assert.equal(id.value, inventory.agents[0].id)}}}};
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
        let reload;
        let replies = [];
        const {load, next} = runInNewContext(source + "\n({load, next: () => {offset = 25; return load()}})", {
          document: {activeElement: active}, el, root: "https://example.org/", URL, providers: {vertex_ai: "Vertex"},
          time: String, text: (id, value) => {el(id).textContent = value},
          key: "test", pending: false, lastScan: null, offset: 0, endpoint: "https://example.org/",
          setTimeout: fn => {reload = fn},
          fetch: async () => {
            const status = replies.shift() ?? 200;
            return {status, ok: status === 200, json: async () => ({inventory, registered, database_backed, database_empty})};
          },
          node(tag, value) {
            const node = {value, dataset: {}, focus() {focused = value}};
            if (value === "View details") action = node;
            return node;
          },
        });
        async function refresh() {
          await load();
          assert.equal(el("issue").hidden, true);
        }
        await refresh();
        const known = database_backed === true && database_empty === true && registered === 0 && state === "complete";
        assert.equal(cells[1], state === "pending" ? undefined : known ? "Ungoverned in this database" : "Unknown");
        if (state === "complete" && !known && database_backed !== undefined) {
          assert.ok(elements.help.textContent.includes(database_backed ? "uses a database" : "in-memory registry"));
        }
        assert.equal(focused, state === "pending" ? undefined : "sample");
        if (state === "complete") {
          action.onclick({currentTarget: action});
          inventory.active_scan = "next";
          inventory.agents[0].name = "renamed";
          await refresh();
          assert.equal(el("detail").open, true, "a new scan should keep the same resource open");
          assert.equal(el("agent-name").textContent, "renamed");
          for (const status of [409, 200]) {
            for (const result of ["same", "scope", "missing", "unavailable", "closed"]) {
              inventory.agents = [{name: "sample", id: "one"}];
              inventory.source = "demo";
              inventory.total = 26;
              await refresh();
              await next();
              action.onclick({currentTarget: action});
              if (result === "closed") el("detail").close();
              inventory.active_scan += "-next";
              replies = [status, result === "unavailable" ? 502 : 200];
              await load();
              assert.equal(el("detail").open, false);
              assert.equal(el("data").hidden, true);
              inventory.source = result === "scope" ? "other" : "demo";
              inventory.agents = [{name: "updated", id: result === "missing" ? "two" : "one"}];
              await reload();
              assert.equal(el("detail").open, result === "same", status + " reset " + result);
              if (result === "same") assert.equal(el("agent-name").textContent, "updated");
            }
          }
          action.onclick({currentTarget: action});
          inventory.active_scan = "other";
          inventory.source = "other-source";
          await refresh();
          assert.equal(el("detail").open, false, "a matching ID in another source is a different resource");
          action.onclick({currentTarget: action});
          Object.assign(inventory, {active_scan: "empty", agents: [], total: 0});
          await refresh();
          assert.equal(el("detail").open, false, "a missing resource should close its details");
        }
        checked++;
      }
    }
  }
}
console.log(checked, "registry and inventory combinations");
