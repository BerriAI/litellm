import { describe, expect, it } from "vitest";

import type { ServiceDefinition } from "@/app/(dashboard)/hooks/services/useServices";

import { serviceFormSchema, toDefinition, toFormValues, type ServiceFormValues } from "./serviceForm";

const HTTP: ServiceDefinition = {
  type: "http",
  name: "stripe",
  enabled: false,
  source: "ops",
  how_to_use: "Charges are under /v1/charges",
  url: "https://api.example.com/v1",
  extra_hosts: ["files.example.com", "uploads.example.com:8443"],
  auth: [
    { in: "header", name: "Authorization", prefix: "Bearer", ref: "ops/token" },
    { in: "header", name: "X-Account", prefix: null, ref: "ops/account" },
    { in: "basic", username: "agent", ref: "ops/basic" },
    { in: "query", name: "key", ref: "ops/query" },
  ],
  allow: [
    { methods: ["GET", "HEAD"], paths: ["/*", "/v1/*/lines"], approval: null },
    { methods: ["POST"], paths: ["/v1/charges"], approval: "required" },
  ],
};

const DATABASE: ServiceDefinition = {
  type: "postgres",
  name: "warehouse",
  enabled: true,
  source: "default",
  how_to_use: "",
  host: "db.example.com:6432",
  database: "analytics",
  tls: "off",
  ca_cert: null,
  auth: { username_ref: "agent/user", password_ref: "agent/password" },
};

const SOURCES = [
  { name: "default", prefixes: ["agent/"] },
  { name: "ops", prefixes: ["ops/"] },
  { name: "locked", prefixes: [] },
];

const problems = (service: ServiceDefinition, change: Partial<ServiceFormValues> = {}) => {
  const result = serviceFormSchema(SOURCES).safeParse({ ...toFormValues(service), ...change });
  return result.success ? [] : result.error.issues.map(({ path }) => path.join("."));
};

describe("service form values", () => {
  it.each([
    ["an API", HTTP],
    ["a database", DATABASE],
    ["a database with its own CA", { ...DATABASE, tls: "required", ca_cert: "PEM TEXT" } as const],
    [
      "an API with a key per person",
      { ...HTTP, source: "user", auth: [{ in: "query", name: "key", ref: null }] } as const,
    ],
  ])("saves %s that was opened and not changed exactly as it was", (_, service) => {
    expect(toDefinition(toFormValues(service))).toEqual(service);
  });

  it("keeps one place and no secret name once each person connects their own key", () => {
    expect(toDefinition({ ...toFormValues(HTTP), source: "user" })).toMatchObject({
      source: "user",
      auth: [{ in: "header", name: "Authorization", prefix: "Bearer", ref: null }],
    });
  });

  it("starts a new API with read-only requests", () => {
    expect(toDefinition(toFormValues(null))).toMatchObject({
      type: "http",
      enabled: true,
      allow: [{ methods: ["GET", "HEAD"], paths: ["/*"], approval: null }],
    });
  });
});

describe("service form checks", () => {
  it.each([
    ["an API", HTTP],
    ["a database", DATABASE],
  ])("accept %s that is filled in", (_, service) => {
    expect(problems(service)).toEqual([]);
  });

  it.each([
    ["http://api.example.com", ["url"]],
    ["api.example.com", ["url"]],
    ["http://localhost:9000", []],
  ])("treat the address %s as %j", (url, expected) => {
    expect(problems(HTTP, { url })).toEqual(expected);
  });

  it.each([
    ["Stripe", ["name"]],
    ["", ["name"]],
    ["a".repeat(65), ["name"]],
    ["my-api_2", []],
  ])("treat the name %s as %j", (name, expected) => {
    expect(problems(HTTP, { name })).toEqual(expected);
  });

  it.each([
    ["starts with another source's prefix", "ops", "agent/token", ["keys.0.ref"]],
    ["is missing", "ops", " ", ["keys.0.ref"]],
    ["comes from a source that allows none", "locked", "ops/token", ["keys.0.ref"]],
    ["starts with the source's prefix", "ops", "ops/token", []],
    ["is not needed, since each person connects a key", "user", "", []],
  ])("look at a secret name that %s", (_, source, ref, expected) => {
    const [first] = toFormValues(HTTP).keys;
    expect(problems(HTTP, { source, keys: [{ ...first, ref }] })).toEqual(expected);
  });

  it("look at a database's own fields and not at the hidden ones of an API", () => {
    const change = { host: "", database: "", usernameRef: "ops/user", passwordRef: "", url: "", rules: [] };
    expect(problems(DATABASE, change)).toEqual(["host", "database", "usernameRef", "passwordRef"]);
  });

  it("want a method and paths that start with a slash in every rule", () => {
    const rule = { methods: ["GET" as const], paths: "/ok", needsApproval: false };
    const rules = [rule, { ...rule, methods: [] }, { ...rule, paths: "/ok\nv1" }, { ...rule, paths: "\n" }];
    expect(problems(HTTP, { rules })).toEqual(["rules.1.methods", "rules.2.paths", "rules.3.paths"]);
  });
});
