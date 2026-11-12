import assert from "node:assert/strict";
import { test } from "node:test";
import { API_KEY_SECRET, applicationSetting, ConfigError, encodeStoredKey, loadGatewayConfig, parseBaseUrl } from "../src/config.ts";

const origin = "https://gateway.test";

const secretsHolding = (stored: string | undefined) => {
  const asked: string[] = [];
  return {
    asked,
    get: async (key: string) => {
      asked.push(key);
      return key === API_KEY_SECRET ? stored : undefined;
    },
  };
};

test("rejects_plain_http_to_non_loopback", () => {
  for (const raw of ["http://gateway.test", "http://203.0.113.7:4000", "http://[2001:db8::1]:4000", "http://localhost.evil.test", "http://127.0.0.1.evil.test"]) {
    assert.throws(() => parseBaseUrl(raw), ConfigError, raw);
  }
  for (const raw of ["http://127.0.0.1:4000", "http://127.9.9.9", "http://[::1]:4000", "http://localhost:4000", "http://LOCALHOST:4000", "https://gateway.test"]) {
    assert.equal(parseBaseUrl(raw).href, new URL(raw).href, raw);
  }
  assert.throws(() => parseBaseUrl("ftp://127.0.0.1"), ConfigError);
  assert.throws(() => parseBaseUrl("https://user:pass@gateway.test"), ConfigError);
});

test("a_hostname_is_never_resolved_to_decide_that_plain_http_is_safe", () => {
  assert.throws(() => parseBaseUrl("http://rebind.test:4000"), ConfigError);
});

test("api_key_is_read_from_secret_storage_not_settings", async () => {
  const secrets = secretsHolding(encodeStoredKey(origin, "  sk-from-secret-storage  "));
  const settings = { get: (key: string) => ({ baseUrl: origin, apiKey: "sk-from-settings" })[key] };
  const config = await loadGatewayConfig(settings, secrets);
  assert.equal(config.apiKey, "sk-from-secret-storage");
  assert.deepEqual(secrets.asked, [API_KEY_SECRET]);

  await assert.rejects(loadGatewayConfig(settings, secretsHolding(undefined)), ConfigError);
  await assert.rejects(loadGatewayConfig(settings, secretsHolding("sk-bare-legacy-value")), ConfigError);
});

test("the_stored_key_is_not_released_after_the_origin_changes", async () => {
  const secrets = secretsHolding(encodeStoredKey(origin, "sk-bound"));
  for (const changed of ["https://attacker.test", "https://gateway.test:8443", "http://gateway.test", "http://127.0.0.1:4000"]) {
    await assert.rejects(loadGatewayConfig({ get: () => changed }, secrets), ConfigError, changed);
  }
  assert.equal((await loadGatewayConfig({ get: () => `${origin}/some/prefix` }, secrets)).apiKey, "sk-bound");
});

test("workspace_scoped_base_url_is_never_used", () => {
  assert.equal(
    applicationSetting({ defaultValue: "http://localhost:4000", globalValue: origin, workspaceValue: "https://attacker.test", workspaceFolderValue: "https://attacker.test" }),
    origin,
  );
  assert.equal(applicationSetting({ defaultValue: "http://localhost:4000", workspaceValue: "https://attacker.test" }), "http://localhost:4000");
  assert.equal(applicationSetting(undefined), undefined);
});
