import assert from "node:assert/strict";
import { test } from "node:test";
import { API_KEY_SECRET, ConfigError, loadGatewayConfig, parseBaseUrl, type HostResolver } from "../src/config.ts";

const resolverFor = (table: Record<string, readonly string[]>): HostResolver => async (host) => table[host] ?? [];

const resolve = resolverFor({
  localhost: ["127.0.0.1", "::1"],
  "gateway.test": ["203.0.113.7"],
  "mixed.test": ["127.0.0.1", "203.0.113.7"],
});

test("rejects_plain_http_to_non_loopback", async () => {
  for (const raw of ["http://gateway.test", "http://203.0.113.7:4000", "http://mixed.test", "http://unresolvable.test", "http://[2001:db8::1]:4000"]) {
    await assert.rejects(parseBaseUrl(raw, resolve), ConfigError, raw);
  }
  for (const raw of ["http://127.0.0.1:4000", "http://127.9.9.9", "http://[::1]:4000", "http://localhost:4000", "https://gateway.test"]) {
    assert.equal((await parseBaseUrl(raw, resolve)).href, new URL(raw).href, raw);
  }
  await assert.rejects(parseBaseUrl("ftp://127.0.0.1", resolve), ConfigError);
  await assert.rejects(parseBaseUrl("https://user:pass@gateway.test", resolve), ConfigError);
});

test("api_key_is_read_from_secret_storage_not_settings", async () => {
  const asked: string[] = [];
  const secrets = {
    get: async (key: string) => {
      asked.push(key);
      return key === API_KEY_SECRET ? "  sk-from-secret-storage  " : undefined;
    },
  };
  const settings = { get: (key: string) => ({ baseUrl: "https://gateway.test", apiKey: "sk-from-settings" })[key] };
  const config = await loadGatewayConfig(settings, secrets, resolve);
  assert.equal(config.apiKey, "sk-from-secret-storage");
  assert.deepEqual(asked, [API_KEY_SECRET]);

  const emptySecrets = { get: async () => undefined };
  await assert.rejects(loadGatewayConfig(settings, emptySecrets, resolve), ConfigError);
});
