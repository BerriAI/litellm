import { execFileSync } from "node:child_process";
import { describe, expect, it } from "vitest";
import { formatRawRequestCurl } from "./curlUtils";

const curlArguments = (command: string): string[] =>
  execFileSync("sh", ["-c", `curl() { printf '%s\\0' "$@"; }\n${command}`], { encoding: "utf8" })
    .split("\0")
    .slice(0, -1);

const API_BASE = "https://api.example.test/v1/chat/completions";

describe("formatRawRequestCurl", () => {
  it.each(["Content-Type", "content-type"])("sends the provider's own %s header once", (headerName) => {
    const args = curlArguments(
      formatRawRequestCurl(API_BASE, { model: "gpt-4o-mini" }, { [headerName]: "application/json; charset=utf-8" }),
    );

    expect(args.filter((arg) => /^content-type:/i.test(arg))).toEqual([
      `${headerName}: application/json; charset=utf-8`,
    ]);
  });

  it("adds a JSON content type when the provider headers have none", () => {
    const args = curlArguments(formatRawRequestCurl(API_BASE, { model: "gpt-4o-mini" }, { "x-trace": "abc" }));

    expect(args).toEqual([
      "-X",
      "POST",
      API_BASE,
      "-H",
      "x-trace: abc",
      "-H",
      "Content-Type: application/json",
      "-d",
      expect.any(String),
    ]);
  });

  it("passes the exact request body, headers, and URL through a shell", () => {
    const apiBase = "https://api.example.test/v1/chat?api-version=1&name=$HOME";
    const body = { model: "gpt-4o-mini", messages: [{ role: "user", content: "Hey how's it going? $HOME `id`" }] };
    const args = curlArguments(formatRawRequestCurl(apiBase, body, { "x-title": "Kim's app" }));

    expect(args[2]).toBe(apiBase);
    expect(args).toContain("x-title: Kim's app");
    expect(JSON.parse(args[args.indexOf("-d") + 1])).toEqual(body);
  });
});
