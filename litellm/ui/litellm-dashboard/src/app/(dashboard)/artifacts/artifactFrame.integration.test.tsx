import { describe, expect, it } from "vitest";

import { artifactFrameDocument } from "./utils";

describe("artifactFrameDocument", () => {
  const framed = (html: string) => new DOMParser().parseFromString(artifactFrameDocument(html), "text/html");

  it("hands the page to the inner frame exactly as published, whatever markup it holds", () => {
    const page = `<!doctype html><p title="a&b">"quoted" & <b>bold</b></p><script>if (1 < 2 && "x" > "") alert('&amp;')</script>`;

    const frames = framed(page).querySelectorAll("iframe");
    const handedOver = frames[0].getAttribute("srcdoc");

    expect(frames).toHaveLength(1);
    expect(handedOver).toBe(page);
  });

  it("cannot be closed early by a page that tries to end the attribute or the frame", () => {
    const document = framed(`"></iframe><script>window.escaped = true</script><iframe srcdoc="`);

    expect(document.querySelectorAll("script")).toHaveLength(0);
    expect(document.querySelectorAll("iframe")).toHaveLength(1);
  });

  it("puts the content policy and the sandbox around the page and runs no script of its own", () => {
    const document = framed("<p>page</p>");
    const policy = document.querySelector('meta[http-equiv="Content-Security-Policy"]')?.getAttribute("content") ?? "";

    expect(policy.split("; ")).toEqual(
      expect.arrayContaining([
        "default-src 'none'",
        "script-src 'unsafe-inline'",
        "frame-src 'none'",
        "form-action 'none'",
      ]),
    );
    expect(policy).not.toMatch(/https?:|\*|connect-src|allow-same-origin/);
    expect(document.querySelector("iframe")?.getAttribute("sandbox")).toBe("allow-scripts");
    expect(document.querySelectorAll("script")).toHaveLength(0);
  });
});
