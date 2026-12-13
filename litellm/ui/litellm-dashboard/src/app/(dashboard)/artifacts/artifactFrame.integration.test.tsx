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

  it("permits connections only to validated origins without changing images or allowing navigation", () => {
    const html = "<p>Report</p>";
    const frame = artifactFrameDocument(html, {
      allowed_link_domains: [],
      allowed_image_domains: [],
      allowed_data_origins: [
        "https://data.example.org:8443",
        "*",
        "https://other.example.org; frame-src *",
        "https://*.example.org",
        "https://example.org/path",
      ],
    });
    const doc = new DOMParser().parseFromString(frame, "text/html");
    const policy = doc.querySelector("meta[http-equiv]")?.getAttribute("content");
    expect(policy).toContain("connect-src https://data.example.org:8443;");
    expect(policy).toContain("img-src data: blob:;");
    expect(policy).toContain("frame-src 'none'");
    expect(policy).not.toContain("*");
    expect(doc.querySelector("iframe")?.srcdoc).toBe(html);
    expect(artifactFrameDocument(html)).not.toContain("connect-src");
  });

  it("allows only validated image sources and leaves both navigation and popups sandboxed", () => {
    const document = new DOMParser().parseFromString(
      artifactFrameDocument("<!doctype html><h1>Report</h1>", {
        allowed_link_domains: ["*"],
        allowed_data_origins: [],
        allowed_image_domains: [
          "example.org",
          "*.images.example.org",
          "*",
          "example.0xff",
          "evil.example.org; connect-src *",
        ],
      }),
      "text/html",
    );
    const policy = document.querySelector("meta[http-equiv]")?.getAttribute("content");
    expect(policy).toContain("img-src data: blob: https://example.org https://*.images.example.org;");
    expect(policy).not.toContain("connect-src");
    expect(policy).toContain("frame-src 'none'");
    const frame = document.querySelector("iframe");
    expect(frame?.getAttribute("sandbox")).toBe("allow-scripts");
    expect(frame?.srcdoc).toMatch(/^<!doctype html><script>/);
  });

  it("lets hash and javascript links run normally while intercepting external links", () => {
    const outer = new DOMParser().parseFromString(
      artifactFrameDocument(
        '<!doctype html><a id="hash" href="#top">Top</a>' +
          '<a id="js" href="javascript:void(0)">Toggle</a>' +
          '<a id="js-upper" href="  JAVASCRIPT:toggle()">Toggle</a>' +
          '<a id="ext" href="https://tickets.example.org/1">Ticket</a>',
        {
          allowed_link_domains: ["tickets.example.org"],
          allowed_image_domains: [],
          allowed_data_origins: [],
        },
      ),
      "text/html",
    );
    const inner = new DOMParser().parseFromString(
      outer.querySelector("iframe")?.getAttribute("srcdoc") ?? "",
      "text/html",
    );
    const script = inner.querySelector("script")?.textContent ?? "";
    new Function("document", "parent", script)(inner, { parent: { postMessage: () => undefined } });

    const click = (id: string) => {
      const event = new MouseEvent("click", { bubbles: true, cancelable: true });
      inner.getElementById(id)?.dispatchEvent(event);
      return event.defaultPrevented;
    };

    expect(click("hash")).toBe(false);
    expect(click("js")).toBe(false);
    expect(click("js-upper")).toBe(false);
    expect(click("ext")).toBe(true);
  });
});
