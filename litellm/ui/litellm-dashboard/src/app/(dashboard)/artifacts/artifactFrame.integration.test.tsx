import { describe, expect, it, vi } from "vitest";

import { artifactFrameDocument } from "./utils";

describe("artifactFrameDocument", () => {
  const framed = (html: string) => new DOMParser().parseFromString(artifactFrameDocument(html), "text/html");

  it("hands the page to the inner frame with its markup intact, whatever markup it holds", () => {
    const body = `<p title="a&b">"quoted" & <b>bold</b></p><script>if (1 < 2 && "x" > "") alert('&amp;')</script>`;
    const page = `<!doctype html>${body}`;

    const frames = framed(page).querySelectorAll("iframe");
    const handedOver = frames[0].getAttribute("srcdoc");

    expect(frames).toHaveLength(1);
    expect(handedOver).toMatch(/^<!doctype html><script>/);
    expect(handedOver?.endsWith(body)).toBe(true);
    expect(handedOver).not.toContain("artifact-link");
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
    expect(doc.querySelector("iframe")?.srcdoc).toContain(html);
    expect(doc.querySelector("iframe")?.srcdoc).not.toContain("artifact-link");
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

  it("scrolls to hash targets in-frame without navigating while leaving javascript links alone and intercepting external links", () => {
    const outer = new DOMParser().parseFromString(
      artifactFrameDocument(
        '<!doctype html><a id="jump" href="#section">Jump</a>' +
          '<a id="jump-encoded" href="#my%20section">Encoded</a>' +
          '<a id="jump-named" href="#named-target">Named</a>' +
          '<a id="jump-top" href="#top">Top</a>' +
          '<a id="jump-missing" href="#missing">Missing</a>' +
          '<a id="jump-custom" href="#section">Custom</a>' +
          '<a id="js" href="javascript:void(0)">Toggle</a>' +
          '<a id="js-upper" href="  JAVASCRIPT:toggle()">Toggle</a>' +
          '<a id="ext" href="https://tickets.example.org/1">Ticket</a>' +
          '<h2 id="section">Section</h2>' +
          '<div id="my section">Encoded Section</div>' +
          '<meta name="named-target" content="ignore">' +
          '<meta name="top" content="ignore">' +
          '<a name="named-target">Named Section</a>',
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
    const scrollTo = vi.fn();
    const postMessage = vi.fn();
    const sectionScroll = vi.fn();
    const sectionFocus = vi.fn();
    const encodedScroll = vi.fn();
    const namedScroll = vi.fn();
    const metaScroll = vi.fn();
    const documentTabHandler = vi.fn();

    const section = inner.getElementById("section");
    const encoded = inner.getElementById("my section");
    const metaTarget = inner.querySelector('meta[name="named-target"]');
    const named = inner.querySelector('a[name="named-target"]');
    if (section) {
      section.scrollIntoView = sectionScroll;
      section.focus = sectionFocus;
    }
    if (encoded) encoded.scrollIntoView = encodedScroll;
    if (metaTarget) metaTarget.scrollIntoView = metaScroll;
    if (named) named.scrollIntoView = namedScroll;

    const windowClickListeners: EventListener[] = [];
    const fakeWindow = {
      scrollTo,
      addEventListener: (type: string, listener: EventListener) => {
        if (type === "click") windowClickListeners.push(listener);
      },
    };

    const script = inner.querySelector("script")?.textContent ?? "";
    new Function("document", "window", "parent", script)(inner, fakeWindow, { parent: { postMessage } });

    inner.addEventListener("click", (event) => {
      if (event.defaultPrevented) return;
      if ((event.target as Element | null)?.id === "jump-custom") {
        event.preventDefault();
        documentTabHandler();
      }
    });

    const click = (id: string) => {
      const event = new MouseEvent("click", { bubbles: true, cancelable: true });
      inner.getElementById(id)?.dispatchEvent(event);
      for (const listener of windowClickListeners) listener(event);
      return event.defaultPrevented;
    };

    expect(click("jump")).toBe(true);
    expect(sectionScroll).toHaveBeenCalledTimes(1);
    expect(sectionFocus).toHaveBeenCalledWith({ preventScroll: true });
    expect(section?.getAttribute("tabindex")).toBe("-1");
    section?.dispatchEvent(new FocusEvent("blur"));
    expect(section?.hasAttribute("tabindex")).toBe(false);

    expect(click("jump-encoded")).toBe(true);
    expect(encodedScroll).toHaveBeenCalledTimes(1);

    expect(click("jump-named")).toBe(true);
    expect(metaScroll).not.toHaveBeenCalled();
    expect(namedScroll).toHaveBeenCalledTimes(1);

    expect(click("jump-top")).toBe(true);
    expect(scrollTo).toHaveBeenCalledWith(0, 0);

    expect(click("jump-missing")).toBe(true);

    expect(click("jump-custom")).toBe(true);
    expect(documentTabHandler).toHaveBeenCalledTimes(1);
    expect(sectionScroll).toHaveBeenCalledTimes(1);

    expect(click("js")).toBe(false);
    expect(click("js-upper")).toBe(false);
    expect(click("ext")).toBe(true);
    expect(postMessage).not.toHaveBeenCalled();
  });

  it("inserts the helper script after leading comments and legacy doctypes to preserve standards mode", () => {
    const legacy =
      '<!-- generated -->\n<!DOCTYPE HTML PUBLIC "-//W3C//DTD HTML 4.01//EN" "http://www.w3.org/TR/html4/strict.dtd"><h1>Report</h1>';
    const outer = framed(legacy);
    const srcdoc = outer.querySelector("iframe")?.getAttribute("srcdoc") ?? "";

    expect(srcdoc).toMatch(
      /^<!-- generated -->\n<!DOCTYPE HTML PUBLIC "-\/\/W3C\/\/DTD HTML 4\.01\/\/EN" "http:\/\/www\.w3\.org\/TR\/html4\/strict\.dtd"><script>/,
    );
    expect(srcdoc.endsWith("<h1>Report</h1>")).toBe(true);
  });
});
