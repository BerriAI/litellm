import { afterEach, describe, expect, it, vi } from "vitest";
import { setServerRootPath } from "@/lib/serverRootPath";
import { navigateToUiDocument, routeSegmentForPathname, uiHref } from "./uiHref";

afterEach(() => {
  setServerRootPath("/");
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe("uiHref", () => {
  it("builds a /ui-rooted path when serverRootPath is /", () => {
    expect(uiHref("logs")).toBe("/ui/logs");
  });

  it("prefixes a non-root serverRootPath without duplicating slashes", () => {
    setServerRootPath("/team-x/");
    expect(uiHref("logs")).toBe("/team-x/ui/logs");
  });

  it("tolerates a leading slash in the route segment", () => {
    expect(uiHref("/logs")).toBe("/ui/logs");
  });

  it("stays root-relative under next dev, which serves the app at /", () => {
    vi.stubEnv("NODE_ENV", "development");
    expect(uiHref("logs")).toBe("/logs");
  });
});

describe("navigateToUiDocument", () => {
  it("reloads when the worker login URL only differs by a fragment", () => {
    const pathname = "/team-x/ui/login/";
    const search = "?worker=primary";
    const href = pathname + search;
    const assign = vi.fn();
    const reload = vi.fn();
    const origin = "https://ui.example.com";
    vi.stubGlobal("window", { location: { origin, href: `${origin}${href}#help`, pathname, search, assign, reload } });

    navigateToUiDocument(href);

    expect(reload).toHaveBeenCalledOnce();
    expect(assign).not.toHaveBeenCalled();
  });

  it("navigates when the query changes, even if the path matches", () => {
    const pathname = "/ui/login/";
    const search = "?worker=primary";
    const assign = vi.fn();
    const reload = vi.fn();
    vi.stubGlobal("window", { location: { origin: "https://ui.example.com", pathname, search, assign, reload } });

    const target = `${pathname}?worker=backup`;
    navigateToUiDocument(target);

    expect(assign).toHaveBeenCalledExactlyOnceWith(target);
    expect(reload).not.toHaveBeenCalled();
  });
});

describe("routeSegmentForPathname", () => {
  it("strips the /ui base and any trailing slash", () => {
    expect(routeSegmentForPathname("/ui/logs")).toBe("logs");
    expect(routeSegmentForPathname("/ui/logs/")).toBe("logs");
  });

  it("returns an empty segment for the dashboard root", () => {
    expect(routeSegmentForPathname("/ui/")).toBe("");
    expect(routeSegmentForPathname("/ui")).toBe("");
  });

  it("keeps only the first segment of a nested path", () => {
    expect(routeSegmentForPathname("/ui/models-and-endpoints/anything")).toBe("models-and-endpoints");
  });

  it("strips a non-root serverRootPath too", () => {
    setServerRootPath("/team-x/");
    expect(routeSegmentForPathname("/team-x/ui/guardrails")).toBe("guardrails");
  });

  it("reads the segment straight after / under next dev", () => {
    vi.stubEnv("NODE_ENV", "development");
    expect(routeSegmentForPathname("/logs")).toBe("logs");
    expect(routeSegmentForPathname("/")).toBe("");
  });

  it.each([
    ["/ui/apps/", "apps"],
    ["/ui/apps/usage", "apps"],
    ["/ui/customers", "customers"],
    ["/ui/customers/settings", "customers"],
    ["/ui/", ""],
    ["/ui", ""],
    ["/ui-theme", "ui-theme"],
  ])("recognizes the rewritten development route %s as %s", (pathname, segment) => {
    vi.stubEnv("NODE_ENV", "development");
    expect(routeSegmentForPathname(pathname)).toBe(segment);
  });
});
