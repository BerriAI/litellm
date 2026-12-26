import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { chooseSelectOption, fireEvent, renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";

import { ServicesView } from "./ServicesView";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "123", userId: "admin", userRole: "Admin" }),
}));

const STRIPE = {
  type: "http",
  name: "stripe",
  enabled: true,
  source: "default",
  how_to_use: "",
  url: "https://api.example.com",
  extra_hosts: [],
  auth: [{ in: "header", name: "Authorization", prefix: "Bearer", ref: "agent/stripe" }],
  allow: [{ methods: ["GET", "HEAD"], paths: ["/*"], approval: null }],
};

const WAREHOUSE = {
  type: "postgres",
  name: "warehouse",
  enabled: false,
  source: "default",
  how_to_use: "",
  host: "db.example.com",
  database: "analytics",
  tls: "required",
  ca_cert: null,
  auth: { username_ref: "agent/user", password_ref: "agent/password" },
};

const LISTED = {
  services: [
    { definition: STRIPE, in_config_file: false },
    { definition: WAREHOUSE, in_config_file: true },
  ],
  sources: [{ name: "default", prefixes: ["agent/"] }],
};

const answerList = vi.fn<() => Response>();
const answerWrite = vi.fn<(request: Request) => Response>();

const written = async () => {
  await waitFor(() => expect(answerWrite).toHaveBeenCalledTimes(1));
  const [request] = answerWrite.mock.calls[0];
  const body = request.method === "DELETE" ? undefined : await request.clone().json();
  return { method: request.method, path: new URL(request.url).pathname, body };
};

const choose = async (name: string, action: string) => {
  await userEvent.click(await screen.findByRole("button", { name: `Open actions for ${name}` }));
  await userEvent.click(await screen.findByRole("menuitem", { name: action }));
  return screen.findByRole("dialog");
};

const fill = (dialog: HTMLElement, label: string, value: string) =>
  fireEvent.change(within(dialog).getByLabelText(label), { target: { value } });

describe("ServicesView", () => {
  beforeEach(() => {
    testQueryClient.clear();
    answerList.mockReset().mockImplementation(() => Response.json(LISTED));
    answerWrite.mockReset().mockImplementation(() => Response.json({}));
    vi.stubGlobal(
      "fetch",
      vi.fn(async (request: Request) => {
        if (request.method !== "GET") return answerWrite(request);
        return new URL(request.url).pathname === "/management/v1/services" ? answerList() : Response.json({});
      }),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("adds an API and reads the list again", async () => {
    renderWithProviders(<ServicesView />);
    await screen.findByText("stripe");
    await userEvent.click(screen.getByRole("button", { name: "Add Service" }));
    const dialog = await screen.findByRole("dialog", { name: "Add Service" });
    fill(dialog, "Name", "github");
    fill(dialog, "URL", "https://api.github.example.com");
    fill(dialog, "Secret name", "agent/github");
    await userEvent.click(within(dialog).getByRole("button", { name: "POST" }));
    await userEvent.click(within(dialog).getByRole("switch", { name: "Ask the person before each request" }));
    await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));

    expect(await written()).toEqual({
      method: "POST",
      path: "/v1/services",
      body: {
        ...STRIPE,
        name: "github",
        url: "https://api.github.example.com",
        auth: [{ ...STRIPE.auth[0], ref: "agent/github" }],
        allow: [{ methods: ["GET", "HEAD", "POST"], paths: ["/*"], approval: "required" }],
      },
    });
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(answerList).toHaveBeenCalledTimes(2);
  });

  it("shows the fields of a database once that type is picked", async () => {
    renderWithProviders(<ServicesView />);
    await screen.findByText("stripe");
    await userEvent.click(screen.getByRole("button", { name: "Add Service" }));
    const dialog = await screen.findByRole("dialog");
    await chooseSelectOption(userEvent, within(dialog).getByLabelText("Type"), "Postgres database");
    fill(dialog, "Name", "sales");
    fill(dialog, "Host", "db.example.com");
    fill(dialog, "Database", "analytics");
    fill(dialog, "Secret name of the username", "agent/user");
    fill(dialog, "Secret name of the password", "agent/password");
    await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));

    expect((await written()).body).toEqual({ ...WAREHOUSE, name: "sales", enabled: true });
  });

  it("saves nothing while a field is wrong", async () => {
    renderWithProviders(<ServicesView />);
    const dialog = await choose("stripe", "Edit");
    fill(dialog, "Secret name", "other/stripe");
    await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));

    expect(await within(dialog).findByText("Must start with one of: agent/")).toBeInTheDocument();
    expect(answerWrite).not.toHaveBeenCalled();
  });

  it("keeps what was typed and says why when the proxy refuses a change", async () => {
    answerWrite.mockImplementation(() => Response.json({ detail: { error: "Not that address" } }, { status: 400 }));
    renderWithProviders(<ServicesView />);
    const dialog = await choose("stripe", "Edit");
    fill(dialog, "URL", "https://new.example.com");
    await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));

    expect(await within(dialog).findByText("Not that address")).toBeInTheDocument();
    expect(await written()).toEqual({
      method: "PUT",
      path: "/v1/services/stripe",
      body: { ...STRIPE, url: "https://new.example.com" },
    });
    expect(within(dialog).getByLabelText("URL")).toHaveValue("https://new.example.com");
  });

  it("only shows a service from the config file", async () => {
    renderWithProviders(<ServicesView />);
    const dialog = await choose("warehouse", "View");

    expect(within(dialog).getByLabelText("Host")).toBeDisabled();
    expect(within(dialog).queryByRole("button", { name: "Save" })).not.toBeInTheDocument();
  });

  it("deletes a service after asking", async () => {
    renderWithProviders(<ServicesView />);
    const dialog = await choose("stripe", "Delete");
    expect(answerWrite).not.toHaveBeenCalled();
    await userEvent.click(within(dialog).getByRole("button", { name: "Delete" }));

    expect(await written()).toMatchObject({ method: "DELETE", path: "/v1/services/stripe" });
  });

  it("says how to turn services on while they are off", async () => {
    answerList.mockImplementation(() =>
      Response.json({ error: { message: "Agent sessions are turned off on this proxy" } }, { status: 403 }),
    );
    renderWithProviders(<ServicesView />);

    expect(await screen.findByText(/general_settings\.enable_agent_sessions: true/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add Service" })).toBeDisabled();
  });
});
