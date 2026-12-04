import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { AdditionalAuthProfile } from "@/components/mcp_tools/types";
import AdditionalAuthProfilesSection from "./AdditionalAuthProfilesSection";
import DefaultCredentialHeader from "./DefaultCredentialHeader";
import { draftFromProfile, newProfileDraft, type AdditionalAuthDraft } from "./additionalAuthProfiles";

const KEEP_HINT = "Leave blank to keep existing";

const STORED_OAUTH: AdditionalAuthProfile = {
  id: "tickets-bots",
  auth_type: "oauth2",
  oauth2_flow: "client_credentials",
  token_url: "https://auth.example.com/token",
};
const STORED_TOKEN: AdditionalAuthProfile = { id: "wiki-bots", auth_type: "bearer_token" };
const oauth = draftFromProfile(STORED_OAUTH);
const token = draftFromProfile(STORED_TOKEN);

const Editable: React.FC<{ readonly initial: readonly AdditionalAuthDraft[] }> = ({ initial }) => {
  const [drafts, setDrafts] = React.useState(initial);
  return <AdditionalAuthProfilesSection value={drafts} onChange={setDrafts} />;
};

describe("AdditionalAuthProfilesSection", () => {
  it("adds a blank row from the keyboard", async () => {
    const onChange = vi.fn();
    render(<AdditionalAuthProfilesSection value={[]} onChange={onChange} />);

    screen.getByRole("button", { name: "Add credential" }).focus();
    await userEvent.keyboard("{Enter}");

    expect(onChange).toHaveBeenCalledWith([{ ...newProfileDraft(), rowKey: expect.any(String) }]);
  });

  it.each([
    [
      "an OAuth profile",
      oauth,
      ["Profile ID", "Profile type", "Client ID", "Client secret", "Token URL", "Scopes", "Token endpoint auth method"],
    ],
    ["a token profile", token, ["Profile ID", "Profile type", "Token"]],
  ])("labels every field of %s", (_name, draft, labels) => {
    render(<AdditionalAuthProfilesSection value={[draft]} onChange={vi.fn()} />);

    labels.forEach((label) => expect(screen.getByLabelText(label)).toBeInTheDocument());
    expect(screen.getByRole("button", { name: /^Remove auth profile 1/ })).toBeInTheDocument();
  });

  it("keeps a saved profile's id fixed and its secrets empty with a keep hint", () => {
    render(<AdditionalAuthProfilesSection value={[oauth]} onChange={vi.fn()} />);

    expect(screen.getByLabelText("Profile ID")).toBeDisabled();
    expect(screen.getByLabelText("Profile ID")).toHaveValue("tickets-bots");
    ["Client ID", "Client secret"].forEach((label) => {
      expect(screen.getByLabelText(label)).toHaveValue("");
      expect(screen.getByLabelText(label)).toHaveAttribute("type", "password");
      expect(screen.getByLabelText(label)).toHaveAttribute("placeholder", KEEP_HINT);
    });
  });

  it("asks for the secrets again once a saved profile's token URL changes", async () => {
    render(<Editable initial={[oauth]} />);

    fireEvent.change(screen.getByLabelText("Token URL"), { target: { value: "https://other.example.com/token" } });

    expect(
      screen.getByText("Enter the credentials again: changing the profile type or token URL replaces the stored ones."),
    ).toBeInTheDocument();
    expect(screen.getByLabelText("Client secret")).toHaveAttribute("placeholder", "Enter secret");
  });

  it("asks for the token when a saved profile changes type", async () => {
    render(<Editable initial={[oauth]} />);

    await userEvent.click(screen.getByLabelText("Profile type"));
    await userEvent.click(await screen.findByRole("option", { name: "Basic Auth" }));

    expect(screen.getByLabelText("Token")).toHaveAttribute("placeholder", "Enter secret");
    expect(screen.getByText("Fill in every required field for this profile.")).toBeInTheDocument();
  });

  it("stays quiet about a new row until the admin touches it, then explains the id rule", () => {
    render(<Editable initial={[newProfileDraft()]} />);
    expect(screen.queryByText("Use 1 to 64 letters, digits, hyphens or underscores.")).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Profile ID"), { target: { value: "bad id" } });

    expect(screen.getByLabelText("Profile ID")).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByText("Use 1 to 64 letters, digits, hyphens or underscores.")).toBeInTheDocument();
  });

  it("tells the admin when ids collide ignoring case", () => {
    const duplicate = { ...token, id: "TICKETS-Bots" };
    render(<AdditionalAuthProfilesSection value={[oauth, duplicate]} onChange={vi.fn()} />);

    expect(screen.getAllByText("Profile IDs must be unique, ignoring case.")).toHaveLength(2);
  });

  it("offers only the two token endpoint auth methods", async () => {
    const onChange = vi.fn();
    render(<AdditionalAuthProfilesSection value={[oauth]} onChange={onChange} />);

    await userEvent.click(screen.getByLabelText("Token endpoint auth method"));
    const options = await screen.findAllByRole("option");
    expect(options.map((option) => option.textContent)).toEqual([
      "Not set",
      "client_secret_basic",
      "client_secret_post",
    ]);

    await userEvent.click(screen.getByRole("option", { name: "client_secret_post" }));
    expect(onChange).toHaveBeenCalledWith([{ ...oauth, token_endpoint_auth_method: "client_secret_post" }]);
  });

  it("removes only the row whose button was clicked", () => {
    const onChange = vi.fn();
    render(<AdditionalAuthProfilesSection value={[oauth, token]} onChange={onChange} />);

    fireEvent.click(screen.getByRole("button", { name: "Remove auth profile 1 (tickets-bots)" }));

    expect(onChange).toHaveBeenCalledWith([token]);
  });

  it("gives each remove button its own name, by row number until the row has an id", () => {
    render(<AdditionalAuthProfilesSection value={[oauth, token, newProfileDraft()]} onChange={vi.fn()} />);

    const names = screen.getAllByRole("button", { name: /^Remove auth profile/ }).map((button) => button.ariaLabel);
    expect(names).toEqual([
      "Remove auth profile 1 (tickets-bots)",
      "Remove auth profile 2 (wiki-bots)",
      "Remove auth profile 3",
    ]);
  });

  it("points an empty required field at the problem text and marks it invalid", () => {
    render(<Editable initial={[{ ...newProfileDraft(), id: "tickets-bots" }]} />);

    fireEvent.change(screen.getByLabelText("Client ID"), { target: { value: "bot" } });

    const problem = screen.getByText("Fill in every required field for this profile.");
    ["Client secret", "Token URL"].forEach((label) => {
      expect(screen.getByLabelText(label)).toBeInvalid();
      expect(screen.getByLabelText(label)).toHaveAccessibleDescription(problem.textContent ?? "");
    });
    expect(screen.getByLabelText("Client ID")).toBeValid();
    expect(screen.getByLabelText("Client ID")).not.toHaveAttribute("aria-describedby");
  });

  it("names the default credential with its hint and gives it no remove control", () => {
    render(<DefaultCredentialHeader />);

    expect(screen.getByText("default")).toBeInTheDocument();
    expect(screen.getByText("Used when a key, team or agent hasn't picked one")).toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  it("keeps a revealed secret with its own row when an earlier row is removed", async () => {
    render(<Editable initial={[newProfileDraft(), newProfileDraft()]} />);

    await userEvent.click(screen.getAllByRole("button", { name: "Show password" })[3]);
    await userEvent.click(screen.getByRole("button", { name: "Remove auth profile 1" }));

    expect(screen.getByLabelText("Client secret")).toHaveAttribute("type", "text");
  });
});
