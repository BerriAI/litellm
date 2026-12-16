import { renderWithProviders, screen } from "../../../tests/test-utils";
import userEvent from "@testing-library/user-event";
import i18next from "i18next";
import { I18nextProvider } from "react-i18next";
import { describe, expect, it, vi } from "vitest";
import en from "@/i18n/locales/en.json";
import zh from "@/i18n/locales/zh-CN.json";
import ExportTypeSelector from "./ExportTypeSelector";

describe("ExportTypeSelector", () => {
  it("should render", () => {
    renderWithProviders(<ExportTypeSelector value="daily" onChange={vi.fn()} entityType="team" />);
    expect(screen.getByText("Export type")).toBeInTheDocument();
  });

  it("should display entity type in radio labels", () => {
    renderWithProviders(<ExportTypeSelector value="daily" onChange={vi.fn()} entityType="team" />);
    expect(screen.getByText(/Day-by-day breakdown by team$/)).toBeInTheDocument();
    expect(screen.getByText(/Day-by-day breakdown by team and key/)).toBeInTheDocument();
    expect(screen.getByText(/Day-by-day by team and model$/)).toBeInTheDocument();
    expect(screen.getByText(/Day-by-day by team and model group$/)).toBeInTheDocument();
  });

  it("should display the correct entity type for different entities", () => {
    renderWithProviders(<ExportTypeSelector value="daily" onChange={vi.fn()} entityType="organization" />);
    expect(screen.getByText(/Day-by-day breakdown by organization$/)).toBeInTheDocument();
  });

  it("localizes the entity name inside the export scope", async () => {
    const i18n = i18next.createInstance();
    await i18n.init({ lng: "zh-CN", resources: { en: { translation: en }, "zh-CN": { translation: zh } } });
    renderWithProviders(
      <I18nextProvider i18n={i18n}>
        <ExportTypeSelector value="daily" onChange={vi.fn()} entityType="user" />
      </I18nextProvider>,
    );

    expect(screen.getByText("按用户的逐日明细")).toBeInTheDocument();
    expect(screen.getByText("每个用户的每日指标")).toBeInTheDocument();
  });

  it("should call onChange when a radio option is selected", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    renderWithProviders(<ExportTypeSelector value="daily" onChange={onChange} entityType="team" />);
    await user.click(screen.getByRole("radio", { name: /Day-by-day breakdown by team and key/i }));
    expect(onChange).toHaveBeenCalledWith("daily_with_keys");
  });

  it("should have the correct radio checked", () => {
    renderWithProviders(<ExportTypeSelector value="daily_with_models" onChange={vi.fn()} entityType="team" />);
    expect(screen.getByRole("radio", { name: /Day-by-day by team and model Daily/i })).toBeChecked();
  });

  it("should call onChange with daily_with_model_groups when the model group scope is selected", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    renderWithProviders(<ExportTypeSelector value="daily" onChange={onChange} entityType="user" />);

    await user.click(screen.getByRole("radio", { name: /Day-by-day by user and model group/i }));

    expect(onChange).toHaveBeenCalledWith("daily_with_model_groups");
  });

  it("should offer the per-user scope for teams and call onChange with daily_with_users", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    renderWithProviders(<ExportTypeSelector value="daily" onChange={onChange} entityType="team" />);

    const option = screen.getByRole("radio", { name: /Day-by-day breakdown by team and user/i });
    await user.click(option);

    expect(onChange).toHaveBeenCalledWith("daily_with_users");
    expect(screen.getByText("Daily metrics for each team, split by key owner")).toBeInTheDocument();
  });

  it("should hide the per-user scope for user exports while keeping the other scopes", () => {
    renderWithProviders(<ExportTypeSelector value="daily" onChange={vi.fn()} entityType="user" />);

    expect(screen.queryByRole("radio", { name: /and user/i })).not.toBeInTheDocument();
    expect(
      screen.getByRole("radio", { name: /Day-by-day breakdown by user Daily metrics for each user$/i }),
    ).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Day-by-day breakdown by user and key/i })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Day-by-day by user and model Daily/i })).toBeInTheDocument();
  });

  it("should offer the per-user scope for tags", () => {
    renderWithProviders(<ExportTypeSelector value="daily" onChange={vi.fn()} entityType="tag" />);

    expect(screen.getByRole("radio", { name: /Day-by-day breakdown by tag and user/i })).toBeInTheDocument();
  });
});
