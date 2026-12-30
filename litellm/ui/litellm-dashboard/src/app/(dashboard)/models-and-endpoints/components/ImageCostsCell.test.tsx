import { render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { expect, it, vi } from "vitest";
import { ImageCostsCell } from "./ImageCostsCell";

vi.mock("@/components/shared/table_cells/cell_tooltip", () => ({
  CellTooltip: ({ trigger, content }: { trigger: ReactNode; content: ReactNode }) => (
    <>
      {trigger}
      {content}
    </>
  ),
}));

const model = {
  id: "example",
  created_at: "",
  updated_at: "",
  created_by: "",
  team_id: "",
  db_model: true,
  access_groups: null,
  mode: "image_generation",
  input_cost_per_token: 0,
  output_cost_per_token: 0,
};
const tiered = {
  ...model,
  input_cost_per_image: 0.00123456,
  output_cost_per_image_2K: 0.09,
  output_cost_per_image_1K: 0.012345,
  provider_specific_entry: { volcengine_image: { free_input_images: 1, layer_output_cost_per_image_1K: 0.006 } },
};

it("summarizes output tiers separately from reference and layer prices", () => {
  render(<ImageCostsCell info={tiered} />);
  expect(screen.getByText("$0.0123 – $0.09")).toBeInTheDocument();
  expect(screen.getByText("$0.00123456")).toBeInTheDocument();
  expect(screen.getByText("$0.012345")).toBeInTheDocument();
  expect(screen.getByText("Layer 1K")).toBeInTheDocument();
  expect(screen.getByText("Free input images: 1")).toBeInTheDocument();
});

it("keeps a zero deployment rate instead of the shared tiers", () => {
  render(
    <ImageCostsCell info={{ ...tiered, output_cost_per_image: 0, pricing_overrides: ["output_cost_per_image"] }} />,
  );
  expect(screen.getAllByText("$0")).toHaveLength(2);
  expect(screen.getByText("Custom pricing")).toBeInTheDocument();
  expect(screen.queryByText(/1K|2K/)).not.toBeInTheDocument();
});

it("shows text and image token prices per million", () => {
  render(
    <ImageCostsCell
      info={{
        ...model,
        input_cost_per_token: 0.000002,
        input_cost_per_image_token: 0.000003,
        output_cost_per_image_token: 0.000004,
      }}
    />,
  );
  expect(screen.getByText("$2")).toBeInTheDocument();
  expect(screen.getByText("$3")).toBeInTheDocument();
  expect(screen.getAllByText("$4")).toHaveLength(2);
  expect(screen.getAllByText("Per 1M tokens")).toHaveLength(2);
});

it("does not mistake placeholder token zeros for free image generation", () => {
  render(<ImageCostsCell info={model} />);
  expect(screen.getByText("Not configured")).toBeInTheDocument();
});
