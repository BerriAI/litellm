import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { afterEach, expect, it, vi } from "vitest";

import { LogsTimeRangePicker, type LogsTimeRange } from "./LogsTableToolbar";
import { formatLogsWindow } from "./useLogFilterLogic";

afterEach(() => vi.unstubAllEnvs());

it("submits UTC wall times and preserves the query when switching the input zone", () => {
  vi.stubEnv("TZ", "America/Chicago");
  const onQuery = vi.fn();
  const initialRange: LogsTimeRange = {
    startTime: "2026-12-05T04:00",
    endTime: "2026-12-05T05:00",
    interval: { value: 1, unit: "hours" },
    isCustomDate: true,
  };
  function Picker() {
    const [range, setRange] = useState(initialRange);
    return (
      <LogsTimeRangePicker
        value={range}
        onValueChange={(next) => {
          onQuery(formatLogsWindow(next.startTime, next.endTime, true));
          setRange(next);
        }}
      />
    );
  }
  render(<Picker />);
  const zone = screen.getByRole("combobox", { name: "Input time zone" });
  expect(zone).toHaveValue("local");
  fireEvent.change(zone, { target: { value: "UTC" } });
  expect(screen.getByLabelText("Start Time (UTC)")).toHaveValue("2026-12-05T10:00");
  expect(screen.getByLabelText("End Time (UTC)")).toHaveValue("2026-12-05T11:00");
  fireEvent.change(screen.getByLabelText("Start Time (UTC)"), { target: { value: "2026-03-08T02:30" } });
  expect(onQuery).toHaveBeenLastCalledWith({ start_date: "2026-03-08 02:30:00", end_date: "2026-12-05 11:00:00" });
  expect(screen.getByRole("button", { name: /Mar 8, 2:30 AM.*UTC/ })).toBeInTheDocument();
  fireEvent.change(zone, { target: { value: "local" } });
  expect(screen.getByLabelText("Start Time (Browser local)")).toHaveValue("2026-03-07T20:30");
  expect(screen.getByLabelText("End Time (Browser local)")).toHaveValue("2026-12-05T05:00");
  expect(onQuery).toHaveBeenCalledTimes(1);
});
