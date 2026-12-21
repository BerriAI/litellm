"use client";

import moment from "moment";
import { CalendarDays } from "lucide-react";
import { type ComponentProps, useState } from "react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/cva.config";

import { useRequestLogTimeZone } from "./RequestLogTimeZone";
import type { DateCellTimeZone } from "@/components/shared/table_cells/date_cell";
import { QUICK_SELECT_OPTIONS } from "../constants";
import { getTimeRangeDisplay } from "./timeRange";

const DATETIME_LOCAL_FORMAT = "YYYY-MM-DDTHH:mm";

export interface LogsTimeRange {
  startTime: string;
  endTime: string;
  isCustomDate: boolean;
  interval: { value: number; unit: string };
}

const relativeTimeRange = (interval: LogsTimeRange["interval"]): LogsTimeRange => ({
  startTime: moment()
    .subtract(interval.value, interval.unit as moment.unitOfTime.DurationConstructor)
    .format(DATETIME_LOCAL_FORMAT),
  endTime: moment().format(DATETIME_LOCAL_FORMAT),
  isCustomDate: false,
  interval,
});

export const defaultLogsTimeRange = (): LogsTimeRange => relativeTimeRange({ value: 24, unit: "hours" });

export function LogsToolbar({ className, ...props }: ComponentProps<"div">) {
  return <div className={cn("flex flex-wrap items-center gap-2", className)} {...props} />;
}

interface LogsTimeRangePickerProps {
  onTimeZoneChange: (zone: DateCellTimeZone) => void;
  value: LogsTimeRange;
  onValueChange: (value: LogsTimeRange) => void;
}

export function LogsTimeRangePicker({ value, onValueChange, onTimeZoneChange }: LogsTimeRangePickerProps) {
  const { t, i18n } = useTranslation();
  const [open, setOpen] = useState(false);
  const utc = useRequestLogTimeZone() === "UTC";
  const zoneLabel = utc ? "UTC" : t("logs.request.toolbar.browserLocal");
  const inputValue = (instant: string) => {
    if (!instant) return "";
    const date = moment(instant);
    return (utc ? date.utc() : date).format(DATETIME_LOCAL_FORMAT);
  };
  const readInput = (wallTime: string) =>
    utc && wallTime ? moment.utc(wallTime, DATETIME_LOCAL_FORMAT, true).toISOString() : wallTime;

  const selectedOption = QUICK_SELECT_OPTIONS.find(
    (option) => option.value === value.interval.value && option.unit === value.interval.unit,
  );
  const displayLabel = value.isCustomDate
    ? getTimeRangeDisplay(true, value.startTime, value.endTime, { t, language: i18n.language, utc })
    : selectedOption && t(selectedOption.labelKey);

  return (
    <>
      <Popover open={open} onOpenChange={setOpen}>
        <PopoverTrigger
          render={
            <Button variant="outline" size="sm" className="gap-2">
              <CalendarDays className="size-4" />
              {displayLabel}
              {value.isCustomDate && ` (${zoneLabel})`}
            </Button>
          }
        />
        <PopoverContent align="start" className="w-64 p-2">
          <div className="space-y-1">
            {QUICK_SELECT_OPTIONS.map((option) => (
              <Button
                key={option.labelKey}
                variant="ghost"
                className="w-full justify-start font-normal"
                onClick={() => {
                  onValueChange(relativeTimeRange({ value: option.value, unit: option.unit }));
                  setOpen(false);
                }}
              >
                {t(option.labelKey)}
              </Button>
            ))}
            <div className="my-2 border-t" />
            <Button
              variant="ghost"
              className="w-full justify-start font-normal"
              onClick={() => onValueChange({ ...value, isCustomDate: !value.isCustomDate })}
            >
              {t("logs.request.toolbar.customRange")}
            </Button>
          </div>
        </PopoverContent>
      </Popover>

      <select
        aria-label={t("logs.request.toolbar.timeZone")}
        value={utc ? "UTC" : "local"}
        onChange={(event) => onTimeZoneChange(event.target.value === "UTC" ? "UTC" : "local")}
        className="rounded-md border bg-background px-2 py-1 text-sm"
      >
        <option value="local">{t("logs.request.toolbar.browserLocal")}</option>
        <option value="UTC">UTC</option>
      </select>
      {value.isCustomDate && (
        <div className="flex flex-wrap items-center gap-2">
          <Input
            type="datetime-local"
            className="w-auto"
            aria-label={`${t("logs.detail.metrics.startTime")} (${zoneLabel})`}
            value={inputValue(value.startTime)}
            onChange={(event) => onValueChange({ ...value, startTime: readInput(event.target.value) })}
          />
          <span className="text-sm text-muted-foreground">{t("logs.request.toolbar.rangeSeparator")}</span>
          <Input
            type="datetime-local"
            className="w-auto"
            aria-label={`${t("logs.detail.metrics.endTime")} (${zoneLabel})`}
            value={inputValue(value.endTime)}
            onChange={(event) => onValueChange({ ...value, endTime: readInput(event.target.value) })}
          />
        </div>
      )}
    </>
  );
}

export function LogsToolbarSwitch({ label, ...props }: ComponentProps<typeof Switch> & { label: string }) {
  return (
    <div className="flex items-center gap-2">
      <span className="text-sm font-medium">{label}</span>
      <Switch aria-label={label} {...props} />
    </div>
  );
}
