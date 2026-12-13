import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { apiClient } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { toast } from "@/lib/toast";
import type { components } from "@/lib/http/schema";

type RefreshSchedule = components["schemas"]["SkillHubRefreshSchedule"];

const SCHEDULE_PATH = "/skill-hub/refresh-schedule";
const MAX_HOURS = 168;
const DEFAULT_HOURS = 6;

export const parseRefreshHours = (value: string): number | null => {
  const hours = Number(value);
  return /^\d+$/.test(value.trim()) && hours >= 1 && hours <= MAX_HOURS ? hours : null;
};

export function SkillRefreshSchedule({ accessToken }: { accessToken: string }) {
  const { t, i18n } = useTranslation();
  const queryClient = useQueryClient();
  const queryKey = ["skill-hub", "refresh-schedule", accessToken];
  const [typedHours, setHours] = useState<string | null>(null);
  const schedule = useQuery({
    queryKey,
    queryFn: () => apiClient.get<RefreshSchedule>(SCHEDULE_PATH, { accessToken }),
  });
  const hours = typedHours ?? String(schedule.data?.interval_hours ?? DEFAULT_HOURS);
  const parsedHours = parseRefreshHours(hours);
  const save = useMutation({
    mutationFn: (interval: number | null) =>
      interval === null
        ? apiClient.delete<RefreshSchedule>(SCHEDULE_PATH, { accessToken })
        : apiClient.post<RefreshSchedule>(SCHEDULE_PATH, { accessToken, body: { interval_hours: interval } }),
    onSuccess: (saved) => {
      queryClient.setQueryData(queryKey, saved);
      toast.success(
        saved.scheduled
          ? t("skills.autoRefresh.toasts.scheduled", { hours: saved.interval_hours })
          : t("skills.autoRefresh.toasts.cancelled"),
      );
    },
    onError: () => toast.error(t("skills.autoRefresh.toasts.failed")),
  });
  const current = schedule.data;
  const when = (value: string | null | undefined) =>
    value ? new Date(value).toLocaleString(i18n.language) : t("skills.autoRefresh.never");

  return (
    <section aria-label={t("skills.autoRefresh.title")} className="my-4 rounded-md border p-4">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-2xl">
          <h2 className="text-sm font-medium">{t("skills.autoRefresh.title")}</h2>
          <p className="mt-1 text-sm text-muted-foreground">{t("skills.autoRefresh.description")}</p>
          {schedule.isError && (
            <p role="alert" className="mt-2 text-sm text-destructive">
              {t("skills.autoRefresh.loadFailed")}
            </p>
          )}
          {current && (
            <p className="mt-2 text-sm">
              {current.scheduled
                ? t("skills.autoRefresh.scheduledEvery", {
                    hours: current.interval_hours,
                    lastRun: when(current.last_run),
                    nextRun: current.next_run ? when(current.next_run) : t("skills.autoRefresh.soon"),
                  })
                : t("skills.autoRefresh.notScheduled")}
            </p>
          )}
          {current?.last_result && (
            <div className="mt-2 text-sm text-muted-foreground">
              <p>
                {t("skills.autoRefresh.lastResult", {
                  refreshed: current.last_result.refreshed.length,
                  unchanged: current.last_result.unchanged.length,
                  skipped: current.last_result.skipped.length,
                })}
              </p>
              <ul className="mt-1 list-disc pl-5">
                {current.last_result.skipped.map((skip) => (
                  <li key={skip.name}>
                    {skip.name}: {skip.reason}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
        <div className="flex items-end gap-2">
          <div>
            <Label htmlFor="skill-refresh-hours">{t("skills.autoRefresh.intervalLabel")}</Label>
            <Input
              id="skill-refresh-hours"
              className="mt-1 w-28"
              inputMode="numeric"
              value={hours}
              aria-invalid={parsedHours === null}
              onChange={(event) => setHours(event.target.value)}
            />
          </div>
          <Button disabled={parsedHours === null || save.isPending} onClick={() => save.mutate(parsedHours)}>
            {t("skills.autoRefresh.schedule")}
          </Button>
          {current?.scheduled && (
            <Button variant="outline" disabled={save.isPending} onClick={() => save.mutate(null)}>
              {t("skills.autoRefresh.cancel")}
            </Button>
          )}
        </div>
      </div>
    </section>
  );
}

export const AdminSkillRefreshSchedule = ({
  accessToken,
  isAdmin,
}: {
  accessToken: string | null;
  isAdmin: boolean;
}) => (isAdmin && accessToken ? <SkillRefreshSchedule accessToken={accessToken} /> : null);
