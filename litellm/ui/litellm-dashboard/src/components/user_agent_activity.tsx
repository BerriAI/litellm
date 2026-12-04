import { AIToolLogo } from "@/components/shared/AIToolLogo";
import type { ParseKeys } from "i18next";
import React, { useState, useEffect } from "react";
import { useTranslation } from "react-i18next";
import { Bot, Users } from "lucide-react";
import {
  Combobox,
  ComboboxChip,
  ComboboxChips,
  ComboboxChipsInput,
  ComboboxClear,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxItem,
  ComboboxList,
  ComboboxValue,
  useComboboxAnchor,
} from "@/components/ui/combobox";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { BarChart, STACKED_USAGE_PALETTE } from "@/components/shared/charts";
import { ChartSkeleton, Panel, Segmented } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { proxyAdminTierRoles } from "@/utils/roles";
import { userAgentSummaryCall, tagDauCall, tagWauCall, tagMauCall, tagDistinctCall } from "./networking";
import PerUserUsage from "./per_user_usage";
import type { DateRangePickerValue } from "@/components/shared/date_picker_types";

type ActivityView = "active-users" | "per-user";
type ActivePeriod = "dau" | "wau" | "mau";

const VIEW_OPTIONS = [
  { value: "active-users", labelKey: "usage.userAgentActivity.viewOptions.activeUsers" },
  { value: "per-user", labelKey: "usage.userAgentActivity.viewOptions.perUser" },
] as const satisfies readonly { value: ActivityView; labelKey: ParseKeys }[];

const PERIOD_OPTIONS = [
  { value: "dau", label: "DAU" },
  { value: "wau", label: "WAU" },
  { value: "mau", label: "MAU" },
] as const satisfies readonly { value: ActivePeriod; label: string }[];

const SUMMARY_SLOTS = 4;

// New interfaces for the updated API response
interface TagActiveUsersResponse {
  tag: string;
  active_users: number;
  date: string;
  period_start?: string;
  period_end?: string;
}

interface ActiveUsersAnalyticsResponse {
  results: TagActiveUsersResponse[];
}

interface TagSummaryMetrics {
  tag: string;
  unique_users: number;
  total_requests: number;
  successful_requests: number;
  failed_requests: number;
  total_tokens: number;
  total_spend: number;
}

interface TagSummaryResponse {
  results: TagSummaryMetrics[];
}

interface DistinctTagResponse {
  tag: string;
}

// Helper function to extract user agent from tag
const extractUserAgent = (tag: string): string => {
  if (tag.startsWith("User-Agent: ")) {
    return tag.replace("User-Agent: ", "");
  }
  return tag;
};

// Format numbers with K, M abbreviations
const formatAbbreviatedNumber = (value: number, decimalPlaces: number = 0): string => {
  if (value >= 1000000) return (value / 1000000).toFixed(decimalPlaces) + "M";
  if (value >= 1000) return (value / 1000).toFixed(decimalPlaces) + "K";
  return value.toFixed(decimalPlaces);
};

interface ActiveUserChart {
  value: ActivePeriod;
  title: string;
  loading: boolean;
  data: Record<string, unknown>[];
  index: string;
  tags: string[];
}

function ActiveUsersChart({ chart }: { chart: ActiveUserChart }) {
  const { t } = useTranslation();
  if (chart.loading) return <ChartSkeleton className="h-72" />;
  if (chart.tags.length === 0) {
    return (
      <div className="flex h-72 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        {t("usage.userAgentActivity.noActiveUsers")}
      </div>
    );
  }
  return (
    <BarChart
      data={chart.data}
      index={chart.index}
      categories={chart.tags.map(extractUserAgent)}
      colors={STACKED_USAGE_PALETTE}
      valueFormatter={(value: number) => formatAbbreviatedNumber(value)}
      yAxisWidth={48}
      maxBarSize={48}
      showLegend={true}
      stack={true}
      className="h-72"
    />
  );
}

interface UserAgentActivityProps {
  accessToken: string | null;
  userRole: string | null;
  dateValue: DateRangePickerValue;
  onDateChange?: (value: DateRangePickerValue) => void; // Optional - not used anymore
  /** Tags to pre-select, e.g. an agent's user-agent tags when opened from the Overview's Top agents. */
  initialTags?: readonly string[];
  selectedTags?: readonly string[];
  onSelectedTagsChange?: (tags: readonly string[]) => void;
}

const UserAgentActivity: React.FC<UserAgentActivityProps> = ({
  accessToken,
  userRole,
  dateValue,
  onDateChange,
  initialTags,
  selectedTags: selectedTagsProp,
  onSelectedTagsChange,
}) => {
  const { t } = useTranslation();
  const anchor = useComboboxAnchor();
  // Maximum number of categories to show in charts to prevent color palette overflow
  const MAX_CATEGORIES = 10;

  // Separate state for each endpoint
  const [dauData, setDauData] = useState<ActiveUsersAnalyticsResponse>({ results: [] });
  const [wauData, setWauData] = useState<ActiveUsersAnalyticsResponse>({ results: [] });
  const [mauData, setMauData] = useState<ActiveUsersAnalyticsResponse>({ results: [] });
  const [summaryData, setSummaryData] = useState<TagSummaryResponse>({ results: [] });

  const [userAgentFilter] = useState<string>("");

  // Tag filtering state
  const [availableTags, setAvailableTags] = useState<string[]>([]);
  const [localSelectedTags, setLocalSelectedTags] = useState<string[]>(() => [...(initialTags ?? [])]);
  const selectedTags = selectedTagsProp ?? localSelectedTags;
  const updateSelectedTags = (next: string[]) => {
    if (onSelectedTagsChange) {
      onSelectedTagsChange(next);
      return;
    }
    setLocalSelectedTags(next);
  };
  const [tagsLoading, setTagsLoading] = useState(false);

  // Separate loading states for each endpoint
  const [dauLoading, setDauLoading] = useState(false);
  const [wauLoading, setWauLoading] = useState(false);
  const [mauLoading, setMauLoading] = useState(false);
  const [summaryLoading, setSummaryLoading] = useState(false);

  const [activityView, setActivityView] = useState<ActivityView>("active-users");
  const [period, setPeriod] = useState<ActivePeriod>("dau");

  // Use today's date as the end date for all API calls
  const today = new Date();

  const fetchAvailableTags = async () => {
    if (!accessToken) return;

    setTagsLoading(true);
    try {
      const data = await tagDistinctCall(accessToken);
      setAvailableTags(data.results.map((item: DistinctTagResponse) => item.tag));
    } catch (error) {
      console.error("Failed to fetch available tags:", error);
    } finally {
      setTagsLoading(false);
    }
  };

  const fetchDauData = async () => {
    if (!accessToken) return;

    setDauLoading(true);
    try {
      const data = await tagDauCall(
        accessToken,
        today,
        userAgentFilter || undefined,
        selectedTags.length > 0 ? [...selectedTags] : undefined,
      );
      setDauData(data);
    } catch (error) {
      console.error("Failed to fetch DAU data:", error);
    } finally {
      setDauLoading(false);
    }
  };

  const fetchWauData = async () => {
    if (!accessToken) return;

    setWauLoading(true);
    try {
      const data = await tagWauCall(
        accessToken,
        today,
        userAgentFilter || undefined,
        selectedTags.length > 0 ? [...selectedTags] : undefined,
      );
      setWauData(data);
    } catch (error) {
      console.error("Failed to fetch WAU data:", error);
    } finally {
      setWauLoading(false);
    }
  };

  const fetchMauData = async () => {
    if (!accessToken) return;

    setMauLoading(true);
    try {
      const data = await tagMauCall(
        accessToken,
        today,
        userAgentFilter || undefined,
        selectedTags.length > 0 ? [...selectedTags] : undefined,
      );
      setMauData(data);
    } catch (error) {
      console.error("Failed to fetch MAU data:", error);
    } finally {
      setMauLoading(false);
    }
  };

  const fetchSummaryData = async () => {
    if (!accessToken || !dateValue.from || !dateValue.to) return;

    setSummaryLoading(true);
    try {
      // Per-tool totals are proxy-admin-only and cannot be narrowed by User-Agent tags, so a selected
      // client or any other viewer gets the tag summary instead.
      const byTool = userRole !== null && proxyAdminTierRoles.includes(userRole) ? ("ai-tools" as const) : undefined;
      const filter = selectedTags.length > 0 ? selectedTags : byTool;
      const summary = await userAgentSummaryCall(accessToken, dateValue.from, dateValue.to, filter);
      setSummaryData(summary);
    } catch (error) {
      console.error("Failed to fetch user agent summary data:", error);
    } finally {
      setSummaryLoading(false);
    }
  };

  // Effect to fetch available tags on mount
  useEffect(() => {
    fetchAvailableTags();
  }, [accessToken]);

  // Effect for DAU/WAU/MAU data (independent of date picker)
  useEffect(() => {
    if (!accessToken) return;

    const timeoutId = setTimeout(() => {
      fetchDauData();
      fetchWauData();
      fetchMauData();
    }, 50);

    return () => clearTimeout(timeoutId);
  }, [accessToken, userAgentFilter, selectedTags]);

  // Effect for summary data (depends on date picker)
  useEffect(() => {
    if (!dateValue.from || !dateValue.to) return;

    const timeoutId = setTimeout(() => {
      fetchSummaryData();
    }, 50);

    return () => clearTimeout(timeoutId);
  }, [accessToken, dateValue, selectedTags]);

  // Helper function to truncate user agent name (used with Ant Design Tooltip)
  const truncateUserAgent = (userAgent: string): string => {
    if (userAgent.length > 15) {
      return userAgent.substring(0, 15) + "...";
    }
    return userAgent;
  };

  // Get all user agents for each chart type based on their specific data
  const getAllTagsForData = (data: TagActiveUsersResponse[]) => {
    // Aggregate total active users per tag
    const tagTotals = data.reduce(
      (acc, item) => {
        acc[item.tag] = (acc[item.tag] || 0) + item.active_users;
        return acc;
      },
      {} as Record<string, number>,
    );

    // Sort by total active users and return all tags
    return Object.entries(tagTotals)
      .sort(([, a], [, b]) => b - a)
      .map(([tag]) => tag);
  };

  const allDauTags = getAllTagsForData(dauData.results).slice(0, MAX_CATEGORIES);
  const allWauTags = getAllTagsForData(wauData.results).slice(0, MAX_CATEGORIES);
  const allMauTags = getAllTagsForData(mauData.results).slice(0, MAX_CATEGORIES);

  // Prepare daily chart data (DAU) - always show last 7 days
  const generateDailyChartData = () => {
    const chartData: any[] = [];
    const endDate = new Date();

    // Generate all 7 days
    for (let i = 6; i >= 0; i--) {
      const date = new Date(endDate);
      date.setDate(date.getDate() - i);
      const dateStr = date.toISOString().split("T")[0]; // YYYY-MM-DD format

      const dayEntry: any = { date: dateStr };

      // Initialize all user agents to 0
      allDauTags.forEach((tag) => {
        const userAgent = extractUserAgent(tag);
        dayEntry[userAgent] = 0;
      });

      chartData.push(dayEntry);
    }

    // Fill in actual data
    dauData.results.forEach((item) => {
      const userAgent = extractUserAgent(item.tag);
      const dayEntry = chartData.find((d) => d.date === item.date);
      if (dayEntry) {
        dayEntry[userAgent] = item.active_users;
      }
    });

    return chartData;
  };

  const dailyChartData = generateDailyChartData();

  // Prepare weekly chart data (WAU) - always show all 7 weeks
  const generateWeeklyChartData = () => {
    const chartData: any[] = [];

    // Generate all 7 weeks (Week 1 through Week 7)
    for (let weekNum = 1; weekNum <= 7; weekNum++) {
      const weekEntry: any = { week: t("usage.userAgentActivity.weekLabel", { number: weekNum }) };

      // Initialize all user agents to 0
      allWauTags.forEach((tag) => {
        const userAgent = extractUserAgent(tag);
        weekEntry[userAgent] = 0;
      });

      chartData.push(weekEntry);
    }

    // Fill in actual data
    wauData.results.forEach((item) => {
      const userAgent = extractUserAgent(item.tag);
      // Extract week number from the date field (e.g., "Week 1 (Jul 27)" -> "Week 1")
      const weekMatch = item.date.match(/Week (\d+)/);
      if (weekMatch) {
        const weekLabel = t("usage.userAgentActivity.weekLabel", { number: weekMatch[1] });
        const weekEntry = chartData.find((d) => d.week === weekLabel);
        if (weekEntry) {
          weekEntry[userAgent] = item.active_users;
        }
      }
    });

    return chartData;
  };

  const weeklyChartData = generateWeeklyChartData();

  // Prepare monthly chart data (MAU) - always show all 7 months
  const generateMonthlyChartData = () => {
    const chartData: any[] = [];

    // Generate all 7 months (Month 1 through Month 7)
    for (let monthNum = 1; monthNum <= 7; monthNum++) {
      const monthEntry: any = { month: t("usage.userAgentActivity.monthLabel", { number: monthNum }) };

      // Initialize all user agents to 0
      allMauTags.forEach((tag) => {
        const userAgent = extractUserAgent(tag);
        monthEntry[userAgent] = 0;
      });

      chartData.push(monthEntry);
    }

    // Fill in actual data
    mauData.results.forEach((item) => {
      const userAgent = extractUserAgent(item.tag);
      // Extract month number from the date field (e.g., "Month 1 (Jul)" -> "Month 1")
      const monthMatch = item.date.match(/Month (\d+)/);
      if (monthMatch) {
        const monthLabel = t("usage.userAgentActivity.monthLabel", { number: monthMatch[1] });
        const monthEntry = chartData.find((d) => d.month === monthLabel);
        if (monthEntry) {
          monthEntry[userAgent] = item.active_users;
        }
      }
    });

    return chartData;
  };

  const monthlyChartData = generateMonthlyChartData();

  const activeUserCharts: readonly ActiveUserChart[] = [
    {
      value: "dau",
      title: t("usage.userAgentActivity.charts.dau"),
      loading: dauLoading,
      data: dailyChartData,
      index: "date",
      tags: allDauTags,
    },
    {
      value: "wau",
      title: t("usage.userAgentActivity.charts.wau"),
      loading: wauLoading,
      data: weeklyChartData,
      index: "week",
      tags: allWauTags,
    },
    {
      value: "mau",
      title: t("usage.userAgentActivity.charts.mau"),
      loading: mauLoading,
      data: monthlyChartData,
      index: "month",
      tags: allMauTags,
    },
  ];

  const summaryRows = (summaryData.results || []).slice(0, SUMMARY_SLOTS);

  return (
    <div className="grid gap-3">
      <Panel
        icon={Bot}
        title={t("usage.userAgentActivity.summary.title")}
        subtitle={t("usage.userAgentActivity.summary.subtitle")}
        action={
          <div className="flex w-full items-center gap-2 sm:w-96">
            <label className="shrink-0 text-xs text-muted-foreground">
              {t("usage.userAgentActivity.filter.label")}
            </label>
            <Combobox multiple items={availableTags} value={[...selectedTags]} onValueChange={updateSelectedTags}>
              <ComboboxChips render={<div ref={anchor} />} className="min-w-0 flex-1" aria-busy={tagsLoading}>
                <ComboboxValue>
                  {(selected: string[]) =>
                    selected.map((tag) => (
                      <ComboboxChip key={tag} aria-label={extractUserAgent(tag)}>
                        <AIToolLogo userAgent={extractUserAgent(tag)} />
                        {truncateUserAgent(extractUserAgent(tag))}
                      </ComboboxChip>
                    ))
                  }
                </ComboboxValue>
                <ComboboxChipsInput
                  placeholder={t("usage.userAgentActivity.filter.placeholder")}
                  aria-label={t("usage.userAgentActivity.filter.placeholder")}
                />
                {selectedTags.length > 0 && <ComboboxClear aria-label={t("usage.userAgentActivity.filter.clear")} />}
              </ComboboxChips>
              <ComboboxContent anchor={anchor}>
                <ComboboxEmpty>{t("usage.userAgentActivity.filter.empty")}</ComboboxEmpty>
                <ComboboxList>
                  {(tag: string) => {
                    const userAgent = extractUserAgent(tag);
                    return (
                      <ComboboxItem key={tag} value={tag} title={userAgent}>
                        <AIToolLogo userAgent={userAgent} />
                        {userAgent.length > 50 ? `${userAgent.substring(0, 50)}...` : userAgent}
                      </ComboboxItem>
                    );
                  }}
                </ComboboxList>
              </ComboboxContent>
            </Combobox>
          </div>
        }
      >
        {summaryLoading ? (
          <ChartSkeleton className="h-32" />
        ) : (
          <div className="grid grid-cols-1 overflow-hidden rounded-lg border sm:grid-cols-2 lg:grid-cols-4 lg:divide-x">
            {summaryRows.map((tag, index) => {
              const userAgent = extractUserAgent(tag.tag);
              return (
                <SummaryCell
                  key={index}
                  name={
                    <Tooltip>
                      <TooltipTrigger
                        render={
                          <h4 className="truncate text-sm font-medium text-foreground">
                            {truncateUserAgent(userAgent)}
                          </h4>
                        }
                      />
                      <TooltipContent side="top">{userAgent}</TooltipContent>
                    </Tooltip>
                  }
                  successRequests={formatAbbreviatedNumber(tag.successful_requests)}
                  totalTokens={formatAbbreviatedNumber(tag.total_tokens)}
                  totalCost={`$${formatAbbreviatedNumber(tag.total_spend, 4)}`}
                />
              );
            })}
            {Array.from({ length: Math.max(0, SUMMARY_SLOTS - summaryRows.length) }).map((_, index) => (
              <SummaryCell
                key={`empty-${index}`}
                name={
                  <h4 className="truncate text-sm font-medium text-muted-foreground">
                    {t("usage.userAgentActivity.summary.noData")}
                  </h4>
                }
                successRequests="-"
                totalTokens="-"
                totalCost="-"
              />
            ))}
          </div>
        )}
      </Panel>

      {/* DAU/WAU/MAU vs Per User Usage. Every view stays mounted so switching does not reset its state. */}
      <Panel
        icon={Users}
        title={
          activityView === "active-users"
            ? t("usage.userAgentActivity.activity.activeUsersTitle")
            : t("usage.userAgentActivity.activity.perUserTitle")
        }
        subtitle={
          activityView === "active-users"
            ? t("usage.userAgentActivity.activity.activeUsersSubtitle")
            : t("usage.userAgentActivity.activity.perUserSubtitle")
        }
        action={
          <>
            {activityView === "active-users" && (
              <Segmented
                label={t("usage.userAgentActivity.activity.periodLabel")}
                value={period}
                options={PERIOD_OPTIONS}
                onChange={setPeriod}
              />
            )}
            <Segmented
              label={t("usage.userAgentActivity.activity.viewLabel")}
              value={activityView}
              options={VIEW_OPTIONS.map(({ value, labelKey }) => ({ value, label: t(labelKey) }))}
              onChange={setActivityView}
            />
          </>
        }
      >
        <div hidden={activityView !== "active-users"}>
          {activeUserCharts.map((chart) => (
            <div key={chart.value} hidden={period !== chart.value}>
              <h4 className="mb-2 text-xs text-muted-foreground">{chart.title}</h4>
              <ActiveUsersChart chart={chart} />
            </div>
          ))}
        </div>
        <div hidden={activityView !== "per-user"}>
          <PerUserUsage
            accessToken={accessToken}
            selectedTags={selectedTags}
            formatAbbreviatedNumber={formatAbbreviatedNumber}
          />
        </div>
      </Panel>
    </div>
  );
};

function SummaryCell({
  name,
  successRequests,
  totalTokens,
  totalCost,
}: {
  name: React.ReactNode;
  successRequests: string;
  totalTokens: string;
  totalCost: string;
}) {
  const { t } = useTranslation();
  const rows = [
    { label: t("usage.userAgentActivity.summary.successRequests"), value: successRequests },
    { label: t("usage.userAgentActivity.summary.totalTokens"), value: totalTokens },
    { label: t("usage.userAgentActivity.summary.totalCost"), value: totalCost },
  ];
  return (
    <div className="min-w-0 border-b px-4 py-3.5 last:border-b-0 lg:border-b-0">
      {name}
      <dl className="mt-3 grid gap-1.5">
        {rows.map((row) => (
          <div key={row.label} className="flex items-baseline justify-between gap-3">
            <dt className="text-xs text-muted-foreground">{row.label}</dt>
            <dd className="text-sm font-semibold tracking-tight tabular-nums text-foreground">{row.value}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

export default UserAgentActivity;
