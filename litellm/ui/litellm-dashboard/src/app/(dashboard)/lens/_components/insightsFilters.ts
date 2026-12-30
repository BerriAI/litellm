import { useQueryStates } from "nuqs";
import { insightsFilterParsers, insightsSelectionParsers } from "@/components/lens/lensUrlState";
import { FACETS, type Facet, type FacetFilters, type Period, type RowSelection } from "./insightsTypes";

export const NO_FACETS: FacetFilters = {
  organization: [],
  team: [],
  project: [],
  user: [],
  client: [],
  model: [],
};

export const hasFacets = (facets: FacetFilters): boolean => FACETS.some((facet) => facets[facet].length > 0);

export interface InsightsFilters {
  period: Period | null;
  facets: FacetFilters;
  setPeriod: (period: Period) => void;
  setFacet: (facet: Facet, values: readonly string[]) => void;
  clear: () => void;
}

export const useInsightsFilters = (): InsightsFilters => {
  const [{ date_from: start, date_to: end, ...facets }, setParams] = useQueryStates(insightsFilterParsers);
  return {
    period: start && end && start <= end ? { start, end } : null,
    facets,
    setPeriod: (period) => void setParams({ date_from: period.start, date_to: period.end }),
    setFacet: (facet, values) => void setParams({ [facet]: values.length > 0 ? [...values] : null }),
    clear: () => void setParams(null),
  };
};

export interface InsightsSelection {
  row: RowSelection | null;
  task: string | null;
  selectRow: (row: RowSelection) => void;
  selectTask: (task: string | null) => void;
}

export const useInsightsSelection = (): InsightsSelection => {
  const [params, setParams] = useQueryStates(insightsSelectionParsers);
  return {
    row: params.selected_team ? { teamId: params.selected_team, personId: params.selected_user } : null,
    task: params.selected_task,
    selectRow: ({ teamId, personId }) =>
      void setParams({ selected_team: teamId, selected_user: personId, selected_task: null }),
    selectTask: (task) => void setParams({ selected_task: task }),
  };
};

export const shareLink = (href: string, period: Period): string => {
  const url = new URL(href);
  url.searchParams.set("date_from", period.start);
  url.searchParams.set("date_to", period.end);
  return url.toString();
};
