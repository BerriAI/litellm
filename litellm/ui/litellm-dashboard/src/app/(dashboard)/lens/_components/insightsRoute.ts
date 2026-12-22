import { parseAsString, useQueryStates } from "nuqs";

export const ALL_TEAMS = "all";

const scopeParsers = {
  insight_team: parseAsString,
  insight_person: parseAsString,
  insight_task: parseAsString,
};

export interface InsightScope {
  teamId: string | null;
  personId: string | null;
  task: string | null;
}

export type SelectScope = (scope: { teamId: string; personId?: string | null; task?: string | null }) => void;

export const useInsightScope = (): readonly [InsightScope, SelectScope] => {
  const [params, setParams] = useQueryStates(scopeParsers);
  const scope = { teamId: params.insight_team, personId: params.insight_person, task: params.insight_task };
  const select: SelectScope = ({ teamId, personId = null, task = null }) =>
    void setParams({ insight_team: teamId, insight_person: personId, insight_task: task });
  return [scope, select] as const;
};
