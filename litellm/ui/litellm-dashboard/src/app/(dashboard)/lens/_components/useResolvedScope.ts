import { useTranslation } from "react-i18next";
import { ALL_TEAMS, type InsightScope } from "./insightsRoute";
import { type InsightsRange, type SpendInsights, useTeamPeople } from "./spendInsightsApi";
import { companySubject, personSubject, type Subject, teamSubject } from "./spendInsightsData";

type MembersMessage = "loadingPeople" | "peopleError" | "noPeople" | null;

const membersMessage = (isLoading: boolean, isError: boolean, count: number): MembersMessage => {
  if (isLoading) return "loadingPeople";
  if (isError) return "peopleError";
  return count === 0 ? "noPeople" : null;
};

export interface ResolvedScope {
  company: Subject;
  teams: readonly Subject[];
  members: readonly Subject[];
  membersMessage: MembersMessage;
  openTeam: Subject | null;
  subject: Subject;
  team: Subject | null;
  person: Subject | null;
}

export const useResolvedScope = (
  { data, range, isDemo }: { data: SpendInsights; range: InsightsRange; isDemo: boolean },
  { teamId, personId }: InsightScope,
): ResolvedScope => {
  const { t } = useTranslation();
  const company = companySubject(data, ALL_TEAMS, t("lensSpendInsights.teams.allTeams"));
  const teams = data.by_team.map(teamSubject).toSorted((a, b) => b.spend - a.spend);
  const topTeam = teams.at(0) ?? null;
  const defaultTeam = data.outcomes ? null : topTeam;
  const team = teamId === null ? defaultTeam : teams.find(({ id }) => id === teamId) ?? null;
  const openTeam = team ?? topTeam;
  const { data: people, isLoading, isError } = useTeamPeople(openTeam?.id ?? null, range, isDemo);
  const members = (people ?? []).map(personSubject);
  const person = (team && members.find(({ id }) => id === personId)) ?? null;
  return {
    company,
    teams,
    members,
    membersMessage: membersMessage(isLoading, isError, members.length),
    openTeam,
    subject: person ?? team ?? company,
    team,
    person,
  };
};
