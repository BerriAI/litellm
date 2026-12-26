import Papa from "papaparse";

import type { components } from "@/lib/http/schema";

export type TeamSpend = components["schemas"]["VSCodeCopilotTeamSpend"];

export const teamName = (row: TeamSpend): string | null => row.team_alias || row.team_id || null;

export const shareOfSpend = (spend: number, totalSpend: number): number => (totalSpend > 0 ? spend / totalSpend : 0);

export const teamSpendTotals = (rows: readonly TeamSpend[]) => ({
  spend: rows.reduce((sum, row) => sum + row.spend, 0),
  requests: rows.reduce((sum, row) => sum + row.requests, 0),
  teams: rows.filter((row) => row.team_id).length,
});

export const teamSpendCsv = (rows: readonly TeamSpend[]): string =>
  Papa.unparse(
    {
      fields: ["team_id", "team_alias", "developers", "requests", "spend_usd"],
      data: rows.map((row) => [row.team_id ?? "", row.team_alias ?? "", row.developers, row.requests, row.spend]),
    },
    { escapeFormulae: true },
  );
