import { useTranslation } from "react-i18next";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useSourceName } from "./DiscoveredSource";
import type { DiscoveredAgent, Registration, Source } from "./discoveryTypes";

const identity = (row: DiscoveredAgent) => JSON.stringify([row.source_id, row.external_id]);

function useRegistrationLabel(conflicted: boolean) {
  const { t } = useTranslation();
  return ({ status, agents, reason }: Registration) => {
    const names = agents
      .map(({ name, version }) => (version ? t("agents.discovery.versioned", { name, version }) : name))
      .join(t("agents.discovery.listSeparator"));
    if (status === "registered") return t("agents.discovery.registeredAs", { names });
    if (reason) return t(`agents.discovery.reason.${reason}`, { names });
    // After a snapshot conflict the rows are old, so an absent match proves nothing.
    return t(conflicted ? "agents.discovery.unknown" : "agents.discovery.notRegistered");
  };
}

interface DiscoveredTableProps {
  rows: readonly DiscoveredAgent[];
  sources: readonly Source[];
  conflicted: boolean;
  selection: string;
  onSelect: (selection: string | ((old: string) => string)) => void;
}

export function DiscoveredTable({ rows, sources, conflicted, selection, onSelect }: DiscoveredTableProps) {
  const { t } = useTranslation();
  const sourceName = useSourceName();
  const registrationLabel = useRegistrationLabel(conflicted);
  const localTime = (val: string) => t("format.timestamp", { val });
  return (
    <Table className="table-fixed [overflow-wrap:anywhere]">
      <TableHeader>
        <TableRow>
          <TableHead>{t("agents.discovery.agent")}</TableHead>
          <TableHead>{t("agents.discovery.source")}</TableHead>
          <TableHead>{t("agents.discovery.registration")}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((row) => (
          <TableRow key={identity(row)} className="align-top">
            <TableCell className="whitespace-normal">
              <details
                open={selection === identity(row)}
                onToggle={(event) => {
                  if (event.currentTarget.open) onSelect(identity(row));
                  else onSelect((old) => (old === identity(row) ? "" : old));
                }}
              >
                <summary>{row.name}</summary>
                <p>{row.external_id}</p>
                <p>{row.version}</p>
                <p>{t("agents.discovery.seen", { start: localTime(row.first_seen), end: localTime(row.last_seen) })}</p>
                {row.missing_since && <p>{t("agents.discovery.since", { time: localTime(row.missing_since) })}</p>}
              </details>
            </TableCell>
            <TableCell className="whitespace-normal">
              {sourceName(sources.find((s) => s.source_id === row.source_id))}
            </TableCell>
            <TableCell className="whitespace-normal">{registrationLabel(row.registration)}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
