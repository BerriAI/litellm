import { useEffect, useRef, useState } from "react";
import type { Agent } from "@/components/agents/types";
import { getAgentsList } from "@/components/networking";

export type AgentCommit = { id: string; version: number | null };
const delays = [500, 1500, 3000, 5500];

export function useAgentList(accessToken: string | null) {
  const [result, setResult] = useState<{ token: string | null; rows: Agent[]; health: boolean }>();
  const [failed, setFailed] = useState(false);
  const [loading, setLoading] = useState(Boolean(accessToken));
  const [request, setRequest] = useState({ token: accessToken, health: false });
  const session = useRef({ token: accessToken, versions: new Map<string, number | null>(), generation: 0 });

  if (request.token !== accessToken) {
    setResult(undefined);
    setRequest({ token: accessToken, health: false });
    setLoading(Boolean(accessToken));
    setFailed(false);
  }

  useEffect(() => {
    session.current = { token: accessToken, versions: new Map(), generation: 0 };
  }, [accessToken]);

  useEffect(() => {
    if (!accessToken || request.token !== accessToken) return;
    const active = session.current;
    const current = ++active.generation;
    let timer: ReturnType<typeof setTimeout>;
    const fetchRows = async (attempt: number) => {
      try {
        const { agents } = await getAgentsList(accessToken, request.health);
        if (current !== active.generation) return;
        const expected = active.versions;
        const rows = new Map(agents.map((agent) => [agent.agent_id, agent]));
        const lagging = Array.from(expected).some(([id, version]) => {
          const row = rows.get(id);
          if (version == null) return Boolean(row);
          return row ? (row.version ?? -1) < version : !request.health;
        });
        if (!lagging) {
          if (!request.health) expected.clear();
          setResult({ token: accessToken, rows: agents, health: request.health });
          setFailed(false);
          setLoading(false);
          return;
        }
      } catch {
        if (current !== active.generation) return;
      }
      if (active.versions.size && attempt < delays.length) {
        timer = setTimeout(() => void fetchRows(attempt + 1), delays[attempt]);
      } else {
        setFailed(true);
        setLoading(false);
      }
    };
    void fetchRows(0);
    return () => {
      active.generation++;
      clearTimeout(timer);
    };
  }, [accessToken, request]);

  const refresh = (commit?: AgentCommit, health?: boolean) => {
    if (session.current.token !== accessToken) return;
    session.current.generation++;
    if (commit) {
      session.current.versions.set(commit.id, commit.version);
      setResult(
        (previous) =>
          previous && {
            ...previous,
            rows: previous.rows.filter((agent) => agent.agent_id !== commit.id),
          },
      );
    }
    setLoading(true);
    setRequest((prior) => (prior.token === accessToken ? { ...prior, health: health ?? prior.health } : prior));
  };
  const data = result?.token === accessToken ? result : undefined;
  return {
    rows: data?.rows ?? [],
    health: data?.health ?? false,
    initial: loading && !data,
    refreshing: loading && Boolean(data),
    failed,
    refresh,
  };
}
