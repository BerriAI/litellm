import { useMcpManagement } from "@/app/(dashboard)/hooks/mcpServers/useMcpManagement";
import { createApiClient, ApiError, type HttpMethod } from "@/lib/http/client";
import type { components } from "@/lib/http/schema";
import { hasMcpPermission, type McpPermission } from "@/utils/capabilities";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { parseAsString, parseAsStringLiteral, useQueryState } from "nuqs";
import { useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";

const ROOT = "/v1/mcp";
const TABS = [
  ["servers", "inventory.read"],
  ["toolsets", "toolset.read"],
  ["submitted", "submission.read"],
  ["audit", "audit.read"],
] as const satisfies ReadonlyArray<readonly [string, McpPermission]>;
const TAB_PARSER = parseAsStringLiteral(TABS.map(([tab]) => tab)).withDefault("servers");
type Schema = components["schemas"];
type Server = {
  server_id: string;
  server_name?: string;
  description?: string;
  transport: string;
  source: "database" | "config";
  approval_status: string;
  config?: { origin?: string; allowed_tools: string[] };
};
type Command = { method: HttpMethod; path: string; body?: unknown };

function isActiveRemoteServer(server: Server) {
  return server.source === "database" && server.approval_status === "active" && server.transport !== "stdio";
}

function isForbidden(error: unknown) {
  return error instanceof ApiError && error.status === 403;
}

type Tab = (typeof TABS)[number][0];
type ManagementSession = ReturnType<typeof useMcpManagement>;

function useWorkspaceQueries(
  { scope, request }: ManagementSession,
  accessibleTab: Tab | undefined,
  canReadHealth: boolean,
  { auditId, offset }: { auditId: string | null; offset: number },
) {
  const client = createApiClient({ getBaseUrl: () => scope[1] });
  const inventoryOptions = {
    queryKey: [...scope, "inventory"],
    enabled: accessibleTab === "servers",
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      client.request<Server[]>("GET", `${ROOT}/server`, { ...request, signal }),
    gcTime: 0,
    retry: false,
  };
  const inventory = useQuery(inventoryOptions);
  const healthOptions = {
    queryKey: [...scope, "health"],
    enabled: accessibleTab === "servers" && canReadHealth,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      client.request<{ server_id: string; status: string }[]>("GET", `${ROOT}/server/health`, { ...request, signal }),
    gcTime: 0,
    retry: false,
  };
  const health = useQuery(healthOptions);
  const toolsetsOptions = {
    queryKey: [...scope, "toolsets"],
    enabled: accessibleTab === "toolsets",
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      client.request<{ toolset_id: string; toolset_name: string; description?: string }[]>("GET", `${ROOT}/toolset`, {
        ...request,
        signal,
      }),
    gcTime: 0,
    retry: false,
  };
  const toolsets = useQuery(toolsetsOptions);
  const submissionsOptions = {
    queryKey: [...scope, "submissions"],
    enabled: accessibleTab === "submitted",
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      client.request<{ items: Server[] }>("GET", `${ROOT}/server/submissions`, { ...request, signal }),
    gcTime: 0,
    retry: false,
  };
  const submissions = useQuery(submissionsOptions);
  const auditOptions = {
    queryKey: [...scope, "audit", offset],
    enabled: accessibleTab === "audit",
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      client.request<Schema["MCPAuditPage"]>("GET", `${ROOT}/audit`, {
        ...request,
        signal,
        query: { offset, limit: 50 },
      }),
    gcTime: 0,
    retry: false,
  };
  const audit = useQuery(auditOptions);
  const auditDetailOptions = {
    queryKey: [...scope, "event", auditId],
    enabled: accessibleTab === "audit" && !!auditId,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      client.request<Schema["MCPAuditEvent"]>("GET", `${ROOT}/audit/${encodeURIComponent(auditId ?? "")}`, {
        ...request,
        signal,
      }),
    gcTime: 0,
    retry: false,
  };
  const auditDetail = useQuery(auditDetailOptions);
  return { client, inventory, health, toolsets, submissions, audit, auditDetail };
}

export function ScopedMcpWorkspace() {
  const { t } = useTranslation(undefined, { keyPrefix: "mcpServerManagement.scoped" });
  const session = useMcpManagement();
  const { scope, query, request } = session;
  const queryClient = useQueryClient();
  const caps = query.isError ? undefined : query.data;
  const can = (permission: McpPermission) => hasMcpPermission(caps, permission);
  const tabs = TABS.filter(([, permission]) => can(permission)).map(([tab]) => tab);
  const [requestedTab, setTab] = useQueryState("tab", TAB_PARSER);
  const tab = tabs.includes(requestedTab) ? requestedTab : tabs[0];
  const [selected, setSelected] = useQueryState("server", parseAsString);
  const [auditId, setAuditId] = useQueryState("event", parseAsString);
  const [offset, setOffset] = useState(0);
  const [editor, setEditor] = useState<Server | "new" | "import" | null>(null);
  const accessibleTab = can("workspace.read") ? tab : undefined;
  const { client, inventory, health, toolsets, submissions, audit, auditDetail } = useWorkspaceQueries(
    session,
    accessibleTab,
    can("health.read"),
    { auditId, offset },
  );
  const mutationOptions = {
    mutationFn: ({ method, path, body }: Command) =>
      client.request<Schema["MCPDiagnosticsResult"] | Schema["MCPConnectorImportResponse"] | undefined>(
        method,
        `${ROOT}${path}`,
        { ...request, body },
      ),
    onSuccess: () => {
      setEditor(null);
      void queryClient.invalidateQueries({ queryKey: scope });
    },
    onError: (error: Error) => {
      if (isForbidden(error)) void query.refetch();
    },
    gcTime: 0,
  };
  const mutation = useMutation(mutationOptions);
  const detail = inventory.data?.find((server) => server.server_id === selected);
  const blocked = [inventory, health, toolsets, submissions, audit, auditDetail].some(({ error }) =>
    isForbidden(error),
  );
  if (query.isLoading) return <p role="status">{t("loading")}</p>;
  const forbiddenMutation = isForbidden(mutation.error);
  const forbidden = blocked || forbiddenMutation;
  if (!accessibleTab || forbidden) return <p role="alert">{t("unavailable")}</p>;
  const serverPath = (server: Server) => `/server/${encodeURIComponent(server.server_id)}`;
  const run = (method: HttpMethod, path: string, body?: unknown) => mutation.mutate({ method, path, body });
  const writable = can("registry.write");
  const result = mutation.data;
  const changeTab = (item: Tab) => {
    mutation.reset();
    setEditor(null);
    void setTab(item);
  };
  const renderServers = () => (
    <>
      {writable && (
        <div className="flex gap-4">
          <button type="button" onClick={() => setEditor("new")}>
            {t("add")}
          </button>
          <button type="button" onClick={() => setEditor("import")}>
            {t("import")}
          </button>
        </div>
      )}
      {writable && editor && (
        <RegistryForm editor={editor} pending={mutation.isPending} onCancel={() => setEditor(null)} onSubmit={run} />
      )}
      <ul>
        {inventory.data?.map((server) => (
          <li key={server.server_id}>
            <button
              type="button"
              onClick={() => {
                mutation.reset();
                void setSelected(server.server_id);
              }}
            >
              {server.server_name ?? server.server_id}
            </button>{" "}
            · {server.source} ·{" "}
            {health.data?.find((entry) => entry.server_id === server.server_id)?.status ?? t("unknown")}
          </li>
        ))}
      </ul>
      {detail && (
        <article className="space-y-2">
          <h2>{detail.server_name ?? detail.server_id}</h2>
          <ServerFacts server={detail} />
          {isActiveRemoteServer(detail) && (
            <div className="flex gap-4">
              {writable && (
                <>
                  <button type="button" onClick={() => setEditor(detail)}>
                    {t("edit")}
                  </button>
                  <button
                    type="button"
                    disabled={mutation.isPending}
                    onClick={() => {
                      if (window.confirm(t("confirmDelete"))) run("DELETE", serverPath(detail));
                    }}
                  >
                    {t("delete")}
                  </button>
                </>
              )}
              {can("diagnostics.run") && (
                <button
                  type="button"
                  disabled={mutation.isPending}
                  onClick={() => run("POST", `${serverPath(detail)}/diagnostics`, { include_catalog_count: true })}
                >
                  {t("diagnose")}
                </button>
              )}
            </div>
          )}
        </article>
      )}
    </>
  );
  const renderToolsets = () => (
    <ul>
      {toolsets.data?.map((toolset) => (
        <li key={toolset.toolset_id}>
          {toolset.toolset_name} {toolset.description}
        </li>
      ))}
    </ul>
  );
  const renderSubmitted = () => (
    <ul>
      {submissions.data?.items.map((server) => (
        <li key={server.server_id} className="space-y-2">
          <h2>{server.server_name ?? server.server_id}</h2>
          <ServerFacts server={server} />
          {can("submission.decide") && server.approval_status === "pending_review" && (
            <div className="flex gap-4">
              <button
                type="button"
                disabled={mutation.isPending}
                onClick={() => run("PUT", `${serverPath(server)}/approve`, {})}
              >
                {t("approve")}
              </button>
              <button
                type="button"
                disabled={mutation.isPending}
                onClick={() => run("PUT", `${serverPath(server)}/reject`, {})}
              >
                {t("reject")}
              </button>
            </div>
          )}
        </li>
      ))}
    </ul>
  );
  const renderAudit = () => (
    <>
      <ul>
        {audit.data?.events.map((event) => (
          <li key={event.id}>
            <button type="button" onClick={() => void setAuditId(event.id)}>
              {event.updated_at} · {event.actor} · {event.action} · {event.object_id}
            </button>
          </li>
        ))}
      </ul>
      {audit.data?.total === 0 && <p>{t("noEvents")}</p>}
      {offset > 0 && (
        <button type="button" onClick={() => setOffset(offset - 50)}>
          {t("previous")}
        </button>
      )}
      {audit.data && offset + 50 < Math.min(audit.data.total, 10050) && (
        <button type="button" onClick={() => setOffset(offset + 50)}>
          {t("next")}
        </button>
      )}
      {auditDetail.data && (
        <article>
          <h2>{t("event")}</h2>
          <pre className="whitespace-pre-wrap">{JSON.stringify(auditDetail.data, null, 2)}</pre>
        </article>
      )}
    </>
  );
  return (
    <section className="space-y-4">
      <h1 className="text-xl font-semibold">{t("title")}</h1>
      <nav aria-label={t("sections")} className="flex gap-4">
        {tabs.map((item) => (
          <button
            type="button"
            key={item}
            aria-current={tab === item ? "page" : undefined}
            onClick={() => changeTab(item)}
          >
            {t(item)}
          </button>
        ))}
      </nav>
      {mutation.isError && <p role="alert">{t("failed")}</p>}
      {result && "checked_at" in result && (
        <p role="status">
          {result.status}
          {result.catalog_count != null &&
            t("count", { countLabel: `${result.catalog_count}${result.catalog_count_truncated ? "+" : ""}` })}
        </p>
      )}
      {result && "imported" in result && (
        <p role="status">
          {t("importResult", {
            imported: result.imported.length,
            skipped: result.skipped.length,
            failed: result.errors.length,
          })}
        </p>
      )}
      {tab === "servers" && renderServers()}
      {tab === "toolsets" && renderToolsets()}
      {tab === "submitted" && renderSubmitted()}
      {tab === "audit" && renderAudit()}
    </section>
  );
}

function ServerFacts({ server }: { server: Server }) {
  const { t } = useTranslation(undefined, { keyPrefix: "mcpServerManagement.scoped" });
  return (
    <dl>
      <dt>{t("transport")}</dt>
      <dd>{server.transport}</dd>
      <dt>{t("status")}</dt>
      <dd>{server.approval_status}</dd>
      {server.description && (
        <>
          <dt>{t("description")}</dt>
          <dd>{server.description}</dd>
        </>
      )}
      {server.config?.origin && (
        <>
          <dt>{t("origin")}</dt>
          <dd>{server.config.origin}</dd>
        </>
      )}
      {!!server.config?.allowed_tools.length && (
        <>
          <dt>{t("tools")}</dt>
          <dd>{server.config.allowed_tools.join(", ")}</dd>
        </>
      )}
    </dl>
  );
}

function RegistryForm({
  editor,
  pending,
  onCancel,
  onSubmit,
}: {
  editor: Server | "new" | "import";
  pending: boolean;
  onCancel: () => void;
  onSubmit: (method: HttpMethod, path: string, body: unknown) => void;
}) {
  const { t } = useTranslation(undefined, { keyPrefix: "mcpServerManagement.scoped" });
  const existing = typeof editor === "object" ? editor : null;
  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const server_name = String(data.get("name"));
    const description = String(data.get("description"));
    const url = String(data.get("url"));
    const transport = String(data.get("transport"));
    if (existing) onSubmit("PUT", "/server", { server_id: existing.server_id, server_name, description });
    else if (editor === "import")
      onSubmit("POST", "/server/import", { mcp_servers: [{ name: server_name, url, type: transport, description }] });
    else {
      const body = { server_name, url, transport, description };
      onSubmit("POST", "/server", body);
    }
  };
  return (
    <form key={existing?.server_id ?? String(editor)} className="space-y-2" onSubmit={handleSubmit}>
      <label className="block">
        {t("name")} <input className="border" name="name" defaultValue={existing?.server_name} required />
      </label>
      <label className="block">
        {t("description")} <input className="border" name="description" defaultValue={existing?.description} />
      </label>
      {!existing && (
        <>
          <label className="block">
            {t("url")} <input className="border" name="url" type="url" required />
          </label>
          <label className="block">
            {t("transport")}{" "}
            <select name="transport">
              <option value="http">{"HTTP"}</option>
              <option value="sse">{"SSE"}</option>
            </select>
          </label>
        </>
      )}
      <button type="submit" disabled={pending}>
        {t("save")}
      </button>{" "}
      <button type="button" onClick={onCancel}>
        {t("cancel")}
      </button>
    </form>
  );
}
