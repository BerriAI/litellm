import React, { useState } from "react";
import type { TFunction } from "i18next";
import { Trans, useTranslation } from "react-i18next";
import { z } from "zod";
import { Inbox, Plus, X } from "lucide-react";
import { useMCPToolsets } from "@/app/(dashboard)/hooks/mcpServers/useMCPToolsets";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { useMCPServers } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import { useToolsetAddableServers } from "@/app/(dashboard)/hooks/mcpServers/useToolsetAddableServers";
import { useMyPermissions } from "@/app/(dashboard)/hooks/roles/useMyPermissions";
import { mcpPageAccess } from "./mcpAccess";
import { useQueryClient } from "@tanstack/react-query";
import { useDebouncedValue } from "@tanstack/react-pacer/debouncer";
import {
  useMCPServerTools,
  type MCPServerToolEntry,
  type MCPServerToolsState,
} from "@/app/(dashboard)/hooks/mcpServers/useMCPServerTools";
import { DataTable, useUrlTableState, type UrlTableStateOptions } from "@/components/shared/DataTable";
import { createMCPToolset, updateMCPToolset, deleteMCPToolset, getGatewayBaseUrl } from "@/components/networking";
import { MCPServer, MCPToolset, MCPToolsetTool } from "@/components/mcp_tools/types";
import { FieldGroup } from "@/components/ui/field";
import { FormField } from "@/components/shared/form/FormField";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toast } from "@/lib/toast";
import { hasPermission } from "@/utils/permissions";
import { displayToolName, getMCPToolsetTableColumns } from "./MCPToolsetTableColumns";
import {
  deselectTools,
  filterServerTools,
  isToolSelected,
  matchesServerName,
  pickableServers,
  pickableTools,
  selectTools,
  selectionState,
  toggleTool,
  type SelectionState,
} from "./toolsetSelection";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";

const TOOLSET_TABLE_STATE: UrlTableStateOptions<never> = {
  sortFields: ["toolset_name", "created_at"],
  defaultSort: { id: "created_at", desc: true },
  defaultPageSize: 25,
  filterColumns: [],
  keyPrefix: "toolset_",
};

interface MCPToolsetsTabProps {
  accessToken: string | null;
  userRole: string | null;
}

const buildToolsetSchema = (t: TFunction) =>
  z.object({
    toolset_name: z.string().min(1, t("mcpServers.toolsetsTab.form.errors.nameRequired")),
    description: z.string(),
  });

type ToolsetFormValues = z.infer<ReturnType<typeof buildToolsetSchema>>;

const SEARCH_DEBOUNCE_WAIT_MS = 300;

const IDLE_SERVER_TOOLS: MCPServerToolsState = { tools: [], status: "idle" };

const NO_SERVERS: ReadonlySet<string> = new Set();

const NO_TOOLS: readonly MCPToolsetTool[] = [];

// The modal stays mounted while closed, so fetch only while it is open; otherwise a finished
// search keeps every server's query live and refetches all of them in the background.
const serversToFetch = (
  open: boolean,
  searching: boolean,
  serverIds: readonly string[],
  expandedServerIds: ReadonlySet<string>,
): ReadonlySet<string> => {
  if (!open) return NO_SERVERS;
  return searching ? new Set(serverIds) : expandedServerIds;
};

const checkboxStateProps = (state: SelectionState) => ({
  checked: state === "all",
  indeterminate: state === "some",
});

interface ServerView {
  server: MCPServer;
  serverName: string;
  state: MCPServerToolsState;
  visibleTools: readonly MCPServerToolEntry[];
}

const isPending = (state: MCPServerToolsState) => state.status === "idle" || state.status === "loading";

// While searching, a server stays listed until its tools load and turn out not to match.
const isHiddenBySearch = (
  search: string,
  serverNames: readonly string[],
  state: MCPServerToolsState,
  visibleTools: readonly MCPServerToolEntry[],
) => {
  if (!search.trim() || state.status !== "success") return false;
  return visibleTools.length === 0 && !matchesServerName(search, serverNames);
};

const buildServerViews = (
  servers: readonly MCPServer[],
  toolsByServer: ReadonlyMap<string, MCPServerToolsState>,
  search: string,
  pickable: (serverId: string, tools: readonly MCPServerToolEntry[]) => readonly MCPServerToolEntry[],
): ServerView[] =>
  servers.flatMap((server) => {
    const state = toolsByServer.get(server.server_id) ?? IDLE_SERVER_TOOLS;
    const names = [server.alias ?? "", server.server_name ?? ""];
    const visibleTools = filterServerTools(search, names, pickable(server.server_id, state.tools));
    if (isHiddenBySearch(search, names, state, visibleTools)) return [];
    return [{ server, serverName: server.alias || server.server_name || server.server_id, state, visibleTools }];
  });

const summarizeSearch = (serverViews: readonly ServerView[]) => ({
  matchingTools: serverViews.flatMap(({ server, visibleTools }) =>
    visibleTools.map((tool) => ({ server_id: server.server_id, tool_name: tool.name })),
  ),
  pendingServerCount: serverViews.filter(({ state }) => isPending(state)).length,
});

// Why a selected tool cannot be confirmed against its server. The tool stays selected and is
// still saved; the note only keeps it from looking lost.
const selectedToolIssue = (
  tool: MCPToolsetTool,
  serverNameById: ReadonlyMap<string, string>,
  toolsByServer: ReadonlyMap<string, MCPServerToolsState>,
  t: TFunction,
): string | undefined => {
  if (!serverNameById.has(tool.server_id)) return t("mcpServers.toolsetsTab.toolIssues.serverNotFound");
  const state = toolsByServer.get(tool.server_id);
  if (state?.status === "error") return t("mcpServers.toolsetsTab.toolIssues.serverUnreachable");
  if (state?.status === "success" && !state.tools.some((entry) => entry.name === tool.tool_name))
    return t("mcpServers.toolsetsTab.toolIssues.toolNotFound");
  return undefined;
};

interface ServerToolGroupProps {
  serverId: string;
  serverName: string;
  state: MCPServerToolsState;
  visibleTools: readonly MCPServerToolEntry[];
  expanded: boolean;
  searchActive: boolean;
  selectedTools: MCPToolsetTool[];
  onToggleExpanded: () => void;
  onToggleTool: (tool: MCPToolsetTool) => void;
  onSetToolsSelected: (tools: MCPToolsetTool[], selected: boolean) => void;
}

function ServerToolGroup({
  serverId,
  serverName,
  state,
  visibleTools,
  expanded,
  searchActive,
  selectedTools,
  onToggleExpanded,
  onToggleTool,
  onSetToolsSelected,
}: ServerToolGroupProps) {
  const { t } = useTranslation();
  const selectedCount = selectedTools.filter((tool) => tool.server_id === serverId).length;
  const visibleRefs = visibleTools.map((tool) => ({ server_id: serverId, tool_name: tool.name }));
  const groupState = selectionState(selectedTools, visibleRefs);

  const renderBody = () => {
    if (isPending(state)) {
      return (
        <div className="flex justify-center py-3">
          <UiLoadingSpinner className="size-4" />
        </div>
      );
    }
    if (state.status === "error") {
      return <p className="text-xs text-destructive px-2 py-2">{t("mcpServers.toolsetsTab.serverGroup.loadError")}</p>;
    }
    if (visibleTools.length === 0) {
      return (
        <p className="text-xs text-muted-foreground px-2 py-2">
          {searchActive
            ? t("mcpServers.toolsetsTab.serverGroup.noMatchingTools")
            : t("mcpServers.toolsetsTab.serverGroup.noTools")}
        </p>
      );
    }
    return (
      <div className="flex flex-col gap-1">
        {visibleRefs.map((ref, idx) => {
          const tool = visibleTools[idx];
          const selected = isToolSelected(selectedTools, ref);
          return (
            <label
              key={tool.name}
              className={`flex cursor-pointer items-start gap-3 px-3 py-2 rounded-lg transition-colors ${
                selected
                  ? "bg-purple-50 border border-purple-300 dark:bg-purple-950 dark:border-purple-700"
                  : "bg-card border border-border hover:bg-muted"
              }`}
            >
              <Checkbox checked={selected} onCheckedChange={() => onToggleTool(ref)} className="mt-0.5" />
              <div className="min-w-0 flex-1">
                <p
                  className={`text-sm font-medium leading-tight ${selected ? "text-purple-800 dark:text-purple-200" : "text-foreground"}`}
                >
                  {tool.name}
                </p>
                {tool.description && (
                  <p className="text-xs text-muted-foreground mt-0.5 leading-tight line-clamp-2">{tool.description}</p>
                )}
              </div>
            </label>
          );
        })}
      </div>
    );
  };

  return (
    <div className="border border-border rounded-lg overflow-hidden">
      <div className="flex items-center gap-3 pl-4 bg-muted">
        <Checkbox
          {...checkboxStateProps(groupState)}
          disabled={visibleRefs.length === 0}
          // Base UI renders a span, which the global button cursor rule does not cover.
          className="cursor-pointer data-disabled:cursor-not-allowed"
          aria-label={
            searchActive
              ? t("mcpServers.toolsetsTab.serverGroup.selectMatching", { serverName })
              : t("mcpServers.toolsetsTab.serverGroup.selectAll", { serverName })
          }
          onCheckedChange={(checked) => onSetToolsSelected(visibleRefs, checked)}
        />
        <button
          type="button"
          aria-expanded={expanded}
          className="flex-1 flex items-center justify-between pr-4 py-3 hover:bg-accent transition-colors"
          onClick={onToggleExpanded}
        >
          <span className="text-sm font-medium text-foreground flex items-center gap-2">
            {serverName}
            {selectedCount > 0 && (
              <span className="ml-1 text-xs text-purple-600 font-semibold dark:text-purple-400">
                {t("mcpServers.toolsetsTab.serverGroup.selectedCount", { count: selectedCount })}
              </span>
            )}
          </span>
          <span className="text-muted-foreground text-xs">{expanded ? "▲" : "▼"}</span>
        </button>
      </div>
      {expanded && <div className="p-2">{renderBody()}</div>}
    </div>
  );
}

interface CreateToolsetModalProps {
  open: boolean;
  onClose: () => void;
  onSave: (name: string, description: string | undefined, tools: MCPToolsetTool[]) => Promise<void>;
  initialToolset?: MCPToolset;
  limitedToRoleServers: boolean;
}

const toolsetFormDefaults = (toolset?: MCPToolset): ToolsetFormValues => ({
  toolset_name: toolset?.toolset_name || "",
  description: toolset?.description || "",
});

const savedToolsOf = (toolset?: MCPToolset): readonly MCPToolsetTool[] => toolset?.tools ?? NO_TOOLS;

function PickerNote({ loading, noServers }: { loading: boolean; noServers: boolean }) {
  const { t } = useTranslation();
  if (loading) {
    return (
      <div className="flex justify-center py-3">
        <UiLoadingSpinner className="size-4" />
      </div>
    );
  }
  return (
    <p className="text-muted-foreground text-sm">
      {noServers ? t("mcpServers.toolsetsTab.modal.noServers") : t("mcpServers.toolsetsTab.modal.noSearchMatches")}
    </p>
  );
}

function CreateToolsetModal({ open, onClose, onSave, initialToolset, limitedToRoleServers }: CreateToolsetModalProps) {
  const { t } = useTranslation();
  const toolsetSchema = React.useMemo(() => buildToolsetSchema(t), [t]);
  const form = useZodForm(toolsetSchema, { defaultValues: toolsetFormDefaults(initialToolset) });
  const [selectedTools, setSelectedTools] = useState<MCPToolsetTool[]>(initialToolset?.tools || []);
  const [saving, setSaving] = useState(false);
  const [search, setSearch] = useState("");
  const [debouncedSearch] = useDebouncedValue(search, { wait: SEARCH_DEBOUNCE_WAIT_MS });
  const [expandedServerIds, setExpandedServerIds] = useState<ReadonlySet<string>>(() => new Set());
  const { data: listedServers = [], isSuccess: serversLoaded } = useMCPServers();
  const listedServerIds = React.useMemo(() => listedServers.map((s) => s.server_id), [listedServers]);
  const { serverIds: addableServerIds, loading: addableServersLoading } = useToolsetAddableServers(
    limitedToRoleServers,
    open,
    listedServerIds,
  );
  const savedTools = savedToolsOf(initialToolset);
  const mcpServers = React.useMemo(
    () => pickableServers(listedServers, addableServerIds, savedTools),
    [listedServers, addableServerIds, savedTools],
  );
  const serverIds = React.useMemo(() => mcpServers.map((s) => s.server_id), [mcpServers]);
  const searching = search.trim() !== "" && debouncedSearch.trim() !== "";
  const fetchServerIds = React.useMemo(
    () => serversToFetch(open, searching, serverIds, expandedServerIds),
    [open, searching, serverIds, expandedServerIds],
  );
  const { permissions } = useMyPermissions();
  const toolsByServer = useMCPServerTools(serverIds, fetchServerIds, hasPermission(permissions, "mcp.server.read"));
  const serverPrefixById = React.useMemo(
    () => new Map(listedServers.map((s) => [s.server_id, s.alias || s.server_name || s.server_id])),
    [listedServers],
  );

  React.useEffect(() => {
    if (open) {
      form.reset(toolsetFormDefaults(initialToolset));
      setSelectedTools(initialToolset?.tools || []);
      setSearch("");
      setExpandedServerIds(new Set());
    }
  }, [open, initialToolset, form]);

  const handleToggleTool = (tool: MCPToolsetTool) => {
    setSelectedTools((prev) => toggleTool(prev, tool));
  };

  const handleSetToolsSelected = (tools: MCPToolsetTool[], selected: boolean) => {
    setSelectedTools((prev) => (selected ? selectTools(prev, tools) : deselectTools(prev, tools)));
  };

  const handleToggleExpanded = (serverId: string) => {
    setExpandedServerIds((prev) =>
      prev.has(serverId) ? new Set([...prev].filter((id) => id !== serverId)) : new Set([...prev, serverId]),
    );
  };

  // The create modal stays mounted, so state left from the last session would fetch servers
  // on the first render after reopening, before the open effect resets it.
  const handleClose = () => {
    setSearch("");
    setExpandedServerIds(new Set());
    onClose();
  };

  const handleSubmit = async (values: ToolsetFormValues) => {
    setSaving(true);
    try {
      await onSave(values.toolset_name, values.description, selectedTools);
      handleClose();
    } finally {
      setSaving(false);
    }
  };

  const searchActive = search.trim() !== "";
  const serverViews = buildServerViews(mcpServers, toolsByServer, search, (serverId, tools) =>
    pickableTools(serverId, tools, addableServerIds, savedTools),
  );
  const { matchingTools, pendingServerCount } = searchActive
    ? summarizeSearch(serverViews)
    : { matchingTools: [], pendingServerCount: 0 };
  const matchingState = selectionState(selectedTools, matchingTools);

  return (
    <Dialog open={open} onOpenChange={(open) => !open && handleClose()}>
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[960px]">
        <DialogHeader>
          <DialogTitle>
            {initialToolset
              ? t("mcpServers.toolsetsTab.modal.editTitle")
              : t("mcpServers.toolsetsTab.modal.createTitle")}
          </DialogTitle>
        </DialogHeader>
        <form onSubmit={(event) => event.preventDefault()} className="mt-2">
          <FieldGroup className="mb-4 flex-row gap-4">
            <FormField
              control={form.control}
              name="toolset_name"
              label={t("mcpServers.toolsetsTab.modal.nameLabel")}
              className="flex-1"
            >
              {(field) => <Input {...field} placeholder={t("mcpServers.toolsetsTab.modal.namePlaceholder")} />}
            </FormField>
            <FormField
              control={form.control}
              name="description"
              label={t("mcpServers.toolsetsTab.modal.descriptionLabel")}
              className="flex-1"
            >
              {(field) => <Input {...field} placeholder={t("mcpServers.toolsetsTab.modal.descriptionPlaceholder")} />}
            </FormField>
          </FieldGroup>
        </form>

        <div className="flex gap-4 mt-2" style={{ minHeight: 360 }}>
          {/* Left panel: Available Tools */}
          <div className="flex-1 min-w-0">
            <div className="flex items-center justify-between mb-2">
              <p className="text-sm font-semibold text-foreground">
                {t("mcpServers.toolsetsTab.modal.availableTools")}
              </p>
            </div>
            <InputGroup className="mb-2">
              <InputGroupInput
                placeholder={t("mcpServers.toolsetsTab.modal.searchPlaceholder")}
                aria-label={t("mcpServers.toolsetsTab.modal.searchLabel")}
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
              {search && (
                <InputGroupAddon align="inline-end">
                  <InputGroupButton
                    size="icon-xs"
                    aria-label={t("mcpServers.toolsetsTab.modal.clearSearch")}
                    onClick={() => setSearch("")}
                  >
                    <X />
                  </InputGroupButton>
                </InputGroupAddon>
              )}
            </InputGroup>
            {searchActive && (
              <div className="mb-2 flex items-center justify-between gap-2">
                <p className="text-xs text-muted-foreground" aria-live="polite">
                  {t("mcpServers.toolsetsTab.modal.matchingTools", { count: matchingTools.length })}
                  {pendingServerCount > 0 &&
                    ` · ${t("mcpServers.toolsetsTab.modal.loadingServers", { count: pendingServerCount })}`}
                </p>
                <div className="flex gap-1 shrink-0">
                  <Button
                    size="xs"
                    variant="outline"
                    disabled={matchingTools.length === 0 || matchingState === "all"}
                    onClick={() => handleSetToolsSelected(matchingTools, true)}
                  >
                    {t("mcpServers.toolsetsTab.modal.selectAllMatching")}
                  </Button>
                  <Button
                    size="xs"
                    variant="outline"
                    disabled={matchingState === "none"}
                    onClick={() => handleSetToolsSelected(matchingTools, false)}
                  >
                    {t("mcpServers.toolsetsTab.modal.deselectAllMatching")}
                  </Button>
                </div>
              </div>
            )}
            <div className="space-y-2 overflow-y-auto" style={{ maxHeight: 300 }}>
              {addableServersLoading || serverViews.length === 0 ? (
                <PickerNote loading={addableServersLoading} noServers={mcpServers.length === 0} />
              ) : (
                serverViews.map(({ server, serverName, state, visibleTools }) => (
                  <ServerToolGroup
                    key={server.server_id}
                    serverId={server.server_id}
                    serverName={serverName}
                    state={state}
                    visibleTools={visibleTools}
                    expanded={searchActive || expandedServerIds.has(server.server_id)}
                    searchActive={searchActive}
                    selectedTools={selectedTools}
                    onToggleExpanded={() => handleToggleExpanded(server.server_id)}
                    onToggleTool={handleToggleTool}
                    onSetToolsSelected={handleSetToolsSelected}
                  />
                ))
              )}
            </div>
          </div>

          {/* Divider */}
          <div className="w-px bg-border shrink-0" />

          {/* Right panel: Your Toolset */}
          <div className="w-72 shrink-0">
            <div className="flex items-center justify-between mb-2">
              <p className="text-sm font-semibold text-foreground">
                {t("mcpServers.toolsetsTab.modal.yourToolset")}{" "}
                <span className="text-xs font-normal text-muted-foreground">
                  {t("mcpServers.toolsetsTab.modal.toolCount", { count: selectedTools.length })}
                </span>
              </p>
              <Button
                size="xs"
                variant="ghost"
                disabled={selectedTools.length === 0}
                onClick={() => setSelectedTools([])}
              >
                {t("mcpServers.toolsetsTab.modal.clearAll")}
              </Button>
            </div>
            <div className="space-y-1 overflow-y-auto" style={{ maxHeight: 340 }}>
              {selectedTools.length === 0 ? (
                <p className="text-muted-foreground text-sm">{t("mcpServers.toolsetsTab.modal.noToolsAdded")}</p>
              ) : (
                selectedTools.map((tool) => {
                  const toolName = displayToolName(serverPrefixById.get(tool.server_id), tool.tool_name);
                  const issue = serversLoaded ? selectedToolIssue(tool, serverPrefixById, toolsByServer, t) : undefined;
                  return (
                    <button
                      key={`${tool.server_id}:${tool.tool_name}`}
                      type="button"
                      aria-label={t("mcpServers.toolsetsTab.modal.removeTool", { toolName })}
                      onClick={() => handleToggleTool(tool)}
                      className="w-full flex items-center justify-between px-3 py-1.5 rounded-lg border border-purple-200 bg-purple-50 hover:bg-destructive/10 hover:border-destructive/20 group transition-colors dark:border-purple-800 dark:bg-purple-950"
                    >
                      <div className="min-w-0 text-left">
                        <span className="text-xs font-medium text-purple-800 group-hover:text-destructive truncate block dark:text-purple-200">
                          {toolName}
                        </span>
                        {issue ? (
                          <span className="text-[10px] text-warning truncate block">{issue}</span>
                        ) : (
                          <span className="text-[10px] text-purple-400 truncate block dark:text-purple-500">
                            {tool.server_id.slice(0, 8)}…
                          </span>
                        )}
                      </div>
                      <span className="ml-2 text-purple-300 group-hover:text-destructive text-xs shrink-0 dark:text-purple-600">
                        ✕
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        </div>

        <div className="flex justify-end gap-2 mt-4 pt-4 border-t border-border">
          <Button variant="outline" onClick={handleClose}>
            {t("mcpServers.toolsetsTab.modal.cancel")}
          </Button>
          <Button onClick={() => void form.handleSubmit(handleSubmit)()} disabled={saving} aria-busy={saving}>
            {saving && <UiLoadingSpinner className="size-4" />}
            {initialToolset ? t("mcpServers.toolsetsTab.modal.saveChanges") : t("mcpServers.toolsetsTab.modal.create")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}

function ToolsetsEmptyState() {
  const { t } = useTranslation();
  return (
    <div className="flex flex-col items-center gap-1 py-6">
      <div className="mb-1 flex size-10 items-center justify-center rounded-lg bg-muted">
        <Inbox className="size-5 text-muted-foreground" />
      </div>
      <div className="text-sm font-medium text-foreground">{t("mcpServers.toolsetsTab.emptyState.title")}</div>
      <div className="text-sm text-muted-foreground">{t("mcpServers.toolsetsTab.emptyState.body")}</div>
    </div>
  );
}

function ToolsetUsageGuide() {
  const { t } = useTranslation();
  const [copied, setCopied] = useState(false);
  const gatewayBaseUrl = getGatewayBaseUrl();

  const snippet = `{
  "mcpServers": {
    "my-toolset": {
      "url": "${gatewayBaseUrl}/toolset/<toolset-name>/mcp",
      "headers": { "x-litellm-api-key": "Bearer <your-api-key>" }
    }
  }
}`;

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(snippet);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore
    }
  };

  return (
    <div className="mb-6 rounded-lg border border-border bg-muted px-5 py-4">
      <p className="text-sm font-medium text-foreground mb-1">{t("mcpServers.toolsetsTab.usageGuide.title")}</p>
      <p className="text-sm text-muted-foreground mb-3">
        <Trans
          i18nKey="mcpServers.toolsetsTab.usageGuide.body"
          components={{ menu: <span className="font-medium text-foreground" /> }}
        />
      </p>
      <div className="text-xs text-muted-foreground mb-1">{t("mcpServers.toolsetsTab.usageGuide.configLabel")}</div>
      <div className="relative">
        <pre className="bg-card border border-border rounded-sm px-4 py-3 text-xs font-mono text-foreground overflow-x-auto leading-relaxed pr-14">
          {snippet}
        </pre>
        <button
          type="button"
          onClick={copy}
          className="absolute top-2 right-2 px-2 py-1 text-xs rounded-sm border bg-card hover:bg-muted text-muted-foreground hover:text-foreground border-border transition-colors"
        >
          {copied ? "✓" : t("mcpServers.toolsetsTab.usageGuide.copy")}
        </button>
      </div>
    </div>
  );
}

export function MCPToolsetsTab({ accessToken, userRole }: MCPToolsetsTabProps) {
  const { t } = useTranslation();
  const controlPlane = useControlPlane();
  const queryClient = useQueryClient();
  const { data: toolsets = [], isLoading } = useMCPToolsets();
  const { data: mcpServers = [] } = useMCPServers();
  const [createOpen, setCreateOpen] = useState(false);
  const [editToolset, setEditToolset] = useState<MCPToolset | null>(null);
  const [deleteId, setDeleteId] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  const { permissions } = useMyPermissions();
  const { canWriteToolsets, isFullAdmin } = mcpPageAccess(userRole, permissions);
  const canWrite = !controlPlane && canWriteToolsets;
  const limitedToRoleServers = !controlPlane && !isFullAdmin;

  const handleCreate = async (name: string, description: string | undefined, tools: MCPToolsetTool[]) => {
    if (!accessToken) return;
    await createMCPToolset(accessToken, { toolset_name: name, description, tools });
    toast.success(t("mcpServers.toolsetsTab.toasts.created"));
    queryClient.invalidateQueries({ queryKey: ["mcpToolsets"] });
  };

  const handleUpdate = async (name: string, description: string | undefined, tools: MCPToolsetTool[]) => {
    if (!accessToken || !editToolset) return;
    await updateMCPToolset(accessToken, { toolset_id: editToolset.toolset_id, toolset_name: name, description, tools });
    toast.success(t("mcpServers.toolsetsTab.toasts.updated"));
    queryClient.invalidateQueries({ queryKey: ["mcpToolsets"] });
    setEditToolset(null);
  };

  const handleDelete = async () => {
    if (!accessToken || !deleteId) return;
    setDeleting(true);
    try {
      await deleteMCPToolset(accessToken, deleteId);
      toast.success(t("mcpServers.toolsetsTab.toasts.deleted"));
      queryClient.invalidateQueries({ queryKey: ["mcpToolsets"] });
      setDeleteId(null);
    } finally {
      setDeleting(false);
    }
  };

  const serverPrefixById = React.useMemo(
    () => new Map(mcpServers.map((s) => [s.server_id, s.alias || s.server_name || s.server_id])),
    [mcpServers],
  );
  const { sorting, onSortingChange, pagination, onPaginationChange } = useUrlTableState(TOOLSET_TABLE_STATE);
  const columns = React.useMemo(() => {
    const deps = {
      isAdmin: canWrite,
      serverPrefixById,
      onEditClick: setEditToolset,
      onDeleteClick: setDeleteId,
      t,
    };
    return getMCPToolsetTableColumns(deps);
  }, [canWrite, serverPrefixById, t]);

  return (
    <div className="mt-4">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h3 className="text-lg font-medium text-foreground">{t("mcpServers.toolsetsTab.header.title")}</h3>
          <p className="text-muted-foreground text-sm">{t("mcpServers.toolsetsTab.header.description")}</p>
        </div>
        {canWrite && (
          <Button onClick={() => setCreateOpen(true)}>
            <Plus />
            {t("mcpServers.toolsetsTab.header.newToolset")}
          </Button>
        )}
      </div>

      <ToolsetUsageGuide />

      <DataTable
        data={toolsets}
        paginationMode="client"
        columns={columns}
        getRowId={(toolset, index) => toolset.toolset_id || String(index)}
        sortingMode="client"
        sorting={sorting}
        onSortingChange={onSortingChange}
        pagination={pagination}
        onPaginationChange={onPaginationChange}
        isLoading={isLoading}
        loadingMessage={t("mcpServers.toolsetsTab.loading")}
        noDataMessage={<ToolsetsEmptyState />}
        size="compact"
      />

      <CreateToolsetModal
        open={createOpen}
        onClose={() => setCreateOpen(false)}
        onSave={handleCreate}
        limitedToRoleServers={limitedToRoleServers}
      />

      {editToolset && (
        <CreateToolsetModal
          open={!!editToolset}
          onClose={() => setEditToolset(null)}
          onSave={handleUpdate}
          initialToolset={editToolset}
          limitedToRoleServers={limitedToRoleServers}
        />
      )}

      <Dialog open={!!deleteId} onOpenChange={(open) => !open && setDeleteId(null)}>
        <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>{t("mcpServers.toolsetsTab.deleteDialog.title")}</DialogTitle>
          </DialogHeader>
          <p>{t("mcpServers.toolsetsTab.deleteDialog.body")}</p>
          <DialogFooter>
            <Button variant="outline" onClick={() => setDeleteId(null)}>
              {t("mcpServers.toolsetsTab.deleteDialog.cancel")}
            </Button>
            <Button onClick={handleDelete} variant="destructive" disabled={deleting} aria-busy={deleting}>
              {t("mcpServers.toolsetsTab.deleteDialog.delete")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
