"use client";

import React, { useState } from "react";
import { Box } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderControls, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { PasswordInput } from "@/components/shared/PasswordInput";
import {
  createSandboxTool,
  deleteSandboxTool,
  fetchAvailableSandboxProviders,
  fetchSandboxTools,
  getGatewayBaseUrl,
  testSandboxToolConnection,
  updateSandboxTool,
} from "@/components/networking";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { toast } from "@/lib/toast";
import { isAdminRole } from "@/utils/roles";
import {
  AvailableSandboxProvider,
  buildSandboxToolLiteLLMParams,
  buildSandboxToolPayload,
  SandboxTool,
  SandboxToolFormValues,
  sandboxUsageSnippet,
} from "./sandboxToolPayload";

interface SandboxesProps {
  accessToken: string | null;
  userRole: string | null;
}

const EMPTY_FORM: SandboxToolFormValues = { sandbox_tool_name: "", sandbox_provider: "", fallbacks: [] };

type ConnectionTest = { status: "idle" | "running" } | { status: "success" | "error"; detail: string };

export const Sandboxes: React.FC<SandboxesProps> = ({ accessToken, userRole }) => {
  const { t } = useTranslation();
  const [form, setForm] = useState<SandboxToolFormValues>(EMPTY_FORM);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [isFormOpen, setFormOpen] = useState(false);
  const [isSaving, setSaving] = useState(false);
  const [connectionTest, setConnectionTest] = useState<ConnectionTest>({ status: "idle" });
  const [usageTool, setUsageTool] = useState<string | null>(null);

  const { data: tools = [], refetch } = useQuery<SandboxTool[]>({
    queryKey: ["sandboxTools"],
    queryFn: () => fetchSandboxTools(accessToken ?? "").then((res) => res.sandbox_tools ?? []),
    enabled: !!accessToken,
  });
  const { data: providers = [] } = useQuery<AvailableSandboxProvider[]>({
    queryKey: ["sandboxProviders"],
    queryFn: () => fetchAvailableSandboxProviders(accessToken ?? "").then((res) => res.providers ?? []),
    enabled: !!accessToken,
  });

  const canManage = isAdminRole(userRole ?? "");
  const providerLabel = (name: string) => providers.find((p) => p.provider_name === name)?.ui_friendly_name ?? name;
  const fallbackCandidates = tools.filter((tool) => tool.sandbox_tool_name !== form.sandbox_tool_name);

  const openCreate = () => {
    setForm(EMPTY_FORM);
    setEditingId(null);
    setConnectionTest({ status: "idle" });
    setFormOpen(true);
  };

  const openEdit = (tool: SandboxTool) => {
    const values: SandboxToolFormValues = {
      sandbox_tool_name: tool.sandbox_tool_name,
      sandbox_provider: tool.litellm_params.sandbox_provider,
      api_base: tool.litellm_params.api_base,
      fallbacks: tool.litellm_params.fallbacks ?? [],
      description: tool.sandbox_tool_info?.description,
    };
    setForm(values);
    setEditingId(tool.sandbox_tool_id ?? null);
    setConnectionTest({ status: "idle" });
    setFormOpen(true);
  };

  const updateForm = (changes: Partial<SandboxToolFormValues>) => {
    setForm((current) => ({ ...current, ...changes }));
    setConnectionTest({ status: "idle" });
  };

  const toggleFallback = (name: string, checked: boolean) =>
    setForm((current) => ({
      ...current,
      fallbacks: checked
        ? [...(current.fallbacks ?? []), name]
        : (current.fallbacks ?? []).filter((fallback) => fallback !== name),
    }));

  const handleTest = async () => {
    if (!accessToken) return;
    setConnectionTest({ status: "running" });
    try {
      const result = await testSandboxToolConnection(accessToken, buildSandboxToolLiteLLMParams(form), editingId);
      setConnectionTest(
        result.status === "success"
          ? { status: "success", detail: String(result.stdout ?? "").trim() }
          : { status: "error", detail: String(result.message ?? "") },
      );
    } catch (error) {
      setConnectionTest({ status: "error", detail: error instanceof Error ? error.message : String(error) });
    }
  };

  const handleSave = async () => {
    if (!accessToken) return;
    setSaving(true);
    try {
      const payload = buildSandboxToolPayload(form);
      await (editingId ? updateSandboxTool(accessToken, editingId, payload) : createSandboxTool(accessToken, payload));
      toast.success(t(editingId ? "sandboxes.toasts.updated" : "sandboxes.toasts.created"));
      setFormOpen(false);
      void refetch();
    } catch (error) {
      toast.error(error instanceof Error ? error.message : t("sandboxes.toasts.saveFailed"));
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (tool: SandboxTool) => {
    if (!accessToken || !tool.sandbox_tool_id) return;
    try {
      await deleteSandboxTool(accessToken, tool.sandbox_tool_id);
      toast.success(t("sandboxes.toasts.deleted"));
      void refetch();
    } catch (error) {
      toast.error(error instanceof Error ? error.message : t("sandboxes.toasts.deleteFailed"));
    }
  };

  const isFormValid = form.sandbox_tool_name.trim() !== "" && form.sandbox_provider !== "";

  return (
    <PageContent>
      <PageHeader>
        <PageHeaderTitle>
          <Box />
          {t("sandboxes.title")}
        </PageHeaderTitle>
        <PageHeaderDescription>{t("sandboxes.subtitle")}</PageHeaderDescription>
        {canManage && (
          <PageHeaderControls>
            <Button onClick={openCreate}>{t("sandboxes.addButton")}</Button>
          </PageHeaderControls>
        )}
      </PageHeader>

      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>{t("sandboxes.table.name")}</TableHead>
            <TableHead>{t("sandboxes.table.provider")}</TableHead>
            <TableHead>{t("sandboxes.table.fallbacks")}</TableHead>
            <TableHead>{t("sandboxes.table.source")}</TableHead>
            <TableHead className="text-right">{t("sandboxes.table.actions")}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {tools.length === 0 && (
            <TableRow>
              <TableCell colSpan={5} className="py-10 text-center text-muted-foreground">
                {t("sandboxes.empty")}
              </TableCell>
            </TableRow>
          )}
          {tools.map((tool) => (
            <TableRow key={tool.sandbox_tool_name}>
              <TableCell className="font-medium">{tool.sandbox_tool_name}</TableCell>
              <TableCell>{providerLabel(tool.litellm_params.sandbox_provider)}</TableCell>
              <TableCell>
                {(tool.litellm_params.fallbacks ?? []).length === 0
                  ? t("sandboxes.table.noFallbacks")
                  : (tool.litellm_params.fallbacks ?? []).map((fallback, index) => (
                      <Badge key={fallback} variant="secondary" className="mr-1">
                        {index + 1}. {fallback}
                      </Badge>
                    ))}
              </TableCell>
              <TableCell>
                <Badge variant="outline">
                  {t(tool.is_from_config ? "sandboxes.table.fromConfig" : "sandboxes.table.fromDb")}
                </Badge>
              </TableCell>
              <TableCell className="space-x-2 text-right">
                <Button variant="outline" size="sm" onClick={() => setUsageTool(tool.sandbox_tool_name)}>
                  {t("sandboxes.table.howToUse")}
                </Button>
                {canManage && !tool.is_from_config && (
                  <>
                    <Button variant="outline" size="sm" onClick={() => openEdit(tool)}>
                      {t("sandboxes.table.edit")}
                    </Button>
                    <Button variant="destructive" size="sm" onClick={() => void handleDelete(tool)}>
                      {t("sandboxes.table.delete")}
                    </Button>
                  </>
                )}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>

      <Dialog open={isFormOpen} onOpenChange={setFormOpen}>
        <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[600px]">
          <DialogHeader>
            <DialogTitle>{t(editingId ? "sandboxes.form.editTitle" : "sandboxes.form.createTitle")}</DialogTitle>
          </DialogHeader>
          <div className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="sandbox-tool-name">{t("sandboxes.form.name")}</Label>
              <Input
                id="sandbox-tool-name"
                value={form.sandbox_tool_name}
                placeholder={t("sandboxes.form.namePlaceholder")}
                onChange={(event) => updateForm({ sandbox_tool_name: event.target.value })}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="sandbox-provider">{t("sandboxes.form.provider")}</Label>
              <Select
                items={providers.map((p) => ({ label: p.ui_friendly_name, value: p.provider_name }))}
                value={form.sandbox_provider === "" ? null : form.sandbox_provider}
                onValueChange={(provider: string | null) => updateForm({ sandbox_provider: provider ?? "" })}
              >
                <SelectTrigger id="sandbox-provider" className="w-full">
                  <SelectValue placeholder={t("sandboxes.form.providerPlaceholder")} />
                </SelectTrigger>
                <SelectContent>
                  {providers.map((provider) => (
                    <SelectItem key={provider.provider_name} value={provider.provider_name}>
                      {provider.ui_friendly_name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-2">
              <Label htmlFor="sandbox-api-key">{t("sandboxes.form.apiKey")}</Label>
              <PasswordInput
                id="sandbox-api-key"
                value={form.api_key ?? ""}
                placeholder={t(editingId ? "sandboxes.form.apiKeyKeep" : "sandboxes.form.apiKeyPlaceholder")}
                onChange={(event) => updateForm({ api_key: event.target.value })}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="sandbox-api-base">{t("sandboxes.form.apiBase")}</Label>
              <Input
                id="sandbox-api-base"
                value={form.api_base ?? ""}
                placeholder={t("sandboxes.form.apiBasePlaceholder")}
                onChange={(event) => updateForm({ api_base: event.target.value })}
              />
            </div>
            <div className="space-y-2">
              <Label>{t("sandboxes.form.fallbacks")}</Label>
              <p className="text-sm text-muted-foreground">{t("sandboxes.form.fallbacksHelp")}</p>
              {fallbackCandidates.length === 0 && (
                <p className="text-sm text-muted-foreground">{t("sandboxes.form.noFallbackCandidates")}</p>
              )}
              {fallbackCandidates.map((tool) => {
                const position = (form.fallbacks ?? []).indexOf(tool.sandbox_tool_name);
                return (
                  <label key={tool.sandbox_tool_name} className="flex items-center gap-2 text-sm">
                    <Checkbox
                      checked={position !== -1}
                      onCheckedChange={(checked) => toggleFallback(tool.sandbox_tool_name, checked === true)}
                    />
                    {tool.sandbox_tool_name} ({providerLabel(tool.litellm_params.sandbox_provider)})
                    {position !== -1 && <Badge variant="secondary">{position + 1}</Badge>}
                  </label>
                );
              })}
            </div>
            {connectionTest.status === "success" && (
              <p role="status" className="text-sm text-green-700">
                {t("sandboxes.form.testSuccess", { output: connectionTest.detail })}
              </p>
            )}
            {connectionTest.status === "error" && (
              <p role="alert" className="text-sm text-destructive">
                {t("sandboxes.form.testFailed", { error: connectionTest.detail })}
              </p>
            )}
          </div>
          <DialogFooter>
            <Button
              variant="outline"
              disabled={form.sandbox_provider === "" || connectionTest.status === "running"}
              onClick={() => void handleTest()}
            >
              {t(connectionTest.status === "running" ? "sandboxes.form.testing" : "sandboxes.form.test")}
            </Button>
            <Button disabled={!isFormValid || isSaving} onClick={() => void handleSave()}>
              {t(editingId ? "sandboxes.form.save" : "sandboxes.form.create")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog open={usageTool !== null} onOpenChange={(open) => !open && setUsageTool(null)}>
        <DialogContent className="sm:max-w-[760px]">
          <DialogHeader>
            <DialogTitle>{t("sandboxes.usage.title", { name: usageTool ?? "" })}</DialogTitle>
          </DialogHeader>
          <pre className="overflow-x-auto rounded-md bg-muted p-4 text-xs">
            {sandboxUsageSnippet(getGatewayBaseUrl(), usageTool ?? "")}
          </pre>
        </DialogContent>
      </Dialog>
    </PageContent>
  );
};
