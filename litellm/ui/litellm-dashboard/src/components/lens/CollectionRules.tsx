"use client";

import { useState } from "react";
import { useQueryStates, parseAsStringLiteral, parseAsString } from "nuqs";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Plus } from "lucide-react";
import { invalidateKeyQueries, useInfiniteKeys } from "@/app/(dashboard)/hooks/keys/useKeys";
import { useOrganizations } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import { invalidateTeamQueries } from "@/app/(dashboard)/hooks/teams/useTeams";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import OrganizationDropdown from "@/components/common_components/OrganizationDropdown";
import TeamDropdown from "@/components/common_components/team_dropdown";
import UserDropdown from "@/components/common_components/UserDropdown";
import { PaginatedSearchSelect } from "@/components/shared/PaginatedSearchSelect";
import { keyUpdateCall } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from "@/components/ui/dialog";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableHeader, TableHead, TableBody, TableRow, TableCell } from "@/components/ui/table";
import { $api, fetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { toast } from "@/lib/toast";

export const scopes = ["organization", "team", "user", "key"] as const;
export const rulePath = "/lens/collection/rules" as const;
type Rule = components["schemas"]["EntityRule"];
type Scope = (typeof scopes)[number];
const choices = ["inherit", "on", "off"] as const;

/** A key or team carries its own Lens switch. A user or organization has a rule saved with the gateway default. */
async function saveSetting(accessToken: string, kind: Scope, id: string, enabled: boolean | null): Promise<void> {
  if (kind === "key") {
    await keyUpdateCall(accessToken, { key: id, lens_enabled: enabled });
  } else if (kind === "team") {
    await fetchClient.PATCH("/team/{team_id}", {
      params: { path: { team_id: id } },
      body: { metadata: { lens_enabled: enabled } },
    });
  } else {
    await fetchClient.PUT("/lens/collection/rules/{kind}/{entity_id}", {
      params: { path: { kind, entity_id: id } },
      body: { enabled },
    });
  }
}

export function RuleValue({
  rule,
  disabled,
  onChange,
}: {
  rule: Rule;
  disabled: boolean;
  onChange: (value: boolean | null) => void;
}) {
  const { t } = useTranslation();
  const explicit = rule.setting ? "on" : "off";
  const items = choices.map((value) => ({ value, label: t(`lensCollection.choices.${value}`) }));
  return (
    <Select
      items={items}
      value={rule.setting === null ? "inherit" : explicit}
      disabled={disabled}
      onValueChange={(v) => {
        if (v) onChange(v === "inherit" ? null : v === "on");
      }}
    >
      <SelectTrigger aria-label={t("lensCollection.ruleFor", { name: rule.name })} className="min-w-25">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {items.map((i) => (
          <SelectItem key={i.value} value={i.value}>
            {i.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

function RulesTable({
  table,
  saving,
  failed,
  retry,
  change,
  emptyMessage,
}: {
  table: readonly Rule[];
  saving: boolean;
  failed: boolean;
  retry: () => void;
  change: (rule: Rule, enabled: boolean | null) => void;
  emptyMessage: string;
}) {
  const { t } = useTranslation();
  return (
    <div className="overflow-hidden rounded-lg border">
      <Table>
        <TableHeader>
          <TableRow className="bg-muted/40">
            <TableHead>{t("lensCollection.name")}</TableHead>
            <TableHead>{t("lensCollection.scope")}</TableHead>
            <TableHead>{t("lensCollection.effective")}</TableHead>
            <TableHead className="w-30">{t("lensCollection.rule")}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {table.map((rule) => (
            <TableRow key={rule.kind + rule.id}>
              <TableCell className="max-w-60 truncate font-medium" title={rule.name}>
                {rule.name}
              </TableCell>
              <TableCell>{t(`lensCollection.scopes.${rule.kind}`)}</TableCell>
              <TableCell title={t(`lensCollection.reasons.${rule.effective.source}`)}>
                {rule.effective.enabled ? t("lensControls.on") : t("lensControls.off")}
              </TableCell>
              <TableCell>
                <RuleValue rule={rule} disabled={saving} onChange={(v) => change(rule, v)} />
              </TableCell>
            </TableRow>
          ))}
          {!table.length && (
            <TableRow>
              <TableCell colSpan={4} className="h-16 text-center text-muted-foreground">
                {failed ? (
                  <Button variant="link" onClick={retry}>
                    {t("lensWorkspace.retry")}
                  </Button>
                ) : (
                  emptyMessage
                )}
              </TableCell>
            </TableRow>
          )}
        </TableBody>
      </Table>
    </div>
  );
}

function KeyPicker({ onChange }: { onChange: (token: string | null) => void }) {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const keys = useInfiniteKeys(25, { search: search || undefined });
  const options = (keys.data?.pages ?? [])
    .flatMap((page) => page.keys)
    .filter((key) => key.team_id !== "litellm-dashboard")
    .map((key) => ({ value: key.token, label: key.key_alias || key.key_name, sublabel: key.team_id ?? undefined }));
  return (
    <PaginatedSearchSelect
      options={options}
      value={null}
      onValueChange={onChange}
      onSearchChange={setSearch}
      onLoadMore={() => void keys.fetchNextPage()}
      hasNextPage={keys.hasNextPage}
      isLoading={keys.isLoading}
      isFetchingNextPage={keys.isFetchingNextPage}
      placeholder={t("lensCollection.search")}
      emptyText={t("lensCollection.noMatch")}
      loadingText={t("lensControls.loading")}
    />
  );
}

function ScopePicker({ managed, onChoose }: { managed: boolean; onChoose: (kind: Scope, id: string) => void }) {
  const { t } = useTranslation();
  const [kind, setKind] = useState<Scope>("team");
  const organizations = useOrganizations();
  const offered = scopes.filter((scope) => managed || scope === "team" || scope === "key");
  const items = offered.map((value) => ({ value, label: t(`lensCollection.scopes.${value}`) }));
  const choose = (id: string | null) => {
    if (id) onChoose(kind, id);
  };
  return (
    <div className="space-y-3">
      <Select
        items={items}
        value={kind}
        onValueChange={(v) => {
          if (v) setKind(v);
        }}
      >
        <SelectTrigger aria-label={t("lensCollection.scope")}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {items.map((i) => (
            <SelectItem key={i.value} value={i.value}>
              {i.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {kind === "team" && <TeamDropdown onChange={choose} />}
      {kind === "user" && <UserDropdown onChange={choose} />}
      {kind === "organization" && (
        <OrganizationDropdown
          organizations={organizations.data}
          loading={organizations.isLoading}
          onChange={choose}
          style={{ minWidth: 0 }}
        />
      )}
      {kind === "key" && <KeyPicker onChange={choose} />}
    </div>
  );
}

const pageSize = 25;

export function CollectionRules({ managed }: { managed: boolean }) {
  const { t } = useTranslation();
  const cache = useQueryClient();
  const { accessToken } = useAuthorized();
  const [{ kind, id }, setScope] = useQueryStates({ kind: parseAsStringLiteral(scopes), id: parseAsString });
  const [picking, setPicking] = useState(false);
  const [page, setPage] = useState(0);
  const rules = $api.useQuery("get", rulePath, { params: { query: { offset: page, limit: pageSize + 1 } } });
  const scopeQuery = kind && id ? { kind, entity_id: id } : undefined;
  const pickerOpen = picking || Boolean(scopeQuery);
  const picked = $api.useQuery("get", rulePath, { params: { query: scopeQuery } }, { enabled: Boolean(scopeQuery) });
  const save = useMutation({
    mutationFn: (change: { rule: Rule; enabled: boolean | null }) =>
      saveSetting(accessToken ?? "", change.rule.kind, change.rule.id, change.enabled),
    onError: (e) => toast.fromError(e),
    onSuccess: async (_saved, change) => {
      if (change.enabled === null && table.length === 1 && page > 0) setPage(page - pageSize);
      await Promise.all([
        ...[rulePath, "/lens/collection/me"].map((p) => cache.invalidateQueries({ queryKey: ["get", p] })),
        invalidateKeyQueries(cache),
        invalidateTeamQueries(cache),
      ]);
      close();
    },
  });
  function close() {
    setPicking(false);
    void setScope({ kind: null, id: null });
  }
  const change = (rule: Rule, enabled: boolean | null) => save.mutate({ rule, enabled });
  const emptyMessage = rules.isPending ? t("lensControls.loading") : t("lensCollection.noRules");
  const fetched = rules.data ?? [];
  const table = fetched.slice(0, pageSize);
  const selected = scopeQuery ? picked.data?.[0] : undefined;
  return (
    <section className="space-y-4">
      <div className="flex items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold">{t("lensCollection.rules")}</h2>
          <p className="mt-1 text-sm text-muted-foreground">{t("lensCollection.ruleHelp")}</p>
        </div>
        <Button size="sm" variant="outline" onClick={() => setPicking(true)}>
          <Plus />
          {t("lensCollection.chooseScope")}
        </Button>
      </div>
      <RulesTable
        table={table}
        saving={save.isPending}
        failed={rules.isError}
        retry={() => void rules.refetch()}
        change={change}
        emptyMessage={emptyMessage}
      />
      {(page > 0 || fetched.length > pageSize) && (
        <div className="flex justify-end gap-1 py-1">
          <Button size="sm" variant="ghost" disabled={!page} onClick={() => setPage(page - pageSize)}>
            {t("lensCollection.previous")}
          </Button>
          <Button
            size="sm"
            variant="ghost"
            disabled={fetched.length <= pageSize}
            onClick={() => setPage(page + pageSize)}
          >
            {t("lensCollection.next")}
          </Button>
        </div>
      )}
      <Dialog
        open={pickerOpen}
        onOpenChange={(open) => {
          if (!open) close();
        }}
      >
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>{selected ? selected.name : t("lensCollection.chooseScope")}</DialogTitle>
            <DialogDescription>
              {selected ? t(`lensCollection.scopes.${selected.kind}`) : t("lensCollection.find")}
            </DialogDescription>
          </DialogHeader>
          {scopeQuery && selected && (
            <div className="flex items-center justify-between gap-4">
              <Label>{t("lensCollection.rule")}</Label>
              <RuleValue rule={selected} disabled={save.isPending} onChange={(v) => change(selected, v)} />
            </div>
          )}
          {scopeQuery && !selected && (
            <p>{picked.isPending ? t("lensControls.loading") : t("lensCollection.noMatch")}</p>
          )}
          {!scopeQuery && (
            <ScopePicker managed={managed} onChoose={(scope, entity) => void setScope({ kind: scope, id: entity })} />
          )}
          {picked.isError && (
            <Button variant="outline" onClick={() => void picked.refetch()}>
              {t("lensWorkspace.retry")}
            </Button>
          )}
        </DialogContent>
      </Dialog>
    </section>
  );
}
