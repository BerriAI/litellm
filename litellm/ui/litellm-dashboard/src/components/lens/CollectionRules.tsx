"use client";

import { useState } from "react";
import { useQueryStates, parseAsStringLiteral, parseAsString } from "nuqs";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Plus, Search, ChevronRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from "@/components/ui/dialog";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableHeader, TableHead, TableBody, TableRow, TableCell } from "@/components/ui/table";
import { $api } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { toast } from "@/lib/toast";

export const scopes = ["organization", "team", "user", "key"] as const;
export const rulePath = "/lens/collection/rules" as const;
type Rule = components["schemas"]["EntityRule"];
const choices = ["inherit", "on", "off"] as const;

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

export function CollectionRules() {
  const { t } = useTranslation();
  const cache = useQueryClient();
  const [{ kind, id }, setScope] = useQueryStates({ kind: parseAsStringLiteral(scopes), id: parseAsString });
  const [picking, setPicking] = useState(false);
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState(0);
  const rules = $api.useQuery("get", rulePath, { params: { query: { rules_only: true, offset: page, limit: 25 } } });
  const scopeQuery = kind && id ? { kind, entity_id: id } : undefined;
  const pickerOpen = picking || Boolean(scopeQuery);
  const picker = $api.useQuery(
    "get",
    rulePath,
    {
      params: {
        query: { rules_only: false, query: search, offset, limit: 25, ...scopeQuery },
      },
    },
    { enabled: pickerOpen },
  );
  const save = $api.useMutation("put", "/lens/collection/rules/{kind}/{entity_id}", {
    onError: (e) => toast.fromError(e),
    onSuccess: async () => {
      await Promise.all(
        [rulePath, "/lens/collection", "/lens/collection/me"].map((p) =>
          cache.invalidateQueries({ queryKey: ["get", p] }),
        ),
      );
      close();
    },
  });
  function close() {
    setPicking(false);
    setSearch("");
    setOffset(0);
    void setScope({ kind: null, id: null });
  }
  const change = (rule: Rule, v: boolean | null) =>
    save.mutate({ params: { path: { kind: rule.kind, entity_id: rule.id } }, body: { enabled: v } });
  function openPicker() {
    setSearch("");
    setOffset(0);
    setPicking(true);
  }
  function selectScope(rule: Rule) {
    setSearch("");
    setOffset(0);
    void setScope({ kind: rule.kind, id: rule.id });
  }
  const emptyMessage = rules.isPending ? t("lensControls.loading") : t("lensCollection.noRules");
  const table = rules.data ?? [];
  const selected = scopeQuery ? picker.data?.[0] : undefined;
  function pages(start: number, set: (n: number) => void, count: number) {
    if (!start && count < 25) return null;
    return (
      <div className="flex justify-end gap-1 py-1">
        <Button size="sm" variant="ghost" disabled={!start} onClick={() => set(start - 25)}>
          {t("lensCollection.previous")}
        </Button>
        <Button size="sm" variant="ghost" disabled={count < 25} onClick={() => set(start + 25)}>
          {t("lensCollection.next")}
        </Button>
      </div>
    );
  }
  return (
    <section className="space-y-4">
      <div className="flex items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold">{t("lensCollection.rules")}</h2>
          <p className="mt-1 text-sm text-muted-foreground">{t("lensCollection.ruleHelp")}</p>
        </div>
        <Button size="sm" variant="outline" onClick={openPicker}>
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
      {pages(page, setPage, table.length)}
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
          {scopeQuery ? (
            <>
              {selected ? (
                <div className="flex items-center justify-between gap-4">
                  <Label>{t("lensCollection.rule")}</Label>
                  <RuleValue rule={selected} disabled={save.isPending} onChange={(v) => change(selected, v)} />
                </div>
              ) : (
                <p>{picker.isPending ? t("lensControls.loading") : t("lensCollection.noMatch")}</p>
              )}
            </>
          ) : (
            <>
              <div className="relative">
                <Search aria-hidden className="absolute top-2.5 left-3 size-4 text-muted-foreground" />
                <Input
                  autoFocus
                  className="pl-9"
                  placeholder={t("lensCollection.search")}
                  aria-label={t("lensCollection.find")}
                  value={search}
                  onChange={(e) => {
                    setSearch(e.target.value);
                    setOffset(0);
                  }}
                />
              </div>
              <div className="-mx-1 max-h-72 overflow-y-auto">
                {picker.data?.map((r) => (
                  <button
                    type="button"
                    key={r.kind + r.id}
                    className="flex w-full items-center gap-2 rounded-md px-2 py-2.5 text-left text-sm hover:bg-muted focus-visible:outline-ring"
                    onClick={() => selectScope(r)}
                  >
                    <span className="min-w-0 flex-1 truncate font-medium">{r.name}</span>
                    <span className="text-xs text-muted-foreground">{t(`lensCollection.scopes.${r.kind}`)}</span>
                    <ChevronRight className="size-4 text-muted-foreground" />
                  </button>
                ))}
                {!picker.data?.length && (
                  <p className="p-3 text-sm text-muted-foreground">
                    {picker.isPending ? t("lensControls.loading") : t("lensCollection.noMatch")}
                  </p>
                )}
              </div>
              {pages(offset, setOffset, picker.data?.length ?? 0)}
            </>
          )}
          {picker.isError && (
            <Button variant="outline" onClick={() => void picker.refetch()}>
              {t("lensWorkspace.retry")}
            </Button>
          )}
        </DialogContent>
      </Dialog>
    </section>
  );
}
