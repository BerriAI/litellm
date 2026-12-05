import { functionalUpdate, type OnChangeFn, type RowSelectionState } from "@tanstack/react-table";
import { useCallback, useMemo, useState } from "react";

import type { KeyResponse } from "../key_team_helpers/key_list";
import type { TeamKeyTarget } from "./teamKeyBulkActions";

type KeySelection = Readonly<{ scope: string; enabled: boolean; keys: Readonly<Record<string, TeamKeyTarget>> }>;

interface TeamKeySelectionOptions {
  scope: string;
  rows: readonly KeyResponse[];
  allowed: boolean;
  rowsSettled: boolean;
}

const toRowSelection = (keys: Readonly<Record<string, TeamKeyTarget>>): RowSelectionState =>
  Object.fromEntries(Object.keys(keys).map((token) => [token, true]));

export function useTeamKeySelection({ scope, rows, allowed, rowsSettled }: TeamKeySelectionOptions) {
  const [selection, setSelection] = useState<KeySelection>({ scope, enabled: false, keys: {} });
  if (selection.scope !== scope) {
    setSelection({ scope, enabled: selection.enabled, keys: {} });
  }
  const selectionMode = allowed && selection.enabled;
  const selectedKeys = useMemo(() => Object.values(selection.keys), [selection.keys]);
  const rowSelection = useMemo(() => toRowSelection(selection.keys), [selection.keys]);
  const onRowSelectionChange = useCallback<OnChangeFn<RowSelectionState>>(
    (updater) =>
      setSelection((current) => {
        const selected = functionalUpdate(updater, toRowSelection(current.keys));
        const tokens = Object.keys(selected).filter((token) => selected[token]);
        const keys = Object.fromEntries(
          tokens.map((token) => [
            token,
            current.keys[token] ?? { token, key_alias: rows.find((row) => row.token === token)?.key_alias },
          ]),
        );
        return { ...current, keys };
      }),
    [rows],
  );
  const setSelectionMode = useCallback(
    (enabled: boolean) => setSelection((current) => ({ ...current, enabled, keys: {} })),
    [],
  );
  const deselect = useCallback(
    (tokens: readonly string[]) =>
      setSelection((current) => ({
        ...current,
        keys: Object.fromEntries(Object.entries(current.keys).filter(([token]) => !tokens.includes(token))),
      })),
    [],
  );

  return {
    selectionMode,
    rowsSettled,
    rowsSelectable: selectionMode && rowsSettled,
    selectedKeys,
    rowSelection,
    onRowSelectionChange,
    setSelectionMode,
    deselect,
  };
}
