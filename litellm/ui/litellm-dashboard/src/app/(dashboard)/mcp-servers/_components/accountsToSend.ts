import type { AccountsEdit, AuthProfileInput } from "./AuthProfileEditor";

/** The accounts a save sends: none unless the form shows them, and "invalid" stops the save. */
export const accountsToSend = (edit: AccountsEdit, shown: boolean): AuthProfileInput[] | "invalid" | undefined => {
  if (!shown || !edit) return undefined;
  return edit.isValid ? edit.list : "invalid";
};
