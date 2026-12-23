import { createContext } from "react";
import type { LiteAdminSession } from "./useLiteAdmin";

export type ManagementSession = Omit<LiteAdminSession, "inferenceBaseUrl">;
export type LiteAdminState = {
  access: LiteAdminSession["access"];
  pageContainer: HTMLDivElement | null;
  setPageContainer: (container: HTMLDivElement | null) => void;
};

export const LiteAdminContext = createContext<LiteAdminState | null>(null);
