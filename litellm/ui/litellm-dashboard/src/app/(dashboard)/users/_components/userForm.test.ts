import { describe } from "vitest";

import { checkEditForm } from "../../../../../tests/forms/checkEditForm";
import { userForm } from "./userForm";

const permission = {
  skills: ["skill"],
  mcp_servers: ["server"],
  mcp_access_groups: ["group"],
  mcp_toolsets: ["toolset"],
  mcp_tool_permissions: { server: ["read"] },
};
const user = {
  user_email: "a@example.com",
  user_alias: "Alias",
  user_role: "internal_user",
  models: ["model-a"],
  max_budget: 0.004,
  budget_duration: "30d",
  rollover_max_budget: 7.5,
  tpm_limit: 1000,
  rpm_limit: 10,
  max_parallel_requests: 3,
  budget_limits: [{ budget_duration: "24h", max_budget: 20 }],
  model_max_budget: { "model-a": { budget_limit: 5, time_period: "30d", tpm_limit: 9 } },
  metadata: { team: "x" },
  object_permission: permission,
};

describe("userForm", () => checkEditForm(userForm, user));
