const curlPost = (route: string, body: string): string =>
  `curl -X POST '<your_proxy_base_url>${route}' \\
  -H 'Authorization: Bearer <your-master-key>' \\
  -H 'Content-Type: application/json' \\
  -d '${body}'`;

export const BUDGET_EXAMPLE_TARGETS = ["key", "customer", "organization", "project", "tag"] as const;

export type BudgetExampleTarget = (typeof BUDGET_EXAMPLE_TARGETS)[number];

export const BUDGET_UPDATE_EXAMPLES = {
  key: curlPost("/key/update", `{"key": "<KEY>", "budget_id": "<BUDGET_ID>"}`),
  customer: curlPost("/customer/update", `{"user_id": "<CUSTOMER_ID>", "budget_id": "<BUDGET_ID>"}`),
  tag: curlPost("/tag/update", `{"name": "<TAG_NAME>", "budget_id": "<BUDGET_ID>"}`),
} as const;

export const hasBudgetUpdateExample = (target: BudgetExampleTarget): target is keyof typeof BUDGET_UPDATE_EXAMPLES =>
  target in BUDGET_UPDATE_EXAMPLES;

export const BUDGET_CREATE_EXAMPLES: Record<BudgetExampleTarget, string> = {
  key: curlPost("/key/generate", `{"budget_id": "<BUDGET_ID>"}`),
  customer: curlPost("/customer/new", `{"user_id": "my-customer-id", "budget_id": "<BUDGET_ID>"}`),
  organization: curlPost("/organization/new", `{"organization_alias": "my-organization", "budget_id": "<BUDGET_ID>"}`),
  project: curlPost(
    "/project/new",
    `{"project_alias": "my-project", "team_id": "<TEAM_ID>", "budget_id": "<BUDGET_ID>"}`,
  ),
  tag: curlPost("/tag/new", `{"name": "my-tag", "budget_id": "<BUDGET_ID>"}`),
};
