const curlPost = (route: string, body: string): string =>
  `curl -X POST '<your_proxy_base_url>${route}' \\
  -H 'Authorization: Bearer <your-master-key>' \\
  -H 'Content-Type: application/json' \\
  -d '${body}'`;

export const BUDGET_EXAMPLE_TARGETS = ["key", "customer", "organization", "project", "tag"] as const;

export type BudgetExampleTarget = (typeof BUDGET_EXAMPLE_TARGETS)[number];

interface BudgetExample {
  existing: string;
  create: string;
}

export const BUDGET_EXAMPLES: Record<BudgetExampleTarget, BudgetExample> = {
  key: {
    existing: curlPost("/key/update", `{"key": "<KEY>", "budget_id": "<BUDGET_ID>"}`),
    create: curlPost("/key/generate", `{"budget_id": "<BUDGET_ID>"}`),
  },
  customer: {
    existing: curlPost("/customer/update", `{"user_id": "<CUSTOMER_ID>", "budget_id": "<BUDGET_ID>"}`),
    create: curlPost("/customer/new", `{"user_id": "my-customer-id", "budget_id": "<BUDGET_ID>"}`),
  },
  organization: {
    existing: curlPost("/organization/update", `{"organization_id": "<ORGANIZATION_ID>", "budget_id": "<BUDGET_ID>"}`),
    create: curlPost("/organization/new", `{"organization_alias": "my-organization", "budget_id": "<BUDGET_ID>"}`),
  },
  project: {
    existing: curlPost("/project/update", `{"project_id": "<PROJECT_ID>", "budget_id": "<BUDGET_ID>"}`),
    create: curlPost(
      "/project/new",
      `{"project_alias": "my-project", "team_id": "<TEAM_ID>", "budget_id": "<BUDGET_ID>"}`,
    ),
  },
  tag: {
    existing: curlPost("/tag/update", `{"name": "<TAG_NAME>", "budget_id": "<BUDGET_ID>"}`),
    create: curlPost("/tag/new", `{"name": "my-tag", "budget_id": "<BUDGET_ID>"}`),
  },
};
