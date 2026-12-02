const curlPost = (route: string, body: string, authorization = "<your-master-key>"): string =>
  `curl -X POST '<your_proxy_base_url>${route}' \\
  -H 'Authorization: Bearer ${authorization}' \\
  -H 'Content-Type: application/json' \\
  -d '${body}'`;

const chatCompletionBody = (extraField = ""): string => `{
    "model": "<your_model_name>",
    "messages": [{"role": "user", "content": "Hey, how is it going?"}]${extraField}
  }`;

const requestWithNewKey = (keyBody: string): string =>
  [
    curlPost("/key/generate", keyBody),
    curlPost("/chat/completions", chatCompletionBody(), "<key-from-the-response-above>"),
  ].join("\n\n");

export const OPENAI_SDK_PYTHON_CODE = `from openai import OpenAI
client = OpenAI(
  base_url="<your_proxy_base_url>",
  api_key="<your_proxy_key>"
)

completion = client.chat.completions.create(
  model="<your_model_name>",
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
  ],
  user="my-customer-id"
)

print(completion.choices[0].message)`;

export const BUDGET_EXAMPLE_TARGETS = ["key", "customer", "organization", "project", "tag"] as const;

export type BudgetExampleTarget = (typeof BUDGET_EXAMPLE_TARGETS)[number];

interface BudgetExample {
  assign: string;
  request: string;
}

export const BUDGET_EXAMPLES: Record<BudgetExampleTarget, BudgetExample> = {
  key: {
    assign: curlPost("/key/generate", `{"budget_id": "<BUDGET_ID>"}`),
    request: curlPost("/chat/completions", chatCompletionBody(), "<key-from-the-response-above>"),
  },
  customer: {
    assign: curlPost("/customer/new", `{"user_id": "my-customer-id", "budget_id": "<BUDGET_ID>"}`),
    request: curlPost("/chat/completions", chatCompletionBody(`,\n    "user": "my-customer-id"`), "<your_proxy_key>"),
  },
  organization: {
    assign: curlPost("/organization/new", `{"organization_alias": "my-organization", "budget_id": "<BUDGET_ID>"}`),
    request: requestWithNewKey(`{"organization_id": "<ORGANIZATION_ID>"}`),
  },
  project: {
    assign: curlPost(
      "/project/new",
      `{"project_alias": "my-project", "team_id": "<TEAM_ID>", "budget_id": "<BUDGET_ID>"}`,
    ),
    request: requestWithNewKey(`{"project_id": "<PROJECT_ID>", "team_id": "<TEAM_ID>"}`),
  },
  tag: {
    assign: curlPost("/tag/new", `{"name": "my-tag", "budget_id": "<BUDGET_ID>"}`),
    request: curlPost(
      "/chat/completions",
      chatCompletionBody(`,\n    "metadata": {"tags": ["my-tag"]}`),
      "<your_proxy_key>",
    ),
  },
};
