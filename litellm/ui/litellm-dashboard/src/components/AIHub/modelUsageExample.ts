import { isDecisionMode } from "@/lib/decisionModels";

const chatCompletionsExample = (baseUrl: string, model: string): string => `import openai

client = openai.OpenAI(
    api_key="your_api_key",
    base_url=${JSON.stringify(baseUrl)}  # Your LiteLLM Proxy URL
)

response = client.chat.completions.create(
    model=${JSON.stringify(model)},
    messages=[
        {
            "role": "user",
            "content": "Hello, how are you?"
        }
    ]
)

print(response.choices[0].message.content)`;

const systemOneExample = (baseUrl: string, model: string, keyHeaderName: string): string => `import requests

response = requests.post(
    ${JSON.stringify(`${baseUrl}/v1/systemone`)},  # Your LiteLLM Proxy URL
    headers={${JSON.stringify(keyHeaderName)}: "Bearer your_api_key"},
    json={
        "model": ${JSON.stringify(model)},
        "state": "I was charged twice for my subscription this month.",
        "questions": {
            "wants_refund": {
                "type": "noul",
                "instructions": "Is the customer asking for money back?"
            }
        }
    }
)

print(response.json()["answers"])`;

const extractionExample = (baseUrl: string, model: string, keyHeaderName: string): string => `import requests

response = requests.post(
    ${JSON.stringify(`${baseUrl}/v1/extraction`)},  # Your LiteLLM Proxy URL
    headers={${JSON.stringify(keyHeaderName)}: "Bearer your_api_key"},
    json={
        "model": ${JSON.stringify(model)},
        "state": "Invoice #4471 from Acme Tools. Total $174.00, due in 30 days.",
        "fields": {
            "vendor": {"type": "text", "instructions": "Who sent the invoice?"},
            "total": {"type": "number", "unit": "USD"}
        }
    }
)

print(response.json()["answers"])`;

const rerankExample = (baseUrl: string, model: string, keyHeaderName: string): string => `import requests

response = requests.post(
    ${JSON.stringify(`${baseUrl}/v1/rerank`)},  # Your LiteLLM Proxy URL
    headers={${JSON.stringify(keyHeaderName)}: "Bearer your_api_key"},
    json={
        "model": ${JSON.stringify(model)},
        "query": "What is the capital of France?",
        "documents": [
            "Paris is the capital of France.",
            "Berlin is the capital of Germany.",
            "Madrid is the capital of Spain."
        ],
        "top_n": 2
    }
)

print(response.json()["results"])`;

export const hasDedicatedUsageExample = (mode: string | null | undefined): boolean =>
  mode === "rerank" || isDecisionMode(mode);

export const modelUsageExample = (
  mode: string | null | undefined,
  baseUrl: string,
  model: string,
  keyHeaderName: string,
): string => {
  if (mode === "extraction") {
    return extractionExample(baseUrl, model, keyHeaderName);
  }
  if (mode === "rerank") {
    return rerankExample(baseUrl, model, keyHeaderName);
  }
  return isDecisionMode(mode)
    ? systemOneExample(baseUrl, model, keyHeaderName)
    : chatCompletionsExample(baseUrl, model);
};
