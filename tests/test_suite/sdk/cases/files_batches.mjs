import OpenAI from "openai";

const baseURL = process.env.LITELLM_SDK_BASE_URL;
const args = JSON.parse(process.env.LITELLM_SDK_ARGS ?? "{}");

const client = new OpenAI({
  apiKey: process.env.LITELLM_SDK_KEY,
  baseURL: new URL("/v1", baseURL).href,
  maxRetries: 0,
  timeout: 30_000,
});

const outcome = async (call) => {
  try {
    const value = await call();
    return { ok: true, data_length: value?.data?.length ?? null };
  } catch (error) {
    return {
      ok: false,
      class: error.constructor.name,
      is_api_error: error instanceof OpenAI.APIError,
      status: error.status ?? null,
      type: error.type ?? null,
      code: error.code ?? null,
    };
  }
};

const report = {
  file_unknown: await outcome(() => client.files.retrieve(args.file_id)),
  file_delete_unknown: await outcome(() => client.files.delete(args.file_id)),
  file_content_unknown: await outcome(() => client.files.content(args.file_id)),
  batch_unknown: await outcome(() => client.batches.retrieve(args.batch_id)),
  batch_cancel_unknown: await outcome(() => client.batches.cancel(args.batch_id)),
  files_list: await outcome(() => client.files.list()),
  batches_list: await outcome(() => client.batches.list()),
};
console.log(JSON.stringify(report));
