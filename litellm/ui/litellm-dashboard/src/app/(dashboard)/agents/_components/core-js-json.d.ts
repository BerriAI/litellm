declare module "core-js-pure/actual/json" {
  type RawJSON = { readonly rawJSON: string };
  export function isRawJSON(value: unknown): value is RawJSON;
  export function rawJSON(source: string): RawJSON;
  export function parse(
    text: string,
    reviver: (key: string, value: unknown, context: { source?: string }) => unknown,
  ): unknown;
  export const stringify: typeof JSON.stringify;
}
