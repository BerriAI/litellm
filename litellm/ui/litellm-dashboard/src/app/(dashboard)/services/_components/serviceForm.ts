import { z } from "zod";

import type { KeySource, ServiceDefinition } from "@/app/(dashboard)/hooks/services/useServices";
import i18n from "@/i18n/i18n";

type HttpService = Extract<ServiceDefinition, { type: "http" }>;
type Placement = HttpService["auth"][number];

export const METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"] as const;
export const SERVICE_TYPES = ["http", "postgres"] as const;
export const MAX_KEYS = 8;
export const EACH_PERSON = "user";
export const SHARED_DEFAULT = "default";

const LOCAL_HOSTS: ReadonlySet<string> = new Set(["localhost", "127.0.0.1", "[::1]"]);

const keyShape = {
  place: z.enum(["header", "basic", "query"]),
  name: z.string(),
  prefix: z.string(),
  username: z.string(),
  ref: z.string(),
};

const ruleShape = {
  methods: z.array(z.enum(METHODS)),
  paths: z.string(),
  needsApproval: z.boolean(),
};

const serviceShape = {
  name: z.string(),
  type: z.enum(SERVICE_TYPES),
  enabled: z.boolean(),
  source: z.string(),
  howToUse: z.string(),
  url: z.string(),
  extraHosts: z.string(),
  keys: z.array(z.object(keyShape)),
  rules: z.array(z.object(ruleShape)),
  host: z.string(),
  database: z.string(),
  tls: z.boolean(),
  caCert: z.string(),
  usernameRef: z.string(),
  passwordRef: z.string(),
};

const formShape = z.object(serviceShape);
export type ServiceFormValues = z.output<typeof formShape>;
type FormKey = ServiceFormValues["keys"][number];
type FormRule = ServiceFormValues["rules"][number];

export const NEW_KEY: FormKey = { place: "header", name: "Authorization", prefix: "Bearer", username: "", ref: "" };
export const NEW_RULE: FormRule = { methods: ["GET", "HEAD"], paths: "/*", needsApproval: false };

const NEW_SERVICE: ServiceFormValues = {
  name: "",
  type: "http",
  enabled: true,
  source: SHARED_DEFAULT,
  howToUse: "",
  url: "",
  extraHosts: "",
  keys: [NEW_KEY],
  rules: [NEW_RULE],
  host: "",
  database: "",
  tls: true,
  caCert: "",
  usernameRef: "",
  passwordRef: "",
};

const lines = (text: string): string[] =>
  text
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line !== "");

const toFormKey = (placement: Placement): FormKey => {
  const blank: FormKey = { place: placement.in, name: "", prefix: "", username: "", ref: placement.ref ?? "" };
  switch (placement.in) {
    case "header":
      return { ...blank, name: placement.name, prefix: placement.prefix ?? "" };
    case "basic":
      return { ...blank, username: placement.username ?? "" };
    case "query":
      return { ...blank, name: placement.name };
  }
};

export const toFormValues = (service: ServiceDefinition | null): ServiceFormValues => {
  if (service === null) return NEW_SERVICE;
  const common = {
    ...NEW_SERVICE,
    name: service.name,
    enabled: service.enabled,
    source: service.source,
    howToUse: service.how_to_use,
  };
  if (service.type === "http") {
    return {
      ...common,
      type: "http",
      url: service.url,
      extraHosts: service.extra_hosts.join("\n"),
      keys: service.auth.map(toFormKey),
      rules: service.allow.map(({ methods, paths, approval }) => ({
        methods,
        paths: paths.join("\n"),
        needsApproval: approval === "required",
      })),
    };
  }
  return {
    ...common,
    type: "postgres",
    host: service.host,
    database: service.database,
    tls: service.tls === "required",
    caCert: service.ca_cert ?? "",
    usernameRef: service.auth.username_ref,
    passwordRef: service.auth.password_ref,
  };
};

export const keysInUse = <T>(source: string, keys: readonly T[]): readonly T[] =>
  source === EACH_PERSON ? keys.slice(0, 1) : keys;

const toPlacement = (key: FormKey, source: string): Placement => {
  const ref = source === EACH_PERSON ? null : key.ref.trim();
  switch (key.place) {
    case "header":
      return { in: "header", name: key.name.trim(), prefix: key.prefix.trim() || null, ref };
    case "basic":
      return { in: "basic", username: key.username.trim() || null, ref };
    case "query":
      return { in: "query", name: key.name.trim(), ref };
  }
};

export const toDefinition = (values: ServiceFormValues): ServiceDefinition => {
  const common = {
    name: values.name.trim(),
    enabled: values.enabled,
    source: values.source,
    how_to_use: values.howToUse.trim(),
  };
  if (values.type === "http") {
    return {
      ...common,
      type: "http",
      url: values.url.trim(),
      extra_hosts: lines(values.extraHosts),
      auth: keysInUse(values.source, values.keys).map((key) => toPlacement(key, values.source)),
      allow: values.rules.map(({ methods, paths, needsApproval }) => ({
        methods,
        paths: lines(paths),
        approval: needsApproval ? "required" : null,
      })),
    };
  }
  return {
    ...common,
    type: "postgres",
    host: values.host.trim(),
    database: values.database.trim(),
    tls: values.tls ? "required" : "off",
    ca_cert: values.caCert.trim() || null,
    auth: { username_ref: values.usernameRef.trim(), password_ref: values.passwordRef.trim() },
  };
};

const isSafeUrl = (text: string): boolean => {
  if (!URL.canParse(text)) return false;
  const { protocol, hostname } = new URL(text);
  return protocol === "https:" || (protocol === "http:" && LOCAL_HOSTS.has(hostname));
};

const filled = (text: string): boolean => text.trim() !== "";

interface Problem {
  readonly path: readonly (string | number)[];
  readonly message: string;
}

const required = (path: Problem["path"], text: string): readonly Problem[] =>
  filled(text) ? [] : [{ path, message: i18n.t("services.errors.required") }];

const refProblems = (
  path: Problem["path"],
  ref: string,
  prefixes: readonly string[] | undefined,
): readonly Problem[] => {
  if (!filled(ref)) return required(path, ref);
  if (prefixes === undefined || prefixes.some((prefix) => prefix !== "" && ref.trim().startsWith(prefix))) return [];
  const message =
    prefixes.length === 0
      ? i18n.t("services.errors.noPrefixes")
      : i18n.t("services.errors.refPrefix", { prefixes: prefixes.join(", ") });
  return [{ path, message }];
};

const keyProblems = (
  key: FormKey,
  index: number,
  source: string,
  prefixes: readonly string[] | undefined,
): readonly Problem[] => [
  ...(key.place === "basic" ? [] : required(["keys", index, "name"], key.name)),
  ...(source === EACH_PERSON ? [] : refProblems(["keys", index, "ref"], key.ref, prefixes)),
];

const ruleProblems = (rule: FormRule, index: number): readonly Problem[] => {
  const paths = lines(rule.paths);
  return [
    ...(rule.methods.length > 0
      ? []
      : [{ path: ["rules", index, "methods"], message: i18n.t("services.errors.methods") }]),
    ...(paths.length > 0 && paths.every((path) => path.startsWith("/"))
      ? []
      : [{ path: ["rules", index, "paths"], message: i18n.t("services.errors.paths") }]),
  ];
};

const problemsOf = (values: ServiceFormValues, sources: readonly KeySource[]): readonly Problem[] => {
  const prefixes = sources.find(({ name }) => name === values.source)?.prefixes;
  const name = /^[a-z0-9][a-z0-9_-]{0,63}$/.test(values.name.trim())
    ? []
    : [{ path: ["name"], message: i18n.t("services.errors.name") }];
  if (values.type === "postgres") {
    return [
      ...name,
      ...required(["host"], values.host),
      ...required(["database"], values.database),
      ...refProblems(["usernameRef"], values.usernameRef, prefixes),
      ...refProblems(["passwordRef"], values.passwordRef, prefixes),
    ];
  }
  return [
    ...name,
    ...(isSafeUrl(values.url.trim()) ? [] : [{ path: ["url"], message: i18n.t("services.errors.url") }]),
    ...keysInUse(values.source, values.keys).flatMap((key, index) => keyProblems(key, index, values.source, prefixes)),
    ...values.rules.flatMap(ruleProblems),
  ];
};

export const serviceFormSchema = (sources: readonly KeySource[]) =>
  formShape.superRefine((values, context) => {
    for (const { path, message } of problemsOf(values, sources)) {
      context.addIssue({ code: "custom", path: [...path], message });
    }
  });
