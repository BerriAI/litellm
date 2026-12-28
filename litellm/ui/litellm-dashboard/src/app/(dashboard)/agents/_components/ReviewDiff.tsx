import { Fragment } from "react";
import { useTranslation } from "react-i18next";
import { z } from "zod";
import { Badge } from "@/components/ui/badge";
import { ChangeValue, HIDDEN, withHiddenShown } from "./ChangeFeedback";
import type { Draft } from "./proposalDraft";

const pair = z.object({ old: z.unknown(), proposed: z.unknown() });
const names = z.array(z.string());
const diffFields = {
  changed_public_fields: z.record(
    z.string(),
    z.object({ old_json: z.string().nullable(), proposed_json: z.string().nullable() }),
  ),
  destinations: z.record(z.string(), pair.extend({ changed: z.boolean() })),
  header_names: z.record(z.string(), z.object({ added: names, removed: names, changed: names.optional() })),
  protected_changes: z.array(z.object({ path: z.string(), change: z.enum(["added", "removed", "modified"]) })),
};
export const reviewDiff = z.object(diffFields);

const printed = (value: unknown) => (value == null ? null : JSON.stringify(value, null, 2));

const LABELS = new Map<string, `fields.${keyof Draft | "temperature"}`>([
  ["agent_name", "fields.name"],
  ["agent_card_params.name", "fields.name"],
  ["agent_card_params.description", "fields.description"],
  ["agent_card_params.url", "fields.url"],
  ["agent_card_params.skills", "fields.skills"],
  ["agent_card_params.capabilities.streaming", "fields.streaming"],
  ["litellm_params.model", "fields.model"],
  ["litellm_params.cost_per_query", "fields.cost"],
  ["litellm_params.temperature", "fields.temperature"],
]);

function isJson(text: string) {
  try {
    JSON.parse(text);
    return true;
  } catch {
    return false;
  }
}

function readable(json: string) {
  if (!json.startsWith('"')) return withHiddenShown(json);
  const text = String(JSON.parse(json));
  const looksEmpty = !text || text === "-";
  const hidesSomething = text !== text.trim() || text.search(HIDDEN) >= 0;
  return looksEmpty || hidesSomething || isJson(text) ? withHiddenShown(json) : text;
}

function NoValue() {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <span className="text-muted-foreground">
      <span aria-hidden="true">-</span>
      <span className="sr-only">{t("noValue")}</span>
    </span>
  );
}

function Value({ json }: { json: string | null }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  if (json !== null && /^[[{]/.test(json)) return <ChangeValue json={json} />;
  return (
    <pre className="max-h-64 overflow-auto font-sans text-sm break-words whitespace-pre-wrap">
      {json === null ? <NoValue /> : readable(json)}
    </pre>
  );
}

function Path({ path }: { path: string }) {
  return path.split(".").map((part, index) => (
    <Fragment key={index}>
      {index > 0 && "."}
      {index > 0 && <wbr />}
      {part}
    </Fragment>
  ));
}

function Name({ path, title }: { path: string; title?: string }) {
  return (
    <div className="flex flex-wrap items-baseline gap-x-2">
      {title && <h4 className="font-medium">{title}</h4>}
      <code className="text-xs wrap-anywhere text-muted-foreground">
        <Path path={path} />
      </code>
    </div>
  );
}

function Sides({ before, proposed }: { before: string | null; proposed: string | null }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <div className="grid gap-x-3 gap-y-1 sm:grid-cols-2">
      <div className="min-w-0">
        <span className="text-xs text-muted-foreground">{t("previous")}</span>
        <Value json={before} />
      </div>
      <div className="min-w-0">
        <span className="text-xs text-muted-foreground">{t("proposedValue")}</span>
        <Value json={proposed} />
      </div>
    </div>
  );
}

export function ReviewDiff({ diff }: { diff: z.infer<typeof reviewDiff> }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const headers = Object.entries(diff.header_names).filter(([, names]) => Object.values(names).some((n) => n?.length));
  const fields = Object.entries(diff.changed_public_fields);
  const destinations = Object.entries(diff.destinations);
  const label = (path: string) => {
    const key = LABELS.get(path);
    return key && t(key);
  };
  return (
    <section className="grid min-w-0 gap-3">
      <h3 className="font-semibold">{t("differences")}</h3>
      {fields.length + destinations.length + headers.length > 0 && (
        <div className="divide-y rounded-lg border">
          {fields.map(([path, values]) => (
            <div key={path} className="grid min-w-0 gap-1 p-3">
              <Name path={path} title={label(path)} />
              <Sides before={values.old_json} proposed={values.proposed_json} />
            </div>
          ))}
          {destinations.map(([key, { old, proposed, changed }]) => (
            <div key={key} className="grid min-w-0 gap-1 p-3">
              <Name path={key} title={t("destination")} />
              {changed ? (
                <Sides before={printed(old)} proposed={printed(proposed)} />
              ) : (
                <p className="wrap-anywhere">
                  {t("destinationSame", {
                    value: proposed == null ? t("noValue") : readable(JSON.stringify(proposed)),
                  })}
                </p>
              )}
            </div>
          ))}
          {headers.map(([key, value]) => (
            <div key={key} className="grid min-w-0 gap-1 p-3">
              <Name path={key} title={t("headers")} />
              <ChangeValue value={value} />
            </div>
          ))}
        </div>
      )}
      <h4 className="font-medium">{t("protected")}</h4>
      {!diff.protected_changes.length && <p>{t("unchanged")}</p>}
      {diff.protected_changes.map(({ path, change }) => {
        const title = label(path);
        return (
          <p key={path} className="wrap-anywhere">
            {title && `${title} `}
            <code className="text-xs">
              <Path path={path} />
            </code>{" "}
            <Badge variant="outline">{t(`protection.${change}`)}</Badge>
          </p>
        );
      })}
    </section>
  );
}
