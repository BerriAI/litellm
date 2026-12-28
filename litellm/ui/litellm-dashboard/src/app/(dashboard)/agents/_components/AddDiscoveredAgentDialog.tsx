import { useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";

import { useCredentials } from "@/app/(dashboard)/hooks/credentials/useCredentials";
import { createAgentCall, type CredentialItem, getAgentCreateMetadata } from "@/components/networking";
import { provider_map } from "@/components/provider_info_helpers";
import { credentialOptions } from "@/components/shared/credentialOptions";
import { SearchSelect } from "@/components/shared/SearchSelect";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Field, FieldDescription, FieldError, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { extractProxyErrorMessage } from "@/lib/http/client";
import { captureProxySession } from "@/lib/http/controlPlaneProxy";
import { toast } from "@/lib/toast";

import { matchOf } from "./discoveryMatch";
import { addAgentPrefill } from "./discoveryPrefill";
import { CLOUDS } from "./discoveryRows";
import type { DiscoveredAgent, Source } from "./discoveryTypes";
import { buildDynamicAgentData } from "./dynamic_agent_form_fields";
import { buildInitialValues } from "./mapper";

const KNOWN_PROVIDERS = new Set(Object.values(provider_map));

function isForCloud({ credential_info }: CredentialItem, cloud: Source["provider"]) {
  const saved: string | undefined = credential_info?.custom_llm_provider;
  if (!saved) return true;
  // The Credentials page saves names such as "Bedrock"; config.yaml and the API may save "bedrock".
  const provider = Object.hasOwn(provider_map, saved) ? provider_map[saved] : saved.toLowerCase();
  const providers: readonly string[] = CLOUDS[cloud].providers;
  return providers.includes(provider) || !KNOWN_PROVIDERS.has(provider);
}

interface Props {
  token: string;
  agent: DiscoveredAgent;
  source: Source;
  /** Credentials that discovery accounts scan with. They are never offered for calling an agent. */
  scanCredentials: ReadonlySet<string>;
  onClose: () => void;
  onAdded: (agent: { agent_id: string; agent_name: string }) => void;
  onMoreOptions: (prefill: ReturnType<typeof addAgentPrefill>) => void;
}

export function AddDiscoveredAgentDialog({ token, agent, source, scanCredentials, ...actions }: Props) {
  const { onClose, onAdded, onMoreOptions } = actions;
  const { t } = useTranslation();
  const [name, setName] = useState(agent.name);
  const [credential, setCredential] = useState<string | null>(null);
  const [error, setError] = useState<{ name?: string; form?: string }>({});
  const [busy, setBusy] = useState(false);
  const { data } = useCredentials();
  const callCredentials = (data?.credentials ?? []).filter(
    (c) => !scanCredentials.has(c.credential_name) && isForCloud(c, source.provider),
  );
  const from = { name: agent.name, account: source.name };
  const names = agent.registration.agents.map((a) => a.name).join(t("agents.discovery.listSeparator"));
  const prefill = () => addAgentPrefill({ ...agent, name }, source);

  async function create() {
    const isSameSession = captureProxySession();
    const { agentType, values } = prefill();
    const types = await getAgentCreateMetadata().catch(() => []);
    const type = types.find((info) => info.agent_type === agentType);
    if (!type) return setError({ form: t("agents.discovery.typesUnavailable") });
    const body = buildDynamicAgentData({ ...buildInitialValues(agentType), ...values }, type);
    if (credential) body.litellm_params = { ...body.litellm_params, litellm_credential_name: credential };
    if (!isSameSession()) throw new Error(t("controlPlane.dataplaneChanged"));
    onAdded(await createAgentCall(token, body));
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError({});
    try {
      await create();
    } catch (failure) {
      if (!/already (exists|registered)/i.test(extractProxyErrorMessage(failure))) return void toast.fromError(failure);
      setError({ name: t("agents.discovery.nameTaken", { name }) });
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog open onOpenChange={(open) => !open && !busy && onClose()}>
      <DialogContent className="sm:max-w-md">
        <form onSubmit={submit} className="grid gap-6">
          <DialogHeader>
            <DialogTitle>{t("agents.discovery.addTitle")}</DialogTitle>
            <DialogDescription>
              {t("agents.discovery.from", from)}
              {matchOf(agent) === "possible" && <span className="block">{t("agents.discovery.mayBe", { names })}</span>}
            </DialogDescription>
          </DialogHeader>
          <Field data-invalid={Boolean(error.name)}>
            <FieldLabel htmlFor="discovered-name">{t("agents.discovery.name")}</FieldLabel>
            <Input
              id="discovered-name"
              value={name}
              aria-invalid={Boolean(error.name)}
              onChange={(e) => {
                setName(e.target.value);
                setError({});
              }}
            />
            <FieldError>{error.name}</FieldError>
          </Field>
          <Field>
            <FieldLabel htmlFor="discovered-credential">{t("agents.discovery.callKey")}</FieldLabel>
            <SearchSelect
              inputId="discovered-credential"
              placeholder={t("agents.discovery.callKeyPlaceholder")}
              options={credentialOptions(callCredentials)}
              value={credential ?? ""}
              onValueChange={(value) => setCredential(value || null)}
            />
            <FieldDescription>
              {t("agents.discovery.callKeyHint", { cloud: CLOUDS[source.provider].name })}
            </FieldDescription>
          </Field>
          <FieldError>{error.form}</FieldError>
          <DialogFooter>
            {/* The full form has no credential field, so opening it would drop the picked one. */}
            {credential === null && (
              <Button
                type="button"
                variant="ghost"
                className="text-muted-foreground sm:mr-auto sm:-ml-2.5"
                disabled={busy}
                onClick={() => onMoreOptions(prefill())}
              >
                {t("agents.discovery.moreOptions")}
              </Button>
            )}
            <Button type="button" variant="outline" disabled={busy} onClick={onClose}>
              {t("agents.addForm.dialog.cancel")}
            </Button>
            <Button type="submit" disabled={busy || !name.trim()}>
              {t("agents.discovery.addTitle")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
