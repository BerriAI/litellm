import { useMutation, useMutationState, type UseMutationOptions } from "@tanstack/react-query";
import React, { useState } from "react";
import { useTranslation } from "react-i18next";

import { ChangeRequest, decideChangeRequestCall } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { extractProxyErrorMessage } from "@/lib/http/client";
import { toast } from "@/lib/toast";

import { hasHiddenDestination } from "./agent_change_requests";

interface AgentChangeDecisionProps {
  proposal: ChangeRequest;
  agentName: string;
  liveAvailable: boolean;
  accessToken: string;
  onDecided: (deployed?: ChangeRequest) => void;
}

const AgentChangeDecision: React.FC<AgentChangeDecisionProps> = ({
  proposal,
  agentName,
  liveAvailable,
  accessToken,
  onDecided,
}) => {
  const { t } = useTranslation();
  const [note, setNote] = useState<string | null>(null);
  const hiddenDestination = hasHiddenDestination(proposal);
  const missingLive = !proposal.is_create && !liveAvailable;
  const cannotDeploy = proposal.out_of_date || missingLive || hiddenDestination;
  const mutationKey = ["changeRequests", "decide", proposal.id];
  // A decided proposal can stay visible until the queue refresh finishes.
  const decisions = useMutationState({ filters: { mutationKey }, select: (mutation) => mutation.state.status });
  const disabled = decisions.some((status) => status === "pending" || status === "success");
  const options: UseMutationOptions<ChangeRequest, Error, boolean> = {
    mutationKey,
    retry: false,
    mutationFn: (deploy: boolean) =>
      decideChangeRequestCall(accessToken, proposal.id, {
        deploy,
        note: deploy ? undefined : note?.trim() || undefined,
      }),
    onSuccess: (_, deploy) => {
      toast.success(t(`agents.changeRequests.decide.${deploy ? "deployed" : "rejected"}`, { name: agentName }));
    },
    onError: (error) => {
      toast.error(t("agents.changeRequests.decide.failed", { name: agentName }), {
        description: extractProxyErrorMessage(error),
      });
    },
    onSettled: (_, error, deploy) => onDecided(!error && deploy ? proposal : undefined),
  };
  const { mutate: decide } = useMutation(options);

  return (
    <div className="mt-4 flex flex-wrap items-center gap-2">
      {note !== null && (
        <Textarea
          autoFocus
          className="max-w-sm"
          aria-label={t("agents.changeRequests.decide.noteLabel", { name: agentName })}
          value={note}
          onChange={(event) => setNote(event.target.value)}
        />
      )}
      {hiddenDestination && <p className="w-full text-sm">{t("agents.changeRequests.decide.hiddenDestination")}</p>}
      <Button disabled={disabled || cannotDeploy} onClick={() => decide(true)}>
        {t("agents.changeRequests.decide.deploy")}
      </Button>
      <Button variant="destructive" disabled={disabled} onClick={() => (note === null ? setNote("") : decide(false))}>
        {t(`agents.changeRequests.decide.${note === null ? "reject" : "confirmReject"}`)}
      </Button>
    </div>
  );
};

export default AgentChangeDecision;
