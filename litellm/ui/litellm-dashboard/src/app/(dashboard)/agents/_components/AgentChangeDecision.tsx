import React, { useState } from "react";
import { useTranslation } from "react-i18next";

import { ChangeRequest, decideChangeRequestCall } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { extractProxyErrorMessage } from "@/lib/http/client";
import { toast } from "@/lib/toast";

interface AgentChangeDecisionProps {
  proposal: ChangeRequest;
  agentName: string;
  accessToken: string;
  onDecided: () => void;
}

const AgentChangeDecision: React.FC<AgentChangeDecisionProps> = ({ proposal, agentName, accessToken, onDecided }) => {
  const { t } = useTranslation();
  const [note, setNote] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  const decide = async (deploy: boolean) => {
    setPending(true);
    try {
      const rejectNote = note?.trim() || undefined;
      await decideChangeRequestCall(accessToken, proposal.id, { deploy, note: deploy ? undefined : rejectNote });
      toast.success(t(`agents.changeRequests.decide.${deploy ? "deployed" : "rejected"}`, { name: agentName }));
    } catch (error) {
      toast.error(t("agents.changeRequests.decide.failed", { name: agentName }), {
        description: extractProxyErrorMessage(error),
      });
    } finally {
      setPending(false);
      onDecided();
    }
  };

  return (
    <div className="mt-4 flex flex-wrap items-center gap-2">
      {note !== null && (
        <Input
          autoFocus
          className="max-w-sm"
          aria-label={t("agents.changeRequests.decide.noteLabel", { name: agentName })}
          value={note}
          onChange={(event) => setNote(event.target.value)}
        />
      )}
      <Button disabled={pending} onClick={() => decide(true)}>
        {t("agents.changeRequests.decide.deploy")}
      </Button>
      <Button variant="destructive" disabled={pending} onClick={() => (note === null ? setNote("") : decide(false))}>
        {t(`agents.changeRequests.decide.${note === null ? "reject" : "confirmReject"}`)}
      </Button>
    </div>
  );
};

export default AgentChangeDecision;
