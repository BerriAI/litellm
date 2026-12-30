import { ArrowLeft, Inbox, Plus } from "lucide-react";
import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useId, useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field, FieldLabel } from "@/components/ui/field";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ChangeList } from "./ChangeList";
import { ChangeProposal } from "./ChangeProposal";
import { ChangeReview } from "./ChangeReview";
import type { AgentName, ChangeDetail, TeamName } from "./changeRequests";

const statuses = ["proposed", "deployed", "rejected", "withdrawn", "all"] as const;

const params = {
  changes: parseAsStringLiteral(["queue", "history", "propose"] as const),
  changeId: parseAsString,
  historyAgent: parseAsString,
  changeStatus: parseAsStringLiteral(statuses),
};

type AgentChangesProps = {
  /** A full admin reviews everyone's changes and can restore versions. Anyone else sees their own. */
  admin: boolean;
  userId: string;
  agents: readonly AgentName[];
  /** Names for the teams on screen; a team that is not listed shows its ID. */
  teams?: readonly TeamName[];
  onDeployed: (agentId: string) => void;
};

export default function AgentChanges({ admin, userId, agents, teams, onDeployed }: AgentChangesProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [{ changes, changeId, changeStatus, historyAgent }, update] = useQueryStates(params);
  const [returnTo, setReturnTo] = useState<string>();
  const [earlier, setEarlier] = useState<ChangeDetail>();
  const proposing = changes === "propose";
  const history = admin && changes === "history";
  const listing = !proposing && !changeId;
  const status = changeStatus ?? (admin ? "proposed" : "all");
  const open = (id: string) => void update({ changeId: id });
  const show = (view: "queue" | "history") => {
    setReturnTo(undefined);
    void update({ changes: view, changeId: null });
  };
  const back = (from: string) => {
    setReturnTo(from);
    void update({ changeId: null });
  };
  const propose = (from?: ChangeDetail) => {
    setEarlier(from);
    void update({ changes: "propose", changeId: null });
  };
  const sent = (id: string) => void update({ changes: "queue", changeId: id });
  const listTitle = admin ? t("queue") : t("mine");
  const listHint = admin ? t("queueHint") : t("mineHint");
  const list = { admin, userId, focusId: returnTo, onSelect: open };
  const statusId = useId();
  const statusItems = statuses.map((item) => ({ value: item, label: item === "all" ? t("all") : t(`state.${item}`) }));
  const requests = (
    <>
      <div className="flex items-center gap-2">
        <Label htmlFor={statusId}>{t("show")}</Label>
        <Select
          items={statusItems}
          value={status}
          onValueChange={(next) => {
            setReturnTo(undefined);
            void update({ changeStatus: next });
          }}
        >
          <SelectTrigger id={statusId} size="sm" className="w-48">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {statusItems.map((item) => (
              <SelectItem key={item.value} value={item.value}>
                {item.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <ChangeList {...list} status={status === "all" ? undefined : status} />
    </>
  );
  return (
    <>
      <Button variant="outline" onClick={() => show("queue")}>
        <Inbox />
        {listTitle}
      </Button>
      <Button variant="outline" onClick={() => propose()}>
        <Plus />
        {t("propose")}
      </Button>
      <Dialog
        open={changes !== null}
        onOpenChange={(next) => !next && void update(null)}
        disablePointerDismissal={proposing}
      >
        <DialogContent className="max-h-[90dvh] grid-cols-1 overflow-auto p-4 sm:max-w-3xl sm:p-6">
          <DialogHeader className="min-w-0 pr-8">
            <DialogTitle>{proposing ? t("propose") : listTitle}</DialogTitle>
            <DialogDescription>{proposing ? t("proposeHint") : listHint}</DialogDescription>
          </DialogHeader>
          {proposing && <ChangeProposal userId={userId} earlier={earlier} onSent={sent} />}
          {!proposing && changeId && (
            <>
              <Button autoFocus variant="ghost" size="sm" className="-ml-2.5 w-fit" onClick={() => back(changeId)}>
                <ArrowLeft />
                {t("back")}
              </Button>
              <ChangeReview
                key={changeId}
                id={changeId}
                admin={admin}
                userId={userId}
                agents={agents}
                teams={teams}
                onOpen={open}
                onAgentChanged={onDeployed}
                onEdit={propose}
              />
            </>
          )}
          {listing && !admin && <div className="grid min-w-0 gap-3">{requests}</div>}
          {listing && admin && (
            <Tabs value={history ? "history" : "queue"} onValueChange={show} className="min-w-0 gap-3">
              <TabsList variant="line" className="h-auto w-full justify-start rounded-none border-b p-0">
                <TabsTrigger value="queue" className="flex-none rounded-none px-4 py-2">
                  {t("requests")}
                </TabsTrigger>
                <TabsTrigger value="history" className="flex-none rounded-none px-4 py-2">
                  {t("versions")}
                </TabsTrigger>
              </TabsList>
              <TabsContent value="queue" className="grid min-w-0 gap-3">
                {requests}
              </TabsContent>
              <TabsContent value="history" className="grid min-w-0 gap-3">
                <AgentPicker
                  selected={historyAgent}
                  agents={agents}
                  onPick={(agent) => void update({ historyAgent: agent })}
                />
                {historyAgent && <ChangeList {...list} status="deployed" resourceId={historyAgent} />}
              </TabsContent>
            </Tabs>
          )}
        </DialogContent>
      </Dialog>
    </>
  );
}

type AgentPickerProps = { selected: string | null; agents: readonly AgentName[]; onPick: (id: string | null) => void };

function AgentPicker({ selected, agents, onPick }: AgentPickerProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const id = useId();
  // A deleted agent reached by its link is still shown, as its ID.
  const unlisted = selected && !agents.some((agent) => agent.agent_id === selected) ? selected : null;
  const items = [
    { value: "", label: t("pickAgent") },
    ...(unlisted ? [{ value: unlisted, label: unlisted }] : []),
    ...agents.map((agent) => ({ value: agent.agent_id, label: agent.agent_name })),
  ];
  return (
    <Field className="min-w-0 gap-1">
      <FieldLabel htmlFor={id}>{t("historyAgent")}</FieldLabel>
      <Select items={items} value={selected ?? ""} onValueChange={(next) => onPick(next || null)}>
        <SelectTrigger id={id} size="sm" className="w-full min-w-0">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {items.map((item) => (
            <SelectItem key={item.value} value={item.value}>
              {item.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </Field>
  );
}
