import { type FormEvent, useId, useState } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";

import type { AgentProposal } from "./submitterApi";

export function AgentProposalForm({
  initial,
  disabled,
  onSubmit,
}: {
  initial?: AgentProposal;
  disabled: boolean;
  onSubmit: (proposal: AgentProposal) => void;
}) {
  const prefix = useId();
  const [operation, setOperation] = useState<AgentProposal["kind"]>(initial?.kind ?? "create");
  const [noChanges, setNoChanges] = useState(false);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    const field = (name: string) => String(fields.get(name) ?? "").trim();
    const cardUrl = field("cardUrl");
    const description = field("description");
    if (operation === "create") {
      const agentName = initial?.kind === "create" ? initial.agentName : field("agentName");
      const teamId = initial?.kind === "create" ? initial.teamId : field("teamId");
      if (!agentName || !teamId || !cardUrl) return;
      const proposal = { kind: "create", agentName, teamId, cardUrl, description } as const;
      onSubmit(proposal);
      return;
    }
    const agentId = initial && initial.kind !== "create" ? initial.agentId : field("agentId");
    if (!agentId) return;
    if (operation === "retire") {
      onSubmit({ kind: "retire", agentId });
    } else if (cardUrl || description) {
      const proposal: AgentProposal = {
        kind: "update",
        agentId,
        ...(cardUrl && { cardUrl }),
        ...(description && { description }),
      };
      onSubmit(proposal);
    } else {
      setNoChanges(true);
    }
  }

  return (
    <form onSubmit={submit} onChange={() => setNoChanges(false)}>
      <fieldset className="space-y-3" disabled={disabled}>
        {!initial && (
          <div className="space-y-1">
            <Label htmlFor={prefix + "operation"}>Change</Label>
            <select
              id={prefix + "operation"}
              className="rounded-md border bg-background px-2 py-1"
              value={operation}
              onChange={({ target }) => {
                if (target.value === "create" || target.value === "update" || target.value === "retire") {
                  setOperation(target.value);
                }
              }}
            >
              <option value="create">Create agent</option>
              <option value="update">Update agent</option>
              <option value="retire">Retire agent</option>
            </select>
          </div>
        )}
        <div key={operation} className="space-y-3">
          {!initial &&
            (operation === "create" ? (
              <>
                <Label htmlFor={prefix + "agentName"}>Agent name</Label>
                <Input id={prefix + "agentName"} name="agentName" pattern={".*\\S.*"} required />
                <Label htmlFor={prefix + "teamId"}>Owning team ID</Label>
                <Input id={prefix + "teamId"} name="teamId" pattern={".*\\S.*"} required />
              </>
            ) : (
              <>
                <Label htmlFor={prefix + "agentId"}>Agent ID</Label>
                <Input id={prefix + "agentId"} name="agentId" pattern={".*\\S.*"} required />
              </>
            ))}
          {operation !== "retire" && (
            <>
              <Label htmlFor={prefix + "cardUrl"}>Agent card URL</Label>
              <Input
                id={prefix + "cardUrl"}
                name="cardUrl"
                type="url"
                required={operation === "create"}
                defaultValue={initial?.kind === "retire" ? undefined : initial?.cardUrl}
              />
              <Label htmlFor={prefix + "description"}>Description</Label>
              <Textarea
                id={prefix + "description"}
                name="description"
                defaultValue={initial?.kind === "retire" ? undefined : initial?.description}
              />
              {operation === "update" && <p className="text-sm">Blank fields leave the existing settings unchanged.</p>}
            </>
          )}
        </div>
        {noChanges && <p role="alert">Enter a new card URL or description.</p>}
        <Button type="submit">{initial ? "Submit revision" : "Submit for review"}</Button>
      </fieldset>
    </form>
  );
}
