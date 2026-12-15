import React, { useEffect } from "react";
import { useFormContext } from "react-hook-form";
import { useTranslation } from "react-i18next";

import { Team } from "@/components/key_team_helpers/key_list";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

import { AgentFormField, AgentFormValues } from "./AgentFormKit";

export const proposalTeamOptions = (teams: Team[]) => {
  const items = teams.map(({ team_id, team_alias }) => ({ value: team_id, label: team_alias?.trim() || team_id }));
  const counts = new Map<string, number>();
  for (const { label } of items) counts.set(label, (counts.get(label) ?? 0) + 1);
  // An alias can itself be another team's label with its ID appended.
  const withId = items.map(({ value, label }) => `${label} (${value})`);
  const reserved = new Set(withId);
  const options = items.map(({ value, label }, index) => ({
    value,
    label: counts.get(label) === 1 && !reserved.has(label) ? label : withId[index],
  }));
  // Custom IDs can contain the same parentheses as our suffix. Only IDs are unique then.
  if (new Set(options.map((option) => option.label)).size !== options.length) {
    return items.map(({ value }) => ({ value, label: value }));
  }
  return options;
};

const ProposalTeamField: React.FC<{ teams: Team[] }> = ({ teams }) => {
  const { t } = useTranslation();
  const { getValues, setValue } = useFormContext<AgentFormValues>();
  const items = proposalTeamOptions(teams);

  useEffect(() => {
    const selected = getValues("team_id");
    if (!teams.length || teams.some((team) => team.team_id === selected)) return;
    if (teams.length === 1) setValue("team_id", teams[0].team_id, { shouldValidate: true });
    else if (selected) setValue("team_id", "");
  }, [teams, getValues, setValue]);

  return (
    <AgentFormField
      name="team_id"
      label={t("agents.addForm.configure.team.label")}
      rules={{ required: t("agents.addForm.configure.team.required") }}
    >
      {({ id, value, "aria-invalid": invalid, "aria-describedby": describedBy }) => (
        <Select
          items={items}
          value={typeof value === "string" && value ? value : null}
          onValueChange={(next) => setValue("team_id", next ?? "", { shouldValidate: true, shouldDirty: true })}
        >
          <SelectTrigger id={id} aria-invalid={invalid} aria-describedby={describedBy} className="h-10 w-full">
            <SelectValue placeholder={t("agents.addForm.configure.team.placeholder")} />
          </SelectTrigger>
          <SelectContent>
            {items.map((item) => (
              <SelectItem key={item.value} value={item.value}>
                {item.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      )}
    </AgentFormField>
  );
};

export default ProposalTeamField;
