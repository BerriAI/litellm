import { useTranslation } from "react-i18next";

import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import type { Team } from "../key_team_helpers/key_list";

interface ModelTeamSelectProps {
  id: string;
  value: string | undefined;
  onChange: (teamId: string) => void;
  onBlur: () => void;
  teams: Team[] | null;
  disabled?: boolean;
}

export const ModelTeamSelect: React.FC<ModelTeamSelectProps> = ({ id, value, onChange, onBlur, teams, disabled }) => {
  const { t } = useTranslation();
  const items = (teams ?? []).map((team) => ({
    value: team.team_id,
    label: team.team_alias ? `${team.team_alias} (${team.team_id})` : team.team_id,
  }));
  return (
    <Select
      items={items}
      value={value || null}
      onValueChange={(selected: string | null) => onChange(selected ?? "")}
      disabled={disabled}
    >
      <SelectTrigger id={id} className="w-full" onBlur={onBlur}>
        <SelectValue placeholder={t("viewModel.modelTeamSelect.placeholder")} />
      </SelectTrigger>
      <SelectContent>
        {items.map((item) => (
          <SelectItem key={item.value} value={item.value}>
            {item.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
};
