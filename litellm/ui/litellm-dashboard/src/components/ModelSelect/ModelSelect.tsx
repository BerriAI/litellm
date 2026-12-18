import {
  ModelAccessGroupMembers,
  ProxyModel,
  useAllProxyModels,
  useModelAccessGroupMembers,
} from "@/app/(dashboard)/hooks/models/useModels";
import { useOrganization } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import { useTeam } from "@/app/(dashboard)/hooks/teams/useTeams";
import { useCurrentUser } from "@/app/(dashboard)/hooks/users/useCurrentUser";
import {
  Combobox,
  ComboboxChip,
  ComboboxChips,
  ComboboxChipsInput,
  ComboboxCollection,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxGroup,
  ComboboxItem,
  ComboboxLabel,
  ComboboxList,
  ComboboxValue,
  useComboboxAnchor,
} from "@/components/ui/combobox";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import type { Team } from "@/components/key_team_helpers/key_list";
import { filterTeamModelsByOrganization, splitWildcardModels } from "./modelUtils";

const MODEL_SELECT_ALL_PROXY_MODELS_SPECIAL_VALUE = {
  labelKey: "modelSelect.specialOptions.allProxyModels",
  value: "all-proxy-models",
} as const;

const MODEL_SELECT_NO_DEFAULT_MODELS_SPECIAL_VALUE = {
  labelKey: "modelSelect.specialOptions.noDefaultModels",
  value: "no-default-models",
} as const;

export const MODEL_SENTINEL_OPTIONS = [
  MODEL_SELECT_ALL_PROXY_MODELS_SPECIAL_VALUE,
  MODEL_SELECT_NO_DEFAULT_MODELS_SPECIAL_VALUE,
] as const;

const MAX_VISIBLE_MODEL_CHIPS = 5;

export interface ModelSelectProps {
  id?: string;
  teamID?: string;
  organizationID?: string;
  options?: {
    includeUserModels?: boolean;
    showAllTeamModelsOption?: boolean;
    showAllProxyModelsOverride?: boolean;
    includeSpecialOptions?: boolean;
  };
  context: "team" | "organization" | "user" | "global";
  dataTestId?: string;
  value?: string[];
  onChange: (values: string[]) => void;
  style?: React.CSSProperties;
}

type ModelOption = {
  label: string;
  value: string;
  disabled?: boolean;
};

type ModelOptionGroup = {
  label: string;
  items: ModelOption[];
};

type FilterContextArgs = {
  allProxyModels: string[];
  organizationID?: string;
  organizationModels?: string[];
  accessGroupMembers?: ModelAccessGroupMembers;
  userModels?: string[];
  options?: ModelSelectProps["options"];
};

const isUncappedModelCeiling = (organizationModels: string[]) =>
  organizationModels.length === 0 || organizationModels.includes(MODEL_SELECT_ALL_PROXY_MODELS_SPECIAL_VALUE.value);

// useTeam seeds from the team list, which omits organization_models; /team/info is the only source of the org ceiling.
const isAwaitingOrganizationModels = (team: Team | undefined, isFetchingTeam: boolean) =>
  isFetchingTeam && team !== undefined && team.organization_models === undefined;

const contextFilters: Record<ModelSelectProps["context"], (args: FilterContextArgs) => string[]> = {
  user: ({ allProxyModels, userModels, options }) => {
    if (!userModels) return [];
    if (options?.includeUserModels) return userModels;
    return [];
  },

  team: ({ allProxyModels, organizationID, organizationModels, accessGroupMembers }) => {
    if (organizationModels === undefined) return organizationID ? [] : allProxyModels;
    if (isUncappedModelCeiling(organizationModels)) return allProxyModels;
    return filterTeamModelsByOrganization(
      allProxyModels,
      organizationModels,
      accessGroupMembers?.membersByGroup,
      accessGroupMembers?.deployedModelNames,
    );
  },

  organization: ({ allProxyModels }) => {
    return allProxyModels;
  },

  global: ({ allProxyModels }) => {
    return allProxyModels;
  },
};

const filterModels = (
  allProxyModels: ProxyModel[],
  ctx: ModelSelectProps,
  extra: {
    organizationModels?: string[];
    accessGroupMembers?: ModelAccessGroupMembers;
    userModels?: string[];
  },
): string[] => {
  const deduplicatedProxyModels = Array.from(new Map(allProxyModels.map((m) => [m.id, m])).values()).map(
    (model) => model.id,
  );
  if (ctx.options?.showAllProxyModelsOverride) return deduplicatedProxyModels;

  const filterFn = contextFilters[ctx.context];
  if (!filterFn) return [];

  const filterArgs: FilterContextArgs = {
    allProxyModels: deduplicatedProxyModels,
    organizationID: ctx.organizationID,
    ...extra,
    options: ctx.options,
  };
  return filterFn(filterArgs);
};

const isOfferedListKnown = (
  sourcesLoaded: boolean,
  context: ModelSelectProps["context"],
  organizationID: string | undefined,
  organizationModels: string[] | undefined,
) => sourcesLoaded && !(context === "team" && organizationID !== undefined && organizationModels === undefined);

const unavailableGroups = (
  selectedOptions: ModelOption[],
  offeredByValue: Map<string, ModelOption>,
  offeredListKnown: boolean,
  t: TFunction,
): ModelOptionGroup[] => {
  if (!offeredListKnown) return [];
  const items = selectedOptions.filter((option) => !offeredByValue.has(option.value));
  if (items.length === 0) return [];
  return [{ label: t("modelSelect.groups.unavailable"), items }];
};

export const ModelSelect = (props: ModelSelectProps) => {
  const { t } = useTranslation();
  const anchor = useComboboxAnchor();
  const { id, teamID, organizationID, options, context, dataTestId, value = [], onChange, style } = props;
  const { showAllProxyModelsOverride, includeSpecialOptions } = options || {};
  const { data: allProxyModels, isLoading: isLoadingAllProxyModels } = useAllProxyModels();
  const { data: team, isLoading: isLoadingTeam, isFetching: isFetchingTeam } = useTeam(teamID);
  const { data: organization, isLoading: isLoadingOrganization } = useOrganization(organizationID);
  const { data: currentUser, isLoading: isCurrentUserLoading } = useCurrentUser();

  // The org's ceiling rides on /team/info, which a team admin may read; /organization/info 403s for them.
  const organizationModels = team?.organization_models ?? organization?.models;
  const organizationHasAllProxyModels = organizationModels !== undefined && isUncappedModelCeiling(organizationModels);
  const isCappedOrgCeiling = organizationModels !== undefined && !organizationHasAllProxyModels;
  const needsAccessGroupExpansion = context === "team" && !showAllProxyModelsOverride && isCappedOrgCeiling;
  const { data: accessGroupMembers, isLoading: isLoadingAccessGroupMembers } = useModelAccessGroupMembers({
    enabled: needsAccessGroupExpansion,
  });

  const isSpecialOption = (value: string) => MODEL_SENTINEL_OPTIONS.some((sv) => sv.value === value);
  const hasSpecialOptionSelected = value.some(isSpecialOption);
  const isTeamPending = isLoadingTeam || isAwaitingOrganizationModels(team, isFetchingTeam);
  const isLoading =
    isLoadingAllProxyModels ||
    isTeamPending ||
    isLoadingOrganization ||
    isCurrentUserLoading ||
    (needsAccessGroupExpansion && isLoadingAccessGroupMembers);
  const shouldShowAllProxyModels =
    showAllProxyModelsOverride || (organizationHasAllProxyModels && includeSpecialOptions) || context === "global";

  if (isLoading) {
    return <Skeleton className="h-9 w-full" />;
  }

  const handleChange = (selected: ModelOption[]) => {
    const values = selected.map((option) => option.value);
    const addedSpecialValues = values.filter((v) => isSpecialOption(v) && !value.includes(v));
    const addedSpecial = addedSpecialValues[addedSpecialValues.length - 1];

    onChange(addedSpecial === undefined ? values : [addedSpecial]);
  };

  const filteredModels = filterModels(allProxyModels?.data ?? [], props, {
    organizationModels,
    accessGroupMembers,
    userModels: currentUser?.models,
  });

  const { wildcard, regular } = splitWildcardModels(filteredModels);

  const offeredGroups: ModelOptionGroup[] = [
    ...(includeSpecialOptions
      ? [
          {
            label: t("modelSelect.groups.special"),
            items: [
              ...(shouldShowAllProxyModels
                ? [
                    {
                      label: t(MODEL_SELECT_ALL_PROXY_MODELS_SPECIAL_VALUE.labelKey),
                      value: MODEL_SELECT_ALL_PROXY_MODELS_SPECIAL_VALUE.value,
                      disabled:
                        value.length > 0 &&
                        value.some(
                          (v) => isSpecialOption(v) && v !== MODEL_SELECT_ALL_PROXY_MODELS_SPECIAL_VALUE.value,
                        ),
                    },
                  ]
                : []),
              {
                label: t(MODEL_SELECT_NO_DEFAULT_MODELS_SPECIAL_VALUE.labelKey),
                value: MODEL_SELECT_NO_DEFAULT_MODELS_SPECIAL_VALUE.value,
                disabled:
                  value.length > 0 &&
                  value.some((v) => isSpecialOption(v) && v !== MODEL_SELECT_NO_DEFAULT_MODELS_SPECIAL_VALUE.value),
              },
            ],
          },
        ]
      : []),
    ...(wildcard.length > 0
      ? [
          {
            label: t("modelSelect.groups.wildcard"),
            items: wildcard.map((model) => {
              const provider = model.replace("/*", "");
              const capitalizedProvider = provider.charAt(0).toUpperCase() + provider.slice(1);

              return {
                label: t("modelSelect.wildcardOption", { provider: capitalizedProvider }),
                value: model,
                disabled: hasSpecialOptionSelected,
              };
            }),
          },
        ]
      : []),
    {
      label: t("modelSelect.groups.models"),
      items: regular.map((model) => ({
        label: model,
        value: model,
        disabled: hasSpecialOptionSelected,
      })),
    },
  ];

  const offeredByValue = new Map(offeredGroups.flatMap((group) => group.items).map((option) => [option.value, option]));
  const sentinelOption = (v: string): ModelOption | undefined => {
    const sentinel = MODEL_SENTINEL_OPTIONS.find((option) => option.value === v);
    return sentinel === undefined ? undefined : { label: t(sentinel.labelKey), value: sentinel.value };
  };
  const selectedOptions = value.map((v) => offeredByValue.get(v) ?? sentinelOption(v) ?? { label: v, value: v });
  const accessGroupMembersKnown = !needsAccessGroupExpansion || accessGroupMembers !== undefined;
  const groups: ModelOptionGroup[] = [
    ...unavailableGroups(
      selectedOptions,
      offeredByValue,
      isOfferedListKnown(
        allProxyModels !== undefined && accessGroupMembersKnown,
        context,
        organizationID,
        organizationModels,
      ),
      t,
    ),
    ...offeredGroups,
  ];
  const overflowOptions = selectedOptions.slice(MAX_VISIBLE_MODEL_CHIPS);

  return (
    <TooltipProvider>
      <Combobox
        multiple
        items={groups}
        value={selectedOptions}
        onValueChange={handleChange}
        isItemEqualToValue={(option: ModelOption, selected: ModelOption) => option.value === selected.value}
        itemToStringLabel={(option: ModelOption) => option.label}
      >
        <ComboboxChips render={<div ref={anchor} />} data-testid={dataTestId} style={style} className="w-full">
          <ComboboxValue>
            {(selected: ModelOption[]) => (
              <>
                {selected.slice(0, MAX_VISIBLE_MODEL_CHIPS).map((option) => (
                  <ComboboxChip key={option.value} aria-label={option.label}>
                    {option.label}
                  </ComboboxChip>
                ))}
                {overflowOptions.length > 0 && (
                  <Tooltip>
                    <TooltipTrigger render={<span className="px-1 text-xs text-muted-foreground" />}>
                      {t("modelSelect.moreSelected", { count: overflowOptions.length })}
                    </TooltipTrigger>
                    <TooltipContent>{overflowOptions.map((option) => option.value).join(", ")}</TooltipContent>
                  </Tooltip>
                )}
              </>
            )}
          </ComboboxValue>
          <ComboboxChipsInput
            id={id}
            placeholder={t("modelSelect.placeholder")}
            aria-label={t("modelSelect.placeholder")}
            className="min-w-24"
          />
        </ComboboxChips>
        <ComboboxContent anchor={anchor}>
          <ComboboxEmpty>{t("modelSelect.empty")}</ComboboxEmpty>
          <ComboboxList>
            {(group: ModelOptionGroup) => (
              <ComboboxGroup key={group.label} items={group.items}>
                <ComboboxLabel>{group.label}</ComboboxLabel>
                <ComboboxCollection>
                  {(option: ModelOption) => (
                    <ComboboxItem key={option.value} value={option} disabled={option.disabled}>
                      <span className="min-w-0 break-words">{option.label}</span>
                    </ComboboxItem>
                  )}
                </ComboboxCollection>
              </ComboboxGroup>
            )}
          </ComboboxList>
        </ComboboxContent>
      </Combobox>
    </TooltipProvider>
  );
};
