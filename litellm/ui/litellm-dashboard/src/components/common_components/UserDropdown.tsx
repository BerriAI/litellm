import React, { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { PaginatedSearchSelect } from "@/components/shared/PaginatedSearchSelect";
import type { SearchSelectOption } from "@/components/shared/SearchSelect";
import { useInfiniteUsers, useUserLookup } from "@/app/(dashboard)/hooks/users/useUsers";
import type { UserInfo } from "@/components/networking";

interface UserDropdownProps {
  value?: string | null;
  onChange: (userId: string | null) => void;
  disabled?: boolean;
  pageSize?: number;
  id?: string;
  ref?: React.Ref<HTMLInputElement>;
  onBlur?: () => void;
  "aria-required"?: true | undefined;
  "aria-invalid"?: true | undefined;
  "aria-describedby"?: string;
}

export const userOptionLabel = (user: Pick<UserInfo, "user_id" | "user_alias" | "user_email">): string => {
  if (user.user_alias) return `${user.user_alias} (${user.user_id})`;
  if (user.user_email) return `${user.user_email} (${user.user_id})`;
  return user.user_id;
};

const UserDropdown: React.FC<UserDropdownProps> = ({
  value,
  onChange,
  disabled,
  pageSize = 50,
  id,
  ref,
  onBlur,
  "aria-required": ariaRequired,
  "aria-invalid": ariaInvalid,
  "aria-describedby": ariaDescribedBy,
}) => {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");

  const { data, fetchNextPage, hasNextPage, isFetchingNextPage, isLoading } = useInfiniteUsers(
    pageSize,
    search || undefined,
  );

  const loadedOptions = useMemo<SearchSelectOption[]>(() => {
    const byId = new Map<string, SearchSelectOption>();
    for (const user of (data?.pages ?? []).flatMap((page) => page.users)) {
      if (byId.has(user.user_id)) continue;
      byId.set(user.user_id, { value: user.user_id, label: userOptionLabel(user) });
    }
    return Array.from(byId.values());
  }, [data]);

  const selectedIsLoaded = loadedOptions.some((option) => option.value === value);
  const { data: selectedUser } = useUserLookup(value && !selectedIsLoaded ? value : null);

  const options = useMemo<SearchSelectOption[]>(() => {
    if (!value || selectedIsLoaded || !selectedUser) return loadedOptions;
    return [{ value: selectedUser.user_id, label: userOptionLabel(selectedUser) }, ...loadedOptions];
  }, [value, selectedIsLoaded, selectedUser, loadedOptions]);

  return (
    <div data-testid="user-dropdown">
      <PaginatedSearchSelect
        options={options}
        value={value}
        onValueChange={onChange}
        onSearchChange={setSearch}
        onLoadMore={fetchNextPage}
        hasNextPage={hasNextPage}
        isLoading={isLoading}
        isFetchingNextPage={isFetchingNextPage}
        placeholder={t("userDropdown.placeholder")}
        emptyText={t("userDropdown.empty")}
        loadingText={t("userDropdown.loading")}
        disabled={disabled}
        inputId={id}
        inputRef={ref}
        onBlur={onBlur}
        aria-required={ariaRequired}
        aria-invalid={ariaInvalid}
        aria-describedby={ariaDescribedBy}
      />
    </div>
  );
};

export default UserDropdown;
