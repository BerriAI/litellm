import { useManagesRoles } from "@/app/(dashboard)/hooks/roles/useManagesRoles";

import { UserRolesCard } from "./UserRolesCard";

export const UserRolesSection = ({ userId }: { userId: string }) =>
  useManagesRoles() ? <UserRolesCard userId={userId} /> : null;
