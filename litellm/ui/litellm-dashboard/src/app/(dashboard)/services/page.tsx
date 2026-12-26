"use client";

import { useTranslation } from "react-i18next";

import useCan from "@/app/(dashboard)/hooks/useCan";
import { AdminOnlyNotice } from "@/components/shared/AdminOnlyNotice";

import { ServicesView } from "./_components/ServicesView";

export default function ServicesPage() {
  const { t } = useTranslation();
  if (!useCan("manageServices")) return <AdminOnlyNotice framed pageTitle={t("services.title")} />;
  return <ServicesView />;
}
