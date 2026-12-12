import type { ParseKeys } from "i18next";
import i18n from "@/i18n/i18n";
import type { MenuItem } from "./LeftNav";

const GROUP_LABELS: Record<string, ParseKeys> = {
  "controlPlane.globalControlPlane": "controlPlane.globalControlPlane",
  "AI GATEWAY": "shell.nav.groups.aiGateway",
  "CUSTOMER MANAGEMENT": "shell.nav.groups.customerPortal",
  OBSERVABILITY: "shell.nav.groups.observability",
  "ACCESS CONTROL": "shell.nav.groups.accessControl",
  "DEVELOPER TOOLS": "shell.nav.groups.developerTools",
  SETTINGS: "shell.nav.groups.settings",
};

export const groupText = (groupLabel: string): string =>
  Object.hasOwn(GROUP_LABELS, groupLabel) ? i18n.t(GROUP_LABELS[groupLabel]) : groupLabel;

const SECTION_DISPLAY: Record<string, ParseKeys> = {
  "AI GATEWAY": "shell.nav.sections.aiGateway",
  "CUSTOMER MANAGEMENT": "shell.nav.sections.customerPortal",
  OBSERVABILITY: "shell.nav.sections.observability",
  "ACCESS CONTROL": "shell.nav.sections.accessControl",
  "DEVELOPER TOOLS": "shell.nav.sections.developerTools",
  SETTINGS: "shell.nav.sections.settings",
};

export const sectionText = (groupLabel: string): string =>
  Object.hasOwn(SECTION_DISPLAY, groupLabel) ? i18n.t(SECTION_DISPLAY[groupLabel]) : groupLabel;

export const prettify = (key: string): string =>
  key
    .split(/[-_]/)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");

export const labelText = (item: MenuItem): string =>
  item.untranslatedLabel ?? (typeof item.label === "string" ? i18n.t(item.label as ParseKeys) : prettify(item.key));
