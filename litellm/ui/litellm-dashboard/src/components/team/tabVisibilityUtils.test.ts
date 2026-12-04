import { describe, expect, it } from "vitest";
import {
  getTeamInfoDefaultTab,
  getTeamInfoVisibleTabs,
  isTeamInfoTabVisible,
  TEAM_INFO_TAB_KEYS,
  TEAM_INFO_TAB_LABELS,
} from "./tabVisibilityUtils";
import i18n from "@/i18n/i18n";

describe("team_info_tabs", () => {
  describe("TEAM_INFO_TAB_LABELS", () => {
    it("should have label for every tab key", () => {
      expect(i18n.t(TEAM_INFO_TAB_LABELS[TEAM_INFO_TAB_KEYS.OVERVIEW])).toBe("Overview");
      expect(i18n.t(TEAM_INFO_TAB_LABELS[TEAM_INFO_TAB_KEYS.MY_USER])).toBe("My User");
      expect(i18n.t(TEAM_INFO_TAB_LABELS[TEAM_INFO_TAB_KEYS.VIRTUAL_KEYS])).toBe("Virtual Keys");
      expect(i18n.t(TEAM_INFO_TAB_LABELS[TEAM_INFO_TAB_KEYS.MEMBERS])).toBe("Members");
      expect(i18n.t(TEAM_INFO_TAB_LABELS[TEAM_INFO_TAB_KEYS.MEMBER_PERMISSIONS])).toBe("Member Permissions");
      expect(i18n.t(TEAM_INFO_TAB_LABELS[TEAM_INFO_TAB_KEYS.SETTINGS])).toBe("Settings");
    });
  });

  describe("getTeamInfoVisibleTabs", () => {
    it("returns overview, my user, and virtual keys when user cannot edit team", () => {
      const tabs = getTeamInfoVisibleTabs(false);
      expect(tabs).toEqual([
        TEAM_INFO_TAB_KEYS.OVERVIEW,
        TEAM_INFO_TAB_KEYS.ACTIVITY,
        TEAM_INFO_TAB_KEYS.LENS,
        TEAM_INFO_TAB_KEYS.MY_USER,
        TEAM_INFO_TAB_KEYS.VIRTUAL_KEYS,
      ]);
    });

    it("returns all tabs when user can edit team", () => {
      const tabs = getTeamInfoVisibleTabs(true);
      expect(tabs).toEqual([
        TEAM_INFO_TAB_KEYS.OVERVIEW,
        TEAM_INFO_TAB_KEYS.ACTIVITY,
        TEAM_INFO_TAB_KEYS.LENS,
        TEAM_INFO_TAB_KEYS.MY_USER,
        TEAM_INFO_TAB_KEYS.VIRTUAL_KEYS,
        TEAM_INFO_TAB_KEYS.MEMBERS,
        TEAM_INFO_TAB_KEYS.AGENT_BUDGETS,
        TEAM_INFO_TAB_KEYS.MEMBER_DEFAULTS,
        TEAM_INFO_TAB_KEYS.MEMBER_PERMISSIONS,
        TEAM_INFO_TAB_KEYS.SETTINGS,
      ]);
    });
  });

  describe("getTeamInfoDefaultTab", () => {
    it("returns overview when editTeam is false", () => {
      expect(getTeamInfoDefaultTab(false, true)).toBe(TEAM_INFO_TAB_KEYS.OVERVIEW);
      expect(getTeamInfoDefaultTab(false, false)).toBe(TEAM_INFO_TAB_KEYS.OVERVIEW);
    });

    it("returns settings when editTeam is true and user can edit", () => {
      expect(getTeamInfoDefaultTab(true, true)).toBe(TEAM_INFO_TAB_KEYS.SETTINGS);
    });

    it("returns overview when editTeam is true but user cannot edit", () => {
      expect(getTeamInfoDefaultTab(true, false)).toBe(TEAM_INFO_TAB_KEYS.OVERVIEW);
    });
  });

  describe("isTeamInfoTabVisible", () => {
    it("always returns true for overview tab", () => {
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.OVERVIEW, false)).toBe(true);
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.OVERVIEW, true)).toBe(true);
    });

    it("always returns true for virtual keys tab regardless of edit permission", () => {
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.VIRTUAL_KEYS, false)).toBe(true);
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.VIRTUAL_KEYS, true)).toBe(true);
    });

    it("always returns true for my user tab regardless of edit permission", () => {
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.MY_USER, false)).toBe(true);
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.MY_USER, true)).toBe(true);
    });

    it("returns false for member permissions tab when user cannot edit", () => {
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.MEMBER_PERMISSIONS, false)).toBe(false);
    });

    it("returns true for member permissions tab when user can edit", () => {
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.MEMBER_PERMISSIONS, true)).toBe(true);
    });

    it("returns false for members tab when user cannot edit", () => {
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.MEMBERS, false)).toBe(false);
    });

    it("returns true for members tab when user can edit", () => {
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.MEMBERS, true)).toBe(true);
    });

    it("returns false for settings tab when user cannot edit", () => {
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.SETTINGS, false)).toBe(false);
    });

    it("returns true for settings tab when user can edit", () => {
      expect(isTeamInfoTabVisible(TEAM_INFO_TAB_KEYS.SETTINGS, true)).toBe(true);
    });
  });
});
