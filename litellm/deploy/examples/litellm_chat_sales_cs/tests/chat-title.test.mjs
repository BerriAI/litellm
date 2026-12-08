import assert from "node:assert/strict";
import { test } from "node:test";
import { titleFromFirstMessage, visibleChatTitle } from "../src/chat-title.ts";

test("uses at most six words from the first message", () => {
  assert.equal(titleFromFirstMessage("  Draft a clear\nrenewal plan for next quarter "), "Draft a clear renewal plan for");
});

test("removes tool identifiers, including qualified and mixed-case names", () => {
  assert.equal(titleFromFirstMessage("Use `lookup_renewal_playbook` for a Northstar account renewal."), "A Northstar account renewal");
  assert.equal(titleFromFirstMessage("Call sales.tools.GetPlaybook and followUp for guidance."), "Call and for guidance");
  assert.equal(titleFromFirstMessage("`lookup_renewal_playbook`"), "New chat");
});

test("sanitizes a legacy title without shortening ordinary renamed titles", () => {
  assert.equal(visibleChatTitle("Run lookup_renewal_playbook for the account"), "The account");
  const title = "My follow-up title that I wrote manually";
  assert.equal(visibleChatTitle(title), title);
});
