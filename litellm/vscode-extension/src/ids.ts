export const VENDOR = "litellm";
export const SESSION_VENDOR = "litellm-session";
export const EXTENSION_ID = "litellm.litellm-vscode";
export const WALKTHROUGH_ID = `${EXTENSION_ID}#getStarted`;

export const Commands = {
  signIn: "litellm.signIn",
  signOut: "litellm.signOut",
  connectCopilotSeat: "litellm.connectCopilotSeat",
  reconnectCopilotSeat: "litellm.reconnectCopilotSeat",
  refreshModels: "litellm.refreshModels",
  pickModel: "litellm.pickModel",
  retryGateway: "litellm.retryGateway",
  showBudget: "litellm.showBudget",
  showMenu: "litellm.showMenu",
  getStarted: "litellm.getStarted",
  showLog: "litellm.showLog",
  openModelPicker: "workbench.action.chat.openModelPicker",
  openWalkthrough: "workbench.action.openWalkthrough",
} as const;

export const ContextKeys = {
  signedIn: "litellm.signedIn",
  copilotSeatReady: "litellm.copilotSeatReady",
} as const;

export interface Logger {
  info(message: string): void;
  warn(message: string): void;
  error(message: string): void;
}
