import { unreachableNotice, type Notifier } from "./failures";
import { sendRequest } from "./http";
import { Commands } from "./ids";

export const LIVELINESS_PATH = "/health/liveliness";

export interface RecoveryDeps {
  readonly fetch: typeof fetch;
  readonly refreshModels: () => void;
  readonly execute: (command: string) => PromiseLike<unknown>;
  readonly notifier: Notifier;
}

export const gatewayReachable = async (fetchImpl: typeof fetch, root: string): Promise<boolean> =>
  (await sendRequest(fetchImpl, { method: "GET", url: `${root}${LIVELINESS_PATH}` })).kind !== "unreachable";

export const pickModel = async (deps: RecoveryDeps): Promise<void> => {
  deps.refreshModels();
  await deps.execute(Commands.openModelPicker);
};

export const retryGateway = async (deps: RecoveryDeps, root: string): Promise<boolean> => {
  if (await gatewayReachable(deps.fetch, root)) {
    deps.refreshModels();
    return true;
  }
  deps.notifier.error(unreachableNotice(root));
  return false;
};
