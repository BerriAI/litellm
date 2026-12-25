export class LanguageModelTextPart {
  constructor(readonly value: string) {}
}

export class LanguageModelToolCallPart {
  constructor(
    readonly callId: string,
    readonly name: string,
    readonly input: object,
  ) {}
}

export const LanguageModelChatToolMode = { Auto: 1, Required: 2 } as const;

type Listener<T> = (value: T) => void;

interface Subscription {
  dispose(): void;
}

export class EventEmitter<T> {
  private readonly listeners: Listener<T>[] = [];

  readonly event = (listener: Listener<T>): Subscription => {
    this.listeners.push(listener);
    return {
      dispose: () => {
        const index = this.listeners.indexOf(listener);
        if (index >= 0) {
          this.listeners.splice(index, 1);
        }
      },
    };
  };

  fire(value: T): void {
    [...this.listeners].forEach((listener) => listener(value));
  }

  dispose(): void {
    this.listeners.splice(0);
  }
}

export interface MockCancellationToken {
  readonly isCancellationRequested: boolean;
  onCancellationRequested(listener: Listener<void>): Subscription;
}

export class CancellationTokenSource {
  private readonly emitter = new EventEmitter<void>();
  private cancelled = false;
  private disposed = 0;
  readonly token: MockCancellationToken;

  constructor() {
    const source = this;
    this.token = {
      get isCancellationRequested(): boolean {
        return source.cancelled;
      },
      onCancellationRequested: (listener) => {
        const subscription = source.emitter.event(listener);
        return {
          dispose: () => {
            source.disposed += 1;
            subscription.dispose();
          },
        };
      },
    };
  }

  get disposedListeners(): number {
    return this.disposed;
  }

  cancel(): void {
    this.cancelled = true;
    this.emitter.fire();
  }
}

export const StatusBarAlignment = { Left: 1, Right: 2 } as const;

export interface MockStatusBarItem {
  name: string | undefined;
  text: string;
  tooltip: string | undefined;
  command: string | undefined;
  shown: boolean;
  show(): void;
  dispose(): void;
}

export const createdStatusBarItems: MockStatusBarItem[] = [];

export const ProgressLocation = { SourceControl: 1, Window: 10, Notification: 15 } as const;

export interface ShownMessage {
  readonly level: "error" | "warning" | "information";
  readonly message: string;
  readonly buttons: readonly string[];
}

export const shownMessages: ShownMessage[] = [];
export const messageAnswers: (string | undefined)[] = [];
export const inputPrompts: (string | undefined)[] = [];
export const inputAnswers: (string | undefined)[] = [];

const showMessage =
  (level: ShownMessage["level"]) =>
  async (message: string, ...items: unknown[]): Promise<string | undefined> => {
    shownMessages.push({ level, message, buttons: items.filter((item): item is string => typeof item === "string") });
    return messageAnswers.shift();
  };

export const window = {
  showErrorMessage: showMessage("error"),
  showWarningMessage: showMessage("warning"),
  showInformationMessage: showMessage("information"),
  showInputBox: async (options?: { readonly prompt?: string }): Promise<string | undefined> => {
    inputPrompts.push(options?.prompt);
    return inputAnswers.shift();
  },
  withProgress: async <T>(_options: unknown, task: (progress: { report(value: unknown): void }, token: MockCancellationToken) => Promise<T>): Promise<T> =>
    task({ report: () => undefined }, new CancellationTokenSource().token),
  createStatusBarItem: (): MockStatusBarItem => {
    const item: MockStatusBarItem = {
      name: undefined,
      text: "",
      tooltip: undefined,
      command: undefined,
      shown: false,
      show() {
        item.shown = true;
      },
      dispose() {
        item.shown = false;
      },
    };
    createdStatusBarItems.push(item);
    return item;
  },
};

export const executedCommands: unknown[][] = [];

export const commands = {
  executeCommand: async (...args: unknown[]): Promise<undefined> => {
    executedCommands.push(args);
    return undefined;
  },
};
