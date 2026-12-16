import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { test as base } from "@playwright/test";

type MemberAndServer = {
  email: string;
  password: string;
  server: string;
  issuer: string;
};
type Callback = {
  outcome: "code" | "access_denied" | "unexpected";
  stateMatches: boolean;
};
type Observation = {
  grantReady: boolean;
  grantAuthMethods: string[];
  vendorRegistrations: number;
  vendorAuthorizations: number;
  vendorApprovals: number;
  vendorExchanges: number;
  clientRegistrations: number;
  callbacks: Callback[];
  sessionExchangeAttempts: number;
  sessionExchanges: number;
  executions: number;
};
type Exchange = {
  status: number;
  error: string | null;
  hasSession: boolean;
  hasTokenFields: boolean;
};
type Replies = {
  start: {
    authorizationUrl: string;
    callbackOrigin: string;
    freshState: boolean;
  };
  observe: Observation;
  exchange: Exchange;
  reject: Exchange;
  call: { result: string; sessionOrdinal: number };
};

async function within<T>(
  operation: Promise<T>,
  milliseconds: number,
  label: string,
): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  try {
    return await Promise.race([
      operation,
      new Promise<never>((_, reject) => {
        timer = setTimeout(
          () => reject(new Error(`Connect helper timed out: ${label}`)),
          milliseconds,
        );
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

class ConnectHelper {
  private readonly child;
  private readonly lines;
  private readonly closed;

  constructor(python: string) {
    this.child = spawn(
      python,
      ["-m", "integration._support.mcp_connect_browser"],
      {
        stdio: ["pipe", "pipe", "ignore"],
      },
    );
    this.child.on("error", () => {});
    this.child.stdin.on("error", () => {});
    this.lines = createInterface({
      input: this.child.stdout,
      crlfDelay: Infinity,
    })[Symbol.asyncIterator]();
    this.closed = new Promise<number | null>((resolve) =>
      this.child.once("close", resolve),
    );
  }

  ready(): Promise<MemberAndServer> {
    return this.read("ready");
  }

  async command<K extends keyof Replies>(command: K): Promise<Replies[K]> {
    await this.write(command);
    return this.read(command);
  }

  async stop(): Promise<void> {
    try {
      await this.write("stop");
      this.child.stdin.end();
      const result = await this.read<{ stopped: boolean }>("stop");
      if (!result.stopped || (await within(this.closed, 5_000, "exit")) !== 0) {
        throw new Error("Connect helper did not exit cleanly");
      }
    } finally {
      if (this.child.exitCode === null && this.child.signalCode === null)
        this.child.kill("SIGKILL");
      await within(this.closed, 5_000, "reap");
    }
  }

  private write(command: string): Promise<void> {
    return within(
      new Promise<void>((resolve, reject) => {
        this.child.stdin.write(`${command}\n`, (error) => {
          if (error)
            reject(new Error(`Connect helper pipe closed: ${command}`));
          else resolve();
        });
      }),
      5_000,
      command,
    );
  }

  private async read<T>(label: string): Promise<T> {
    const line = await within(this.lines.next(), 20_000, label);
    if (line.done)
      throw new Error(`Connect helper exited before replying: ${label}`);
    let reply: T & { failure?: unknown };
    try {
      reply = JSON.parse(line.value);
    } catch {
      throw new Error(`Connect helper sent an invalid reply: ${label}`);
    }
    if (reply.failure)
      throw new Error(
        `Connect helper failed at ${label}: ${JSON.stringify(reply.failure)}`,
      );
    return reply;
  }
}

export const test = base.extend<{
  connect: { member: MemberAndServer; command: ConnectHelper["command"] };
}>({
  connect: async ({}, use) => {
    const python = process.env.INTEGRATION_PYTHON;
    if (!python)
      throw new Error(
        "INTEGRATION_PYTHON is required for the Connect browser tests",
      );
    const helper = new ConnectHelper(python);
    let ready = false;
    try {
      const member = await helper.ready();
      ready = true;
      await use({ member, command: helper.command.bind(helper) });
    } finally {
      if (ready) await helper.stop();
      else await helper.stop().catch(() => {});
    }
  },
});
