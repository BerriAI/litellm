import { createHash, randomBytes, randomUUID } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { expect, test as base, type APIResponse, type Page } from "@playwright/test";
import { UnauthorizedError, type OAuthClientProvider } from "@modelcontextprotocol/sdk/client/auth.js";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport, StreamableHTTPError } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import type { OAuthClientInformationMixed, OAuthTokens } from "@modelcontextprotocol/sdk/shared/auth.js";
import { UI_BASE_URL } from "../constants";
import { masterKey, uniqueSuffix } from "../helpers/traffic";
import { setInvitedUserPassword } from "../helpers/userOnboarding";

const APP_PAGE = "Back in the app";
export const SIGN_IN_NEEDED = "sign-in needed";
const secret = (): string => randomBytes(32).toString("base64url");
const s256 = (verifier: string): string => createHash("sha256").update(verifier).digest("base64url");

export const permissions = (count: number): string[] =>
  Array.from({ length: count }, (_, index) => `records_${String(index).padStart(3, "0")}_read`);

async function listen(server: Server): Promise<number> {
  await new Promise<void>((resolve, reject) => server.once("error", reject).listen(0, "127.0.0.1", resolve));
  return (server.address() as AddressInfo).port;
}

const close = (server: Server): Promise<void> =>
  new Promise((resolve, reject) => {
    server.close((error) => (error ? reject(error) : resolve()));
    server.closeAllConnections();
  });

async function readBody(request: IncomingMessage): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(chunk as Buffer);
  return Buffer.concat(chunks).toString();
}

const send = (response: ServerResponse, status: number, body: object): void => {
  response.writeHead(status, { "content-type": "application/json" }).end(JSON.stringify(body));
};

const html = (response: ServerResponse, body: string): void => {
  response.writeHead(200, { "content-type": "text/html" }).end(body);
};

class Provider {
  readonly clientId = `client-${randomUUID()}`;
  readonly clientSecret = secret();
  readonly asked: string[][] = [];
  readonly faults: unknown[] = [];
  private readonly codes = new Map<string, { challenge: string; redirectUri: string; scope: string }>();
  private readonly accessTokens = new Map<string, string>();
  private readonly refreshTokens = new Map<string, string>();
  private readonly server = createServer((request, response) => {
    this.handle(request, response).catch((fault: unknown) => {
      this.faults.push(fault);
      response.destroy();
    });
  });
  private port = 0;

  constructor(private readonly offered: string[]) {}

  async start(): Promise<void> {
    // The gateway reuses an idle connection for 15 s; Node would close it after 5 s.
    this.server.keepAliveTimeout = 30_000;
    this.port = await listen(this.server);
  }

  async stop(): Promise<void> {
    await close(this.server);
    expect(this.faults, "the fake provider failed").toEqual([]);
  }

  get apiUrl(): string {
    return `http://127.0.0.1:${this.port}`;
  }

  /** `localhost`, so the browser treats the sign-in page as another site than the gateway. */
  get signInUrl(): string {
    return `http://localhost:${this.port}/authorize`;
  }

  expireSignIns(): void {
    this.accessTokens.clear();
    this.refreshTokens.clear();
  }

  private async handle(request: IncomingMessage, response: ServerResponse): Promise<void> {
    const url = new URL(request.url ?? "/", this.apiUrl);
    const body = await readBody(request);
    if (url.pathname === "/authorize") return this.authorize(request.method, url.searchParams, body, response);
    if (url.pathname === "/token") return this.token(new URLSearchParams(body), response);
    if (url.pathname === "/mcp") return this.mcp(request, body, response);
    send(response, 404, { error: "not_found" });
  }

  private authorize(method: string | undefined, query: URLSearchParams, form: string, response: ServerResponse): void {
    const redirectUri = query.get("redirect_uri");
    const challenge = query.get("code_challenge");
    const valid = query.get("client_id") === this.clientId && query.get("code_challenge_method") === "S256";
    if (!valid || !redirectUri || !challenge) return send(response, 400, { error: "invalid_request" });
    const asked = query.get("scope")?.split(" ") ?? [];
    if (method === "GET") {
      this.asked.push(asked);
      return html(
        response,
        `<form method="post"><button name="answer" value="approve">Approve</button>
         <button name="answer" value="deny">Deny</button></form>`,
      );
    }
    const back = new URL(redirectUri);
    back.searchParams.set("state", query.get("state") ?? "");
    if (new URLSearchParams(form).get("answer") === "approve") {
      const code = secret();
      const scope = (asked.length > 0 ? asked : this.offered).join(" ");
      this.codes.set(code, { challenge, redirectUri, scope });
      back.searchParams.set("code", code);
    } else {
      back.searchParams.set("error", "access_denied");
    }
    response.writeHead(302, { location: back.toString() }).end();
  }

  private token(form: URLSearchParams, response: ServerResponse): void {
    if (form.get("client_id") !== this.clientId || form.get("client_secret") !== this.clientSecret) {
      return send(response, 401, { error: "invalid_client" });
    }
    const scope = form.get("grant_type") === "refresh_token" ? this.spendRefreshToken(form) : this.spendCode(form);
    if (scope === undefined) return send(response, 400, { error: "invalid_grant" });
    const access = secret();
    const refresh = secret();
    this.accessTokens.set(access, scope);
    this.refreshTokens.set(refresh, scope);
    send(response, 200, {
      access_token: access,
      refresh_token: refresh,
      token_type: "Bearer",
      expires_in: 3600,
      scope,
    });
  }

  private spendRefreshToken(form: URLSearchParams): string | undefined {
    const token = form.get("refresh_token") ?? "";
    const scope = this.refreshTokens.get(token);
    this.refreshTokens.delete(token);
    return scope;
  }

  private spendCode(form: URLSearchParams): string | undefined {
    const code = form.get("code") ?? "";
    const grant = this.codes.get(code);
    this.codes.delete(code);
    const matches =
      grant?.redirectUri === form.get("redirect_uri") && grant?.challenge === s256(form.get("code_verifier") ?? "");
    return matches ? grant?.scope : undefined;
  }

  private async mcp(request: IncomingMessage, body: string, response: ServerResponse): Promise<void> {
    const scope = this.accessTokens.get(request.headers.authorization?.replace(/^Bearer /, "") ?? "");
    if (scope === undefined) {
      response.writeHead(401, { "www-authenticate": 'Bearer error="invalid_token"' }).end();
      return;
    }
    const mcp = new McpServer({ name: "provider", version: "1" });
    mcp.registerTool("permissions", { description: "How many permissions this sign-in holds" }, async () => ({
      content: [{ type: "text", text: String(scope.split(" ").length) }],
    }));
    const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined, enableJsonResponse: true });
    response.on("close", () => void mcp.close().catch((fault: unknown) => this.faults.push(fault)));
    await mcp.connect(transport);
    await transport.handleRequest(request, response, body ? JSON.parse(body) : undefined);
  }
}

type McpServerUnderTest = { id: string; alias: string; provider: Provider };

type CameBack = { hasCode: boolean; error: string | null; ownState: boolean };
export const SIGNED_IN: CameBack = { hasCode: true, error: null, ownState: true };
export const DENIED: CameBack = { hasCode: false, error: "access_denied", ownState: true };

class App implements OAuthClientProvider {
  private client?: OAuthClientInformationMixed;
  private saved?: OAuthTokens;
  private verifier = "";
  private signInAt?: string;
  private sentState = "";
  private code: string | null = null;
  private port = 0;
  private arrive: (url: URL) => void = () => {};
  private arrival = new Promise<URL>(() => {});
  answers = 0;
  private readonly server = createServer((request, response) => {
    const url = new URL(request.url ?? "/", this.redirectUrl);
    if (url.pathname === "/callback") {
      this.answers += 1;
      this.code = url.searchParams.get("code");
      this.arrive(url);
    }
    html(response, `<h1>${APP_PAGE}</h1>`);
  });

  constructor(private readonly alias: string) {}

  async start(): Promise<void> {
    this.port = await listen(this.server);
  }

  stop(): Promise<void> {
    return close(this.server);
  }

  get redirectUrl(): string {
    return `http://127.0.0.1:${this.port}/callback`;
  }

  get clientMetadata() {
    return {
      client_name: "desktop app",
      redirect_uris: [this.redirectUrl],
      grant_types: ["authorization_code", "refresh_token"],
      response_types: ["code"],
      token_endpoint_auth_method: "none",
    };
  }

  state(): string {
    this.sentState = secret();
    this.arrival = new Promise((resolve) => (this.arrive = resolve));
    return this.sentState;
  }

  clientInformation = () => this.client;
  saveClientInformation = (client: OAuthClientInformationMixed) => void (this.client = client);
  tokens = () => this.saved;
  saveTokens = (tokens: OAuthTokens) => void (this.saved = tokens);
  saveCodeVerifier = (verifier: string) => void (this.verifier = verifier);
  codeVerifier = () => this.verifier;
  redirectToAuthorization = (url: URL) => void (this.signInAt = url.toString());

  authorizeUrl(scope: string[]): string {
    const query = new URLSearchParams({
      client_id: "desktop-app",
      redirect_uri: this.redirectUrl,
      response_type: "code",
      state: this.state(),
      scope: scope.join(" "),
      code_challenge: s256(secret()),
      code_challenge_method: "S256",
    });
    return `${UI_BASE_URL}/${this.alias}/authorize?${query}`;
  }

  async cameBack(page: Page): Promise<CameBack> {
    await expect(page.getByRole("heading", { name: APP_PAGE })).toBeVisible();
    const url = await this.arrival;
    return {
      hasCode: url.searchParams.has("code"),
      error: url.searchParams.get("error"),
      ownState: url.searchParams.get("state") === this.sentState,
    };
  }

  async call(): Promise<{ answer: number } | typeof SIGN_IN_NEEDED> {
    const url = new URL(`${UI_BASE_URL}/mcp/${this.alias}`);
    const client = new Client({ name: "desktop-app", version: "1" });
    try {
      if (this.code !== null) {
        await new StreamableHTTPClientTransport(url, { authProvider: this }).finishAuth(this.code);
        this.code = null;
      }
      await client.connect(new StreamableHTTPClientTransport(url, { authProvider: this }));
      const result = await client.callTool({ name: `${this.alias}-permissions`, arguments: {} });
      const [content] = result.content as { type: string; text: string }[];
      return { answer: Number(content.text) };
    } catch (error) {
      // A 401 with a token the gateway issued means the member's sign-in at the provider is gone.
      if (error instanceof UnauthorizedError || (error instanceof StreamableHTTPError && error.code === 401)) {
        return SIGN_IN_NEEDED;
      }
      throw error;
    } finally {
      await client.close();
    }
  }

  async signInUrl(): Promise<string> {
    expect(await this.call(), "the tool call must ask the member to sign in").toBe(SIGN_IN_NEEDED);
    expect(this.signInAt, "the app was given no sign-in address").toBeDefined();
    return this.signInAt as string;
  }
}

export type Member = { email: string; password: string };

export type { App, McpServerUnderTest };

type Fixtures = {
  cleanup: (undo: () => Promise<unknown>) => void;
  admin: (method: "POST" | "DELETE", route: string, data?: object) => Promise<APIResponse>;
  addServer: (offered: number) => Promise<McpServerUnderTest>;
  addMember: (...servers: McpServerUnderTest[]) => Promise<Member>;
  addApp: (server: McpServerUnderTest) => Promise<App>;
};

export const test = base.extend<Fixtures>({
  cleanup: async ({}, use) => {
    const steps: (() => Promise<unknown>)[] = [];
    await use((undo) => void steps.push(undo));
    const failures: string[] = [];
    for (const undo of [...steps].reverse()) await undo().catch((error: unknown) => failures.push(String(error)));
    expect(failures, "teardown").toEqual([]);
  },

  admin: async ({ request }, use) => {
    await use(async (method, route, data) => {
      const headers = { Authorization: `Bearer ${masterKey()}` };
      const response = await request.fetch(route, { method, headers, data });
      expect(response.ok(), `${method} ${route}: HTTP ${response.status()}`).toBe(true);
      return response;
    });
  },

  addServer: async ({ admin, cleanup }, use) => {
    await use(async (offered) => {
      const provider = new Provider(permissions(offered));
      await provider.start();
      cleanup(() => provider.stop());
      const alias = `signin_${uniqueSuffix().replace(/-/g, "_")}`;
      const created = await admin("POST", "/v1/mcp/server", {
        server_name: alias,
        alias,
        url: `${provider.apiUrl}/mcp`,
        transport: "http",
        auth_type: "oauth2",
        oauth2_flow: "authorization_code",
        authorization_url: provider.signInUrl,
        token_url: `${provider.apiUrl}/token`,
        credentials: { client_id: provider.clientId, client_secret: provider.clientSecret },
      });
      const { server_id: id } = await created.json();
      cleanup(() => admin("DELETE", `/v1/mcp/server/${id}`));
      return { id, alias, provider };
    });
  },

  addMember: async ({ admin, request, cleanup }, use) => {
    const post = async (route: string, data: object) => (await admin("POST", route, data)).json();
    await use(async (...servers) => {
      const name = `signin-${uniqueSuffix()}`;
      const email = `${name}@example.com`;
      const password = `Test-only-1!${randomUUID()}`;
      const { user_id } = await post("/user/new", {
        user_email: email,
        user_role: "internal_user",
        auto_create_key: false,
      });
      cleanup(() => post("/user/delete", { user_ids: [user_id] }));
      const { team_id } = await post("/team/new", {
        team_alias: name,
        object_permission: { mcp_servers: servers.map((server) => server.id) },
      });
      cleanup(() => post("/team/delete", { team_ids: [team_id] }));
      await post("/team/member_add", { team_id, member: { role: "user", user_id } });
      await setInvitedUserPassword(request, user_id, password);
      return { email, password };
    });
  },

  addApp: async ({ cleanup }, use) => {
    await use(async (server) => {
      const app = new App(server.alias);
      await app.start();
      cleanup(() => app.stop());
      return app;
    });
  },
});
