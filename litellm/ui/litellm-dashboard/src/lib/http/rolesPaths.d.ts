import "./schema";

// Routes that are not in the generated schema yet.
export interface ToolCall {
  request_id: string;
  started_at: string;
  ended_at: string;
  user_id: string | null;
  team_id: string | null;
  status: string;
  tool: string | null;
  server_name: string | null;
  server_id: string | null;
  error_code: string | null;
  error_message: string | null;
}

declare module "./schema" {
  interface paths {
    "/management/v1/users/me/permissions": {
      parameters: { query?: never; header?: never; path?: never; cookie?: never };
      get: {
        parameters: { query?: never; header?: never; path?: never; cookie?: never };
        requestBody?: never;
        responses: {
          200: { headers: { [name: string]: unknown }; content: { "application/json": { permissions: string[] } } };
        };
      };
      put?: never;
      post?: never;
      delete?: never;
      options?: never;
      head?: never;
      patch?: never;
      trace?: never;
    };
    "/v1/mcp/logs": {
      parameters: { query?: never; header?: never; path?: never; cookie?: never };
      get: {
        parameters: {
          query: {
            start_date: string;
            end_date: string;
            user_id?: string;
            team_id?: string;
            server?: string;
            tool?: string;
            status?: "success" | "failure";
            page_size?: number;
            cursor?: string;
          };
          header?: never;
          path?: never;
          cookie?: never;
        };
        requestBody?: never;
        responses: {
          200: {
            headers: { [name: string]: unknown };
            content: { "application/json": { calls: ToolCall[]; next_cursor: string | null } };
          };
        };
      };
      put?: never;
      post?: never;
      delete?: never;
      options?: never;
      head?: never;
      patch?: never;
      trace?: never;
    };
    "/v1/mcp/server/{server_id}/tools": {
      parameters: { query?: never; header?: never; path?: never; cookie?: never };
      get: {
        parameters: {
          query?: { include_disabled_tools?: boolean };
          header?: never;
          path: { server_id: string };
          cookie?: never;
        };
        requestBody?: never;
        responses: {
          200: {
            headers: { [name: string]: unknown };
            content: { "application/json": { tools: { name: string; description?: string }[] } };
          };
        };
      };
      put?: never;
      post?: never;
      delete?: never;
      options?: never;
      head?: never;
      patch?: never;
      trace?: never;
    };
  }
}
