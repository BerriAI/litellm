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
    "/v1/mcp/toolset/addable_servers": {
      parameters: { query?: never; header?: never; path?: never; cookie?: never };
      get?: never;
      put?: never;
      post: {
        parameters: { query?: never; header?: never; path?: never; cookie?: never };
        requestBody: { content: { "application/json": { server_ids: string[] } } };
        responses: {
          200: {
            headers: { [name: string]: unknown };
            content: { "application/json": { server_ids: string[] } };
          };
        };
      };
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

interface RoleBase {
  role_id: string;
  name: string;
  description: string;
  permissions: string[];
  unknown_permissions: string[];
}

interface BuiltInRole extends RoleBase {
  built_in: true;
  // Always null. Typed with number because openapi-fetch drops a property that can only be null.
  version: number | null;
}

export interface CustomRole extends RoleBase {
  built_in: false;
  version: number;
}

export type Role = BuiltInRole | CustomRole;

export interface PermissionOption {
  name: string;
  description: string;
  trusted: boolean;
}

export interface RoleFields {
  name: string;
  description: string;
  permissions: string[];
}

export interface AssignedRole {
  role_id: string;
  name: string | null;
  known: boolean;
  assigned_by: string;
  created_at: string;
}

export interface RoleList {
  roles: Role[];
  permissions: PermissionOption[];
}

interface Call<Path, Status extends number, Body> {
  parameters: { query?: never; header?: never; cookie?: never } & Path;
  requestBody?: never;
  responses: Record<Status, { headers: { [name: string]: unknown }; content: Body }>;
}

type Read<Path, Body> = Call<Path, 200, { "application/json": Body }>;
type Save<Path, Fields, Status extends number> = Omit<
  Call<Path, Status, { "application/json": Role }>,
  "requestBody"
> & { requestBody: { content: { "application/json": Fields } } };
type Write = Call<{ path: { user_id: string; role_id: string } }, 204, never>;

declare module "./schema" {
  interface paths {
    "/management/v1/roles": { get: Read<{ path?: never }, RoleList>; post: Save<{ path?: never }, RoleFields, 201> };
    "/management/v1/roles/{role_id}": {
      put: Save<{ path: { role_id: string } }, RoleFields & { version: number }, 200>;
      delete: Call<{ path: { role_id: string } }, 204, never>;
    };
    "/management/v1/users/{user_id}/roles": { get: Read<{ path: { user_id: string } }, { roles: AssignedRole[] }> };
    "/management/v1/users/{user_id}/roles/{role_id}": { put: Write; delete: Write };
  }
}
