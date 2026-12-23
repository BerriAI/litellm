import "./schema";

// Routes that are not in the generated schema yet.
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
