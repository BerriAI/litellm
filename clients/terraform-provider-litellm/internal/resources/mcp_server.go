package resources

// Authentication and static header values are secrets: sent, never read back, hidden from plans.
var mcpServerSpec = &Spec{
	TypeName:    "mcp_server",
	Description: "An MCP server registered at the gateway.",
	Path:        "/mcp-servers",
	Update:      UpdatePut,
	Attrs: []Attr{
		text("name", required, mutable),
		text("transport", required, mutable),
		text("url", mutable),
		text("alias", mutable),
		text("short_prefix", mutable),
		text("owner_org", mutable),
		text("visibility", mutable),
		text("network_exposure", mutable),
		text("protocol_version", mutable),
		list("forward_headers", mutable),
		object("auth_json", required, mutable, secretValue, wire("auth")),
		object("static_headers_json", mutable, secretValue, wire("static_headers")),
		text("openapi_spec_id", mutable),
		text("stdio_spec_id", mutable),
		text("approval_status", readOnly),
	},
}
