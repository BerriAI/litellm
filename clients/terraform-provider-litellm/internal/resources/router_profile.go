package resources

// The route is /admin/v1/router-profiles of feature/routing-subscriptions: it is absent from
// console/openapi/admin.json until that branch is merged, and the OpenAPI match tests need it.
var routerProfileSpec = &Spec{
	TypeName:    "router_profile",
	Description: "A smart router profile (semantic, complexity, adaptive or quality). The kind never changes.",
	Path:        "/router-profiles",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("name", required, mutable),
		text("kind", required),
		text("org_id"),
		object("config_json", required, mutable, sensitive, wire("config")),
		text("default_target", mutable),
		list("tags", mutable),
	},
}
