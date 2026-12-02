package resources

var alertRouteSpec = &Spec{
	TypeName:    "alert_route",
	Description: "A route from an alert type to a channel. A change replaces the route.",
	Path:        "/alert-routes",
	ListRead:    true,
	Attrs: []Attr{
		text("alert_type", required),
		text("channel_id", required),
		object("scope_json", required, wire("scope")),
		number("digest_interval_s"),
		flag("enabled"),
		text("filter"),
		text("min_level"),
	},
}
