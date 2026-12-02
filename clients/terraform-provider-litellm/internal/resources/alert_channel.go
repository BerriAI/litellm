package resources

var alertChannelSpec = &Spec{
	TypeName:    "alert_channel",
	Description: "An alert channel. The credential is referenced by credential_id.",
	Path:        "/alert-channels",
	Update:      UpdatePatch,
	NoIfMatch:   true,
	Attrs: []Attr{
		text("kind", required),
		object("config_json", mutable, sensitive, noInlineCred, wire("config")),
		text("credential_id", mutable),
		text("owner_org"),
		flag("active", mutable, noCreate),
	},
}
