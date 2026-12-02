package resources

// Changing the content of a prompt publishes a new version through PUT or PATCH: that is an action
// of the lifecycle of the prompt, not state, so every content attribute replaces the prompt.
var promptSpec = &Spec{
	TypeName:    "prompt",
	Description: "A prompt with its first version. A change of content replaces the prompt.",
	Path:        "/prompts",
	IDPath:      "prompt.id",
	Attrs: []Attr{
		text("name", required),
		text("description"),
		text("owner_org_id"),
		text("source_kind"),
		text("environment", writeOnly),
		text("dotprompt", writeOnly),
		object("template_json", writeOnly, wire("template")),
		object("source_config_json", writeOnly, sensitive, noInlineCred, wire("source_config")),
		list("tracked_refs", writeOnly),
		text("credential_id", writeOnly),
	},
}
