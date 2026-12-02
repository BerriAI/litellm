package resources

// The sub-resource routes of a model group (fallbacks, routing-policy, cache-policy, visibility,
// aliases) are separate PUT routes with their own version: only the group's own fields are managed here.
var modelGroupSpec = &Spec{
	TypeName:    "model_group",
	Description: "A model group (the name clients call).",
	Path:        "/model-groups",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("name", required, mutable),
		text("kind", mutable),
		text("owner_org_id"),
		text("visibility", mutable),
		object("admission_json", mutable, wire("admission")),
		object("wildcard_json", mutable, wire("wildcard")),
		list("aliases", mutable),
	},
}
