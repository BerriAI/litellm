package resources

var serviceAccountSpec = &Spec{
	TypeName:    "service_account",
	Description: "A service account of a team. Its API keys are litellm_key resources owned by it.",
	Path:        "/service-accounts",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("name", required, mutable),
		text("role", required, mutable),
		text("team_id", required),
		text("status", readOnly),
		flag("disabled", mutable, noCreate, derive(func(view map[string]any) (Val, bool) {
			status, ok := view["status"].(string)
			return Val{B: ok && status != "active"}, ok
		})),
	},
}
