package resources

var jwtKeyMappingSpec = &Spec{
	TypeName:    "jwt_key_mapping",
	Description: "A mapping from a JWT claim of an identity provider to a key.",
	Path:        "/jwt-key-mappings",
	Update:      UpdatePatch,
	ListRead:    true,
	Attrs: []Attr{
		text("provider_id", required),
		text("claim_name", required, mutable),
		text("claim_value", required, mutable),
		text("key_id", required, mutable),
	},
}
