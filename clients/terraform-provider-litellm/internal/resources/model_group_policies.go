package resources

// The policies of a model group are separate routes with their own version: one resource each. The
// group's own aliases and visibility are attributes of litellm_model_group (same PATCH route), so
// they are not repeated here.

func modelGroupChild(suffix string) func(Values) (string, error) {
	return func(v Values) (string, error) {
		id := v["model_group_id"]
		if id.Null || id.Unknown || id.S == "" {
			return "", errMissing("model_group_id")
		}
		return "/model-groups/" + id.S + suffix, nil
	}
}

func parentImport(attr string) func(string) (map[string]string, error) {
	return func(id string) (map[string]string, error) {
		return map[string]string{"id": id, attr: id}, nil
	}
}

var modelGroupFallbacksSpec = &Spec{
	TypeName:    "model_group_fallbacks",
	Description: "The fallback chains of a model group. Destroying it only removes it from the state.",
	Collection:  modelGroupChild("/fallbacks"),
	IDAttr:      "model_group_id",
	Singleton:   true,
	Update:      UpdatePut,
	ImportParse: parentImport("model_group_id"),
	Attrs: []Attr{
		text("model_group_id", required, noBody),
		list("general", mutable),
		list("context_window", mutable),
		list("content_policy", mutable),
	},
}

var modelGroupRoutingPolicySpec = &Spec{
	TypeName:    "model_group_routing_policy",
	Description: "The routing policy of a model group. Destroying it only removes it from the state.",
	Collection:  modelGroupChild("/routing-policy"),
	IDAttr:      "model_group_id",
	Singleton:   true,
	Update:      UpdatePut,
	BodyAttr:    "policy_json",
	ImportParse: parentImport("model_group_id"),
	Attrs: []Attr{
		text("model_group_id", required, noBody),
		object("policy_json", required, mutable, view("routing_policy")),
	},
}

var modelGroupCachePolicySpec = &Spec{
	TypeName:    "model_group_cache_policy",
	Description: "The response cache policy of a model group. Destroying it only removes it from the state.",
	Collection:  modelGroupChild("/cache-policy"),
	IDAttr:      "model_group_id",
	Singleton:   true,
	Update:      UpdatePut,
	ImportParse: parentImport("model_group_id"),
	Attrs: []Attr{
		text("model_group_id", required, noBody),
		flag("enabled", required, mutable, view("cache_policy.enabled")),
		number("ttl_s", required, mutable, view("cache_policy.ttl_s")),
	},
}

// The members route is written with PUT /access-groups/{id}/members and read with the group.
var accessGroupMembersSpec = &Spec{
	TypeName:    "access_group_members",
	Description: "The model groups and MCP servers of an access group. Destroying it only removes it from the state.",
	Collection: func(v Values) (string, error) {
		id := v["access_group_id"]
		if id.Null || id.Unknown || id.S == "" {
			return "", errMissing("access_group_id")
		}
		return "/access-groups/" + id.S + "/members", nil
	},
	ReadPath: func(v Values) (string, error) {
		id := v["access_group_id"]
		if id.Null || id.Unknown || id.S == "" {
			return "", errMissing("access_group_id")
		}
		return "/access-groups/" + id.S, nil
	},
	IDAttr:      "access_group_id",
	Singleton:   true,
	Update:      UpdatePut,
	ImportParse: parentImport("access_group_id"),
	Attrs: []Attr{
		text("access_group_id", required, noBody),
		list("model_group_ids", mutable),
		list("mcp_server_ids", mutable),
	},
}
