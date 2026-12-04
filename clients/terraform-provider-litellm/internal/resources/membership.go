package resources

import "fmt"

// membershipCollection is the members route of an organization or a team.
func membershipCollection(v Values) (string, error) {
	scope, scopeID := v["scope"], v["scope_id"]
	if scope.Null || scope.Unknown || scopeID.Null || scopeID.Unknown {
		return "", fmt.Errorf("scope and scope_id are required")
	}
	switch scope.S {
	case "organization":
		return "/organizations/" + scopeID.S + "/members", nil
	case "team":
		return "/teams/" + scopeID.S + "/members", nil
	}
	return "", fmt.Errorf("scope is organization or team")
}

var membershipSpec = &Spec{
	TypeName:    "membership",
	Description: "A user's membership of an organization or a team, with its role. Replaces the member-add actions.",
	Collection:  membershipCollection,
	Update:      UpdatePatch,
	ListRead:    true,
	ImportParse: compositeID("scope", "scope_id", "id"),
	Attrs: []Attr{
		text("scope", required, noBody, desc("organization or team.")),
		text("scope_id", required, noBody, desc("The id of the organization or team.")),
		text("user_id", required),
		text("role", required, mutable),
	},
}
