package resources

import (
	"fmt"
	"strings"
)

// priceOverrideID reads `key` or `org_id|key`.
func priceOverrideID(id string) (map[string]string, error) {
	out := map[string]string{"id": id, "key": id}
	if org, key, ok := strings.Cut(id, "|"); ok {
		if org == "" || key == "" {
			return nil, fmt.Errorf("the import id is key or org_id|key")
		}
		out = map[string]string{"id": key, "key": key, "org_id": org}
	}
	return out, nil
}

var priceOverrideSpec = &Spec{
	TypeName:    "price_override",
	Description: "A price override of a model, gateway-wide or of one organization.",
	Path:        "/price-overrides",
	IDAttr:      "key",
	Update:      UpdatePatch,
	NoIfMatch:   true,
	ListRead:    true,
	QueryAttrs:  []string{"org_id"},
	ImportParse: priceOverrideID,
	Attrs: []Attr{
		text("key", required, desc("`<model>` or `<provider>/<model>`.")),
		text("org_id"),
		object("price_json", required, mutable, wire("price"), view("price")),
	},
}
