package resources

import (
	"fmt"
	"strings"

	"github.com/hashicorp/terraform-plugin-framework/resource"
)

type mod func(*Attr)

func build(name string, kind Kind, mods []mod) Attr {
	a := Attr{Name: name, Kind: kind}
	for _, m := range mods {
		m(&a)
	}
	return a
}

func text(name string, mods ...mod) Attr   { return build(name, KindString, mods) }
func flag(name string, mods ...mod) Attr   { return build(name, KindBool, mods) }
func number(name string, mods ...mod) Attr { return build(name, KindInt64, mods) }
func list(name string, mods ...mod) Attr   { return build(name, KindList, mods) }
func object(name string, mods ...mod) Attr { return build(name, KindJSON, mods) }

var (
	required     mod = func(a *Attr) { a.Required = true }
	mutable      mod = func(a *Attr) { a.Mutable = true }
	readOnly     mod = func(a *Attr) { a.ReadOnly = true }
	stable       mod = func(a *Attr) { a.ReadOnly, a.Stable = true, true }
	sensitive    mod = func(a *Attr) { a.Sensitive = true }
	writeOnly    mod = func(a *Attr) { a.WriteOnly = true }
	secretValue  mod = func(a *Attr) { a.Sensitive, a.WriteOnly = true, true }
	noBody       mod = func(a *Attr) { a.NoBody = true }
	noCreate     mod = func(a *Attr) { a.NoCreate = true }
	nullableList mod = func(a *Attr) { a.NullableList = true }
	noInlineCred mod = func(a *Attr) { a.RejectSecrets = true }
)

func wire(name string) mod { return func(a *Attr) { a.Wire = name } }
func view(name string) mod { return func(a *Attr) { a.ViewPath = name } }
func desc(text string) mod { return func(a *Attr) { a.Description = text } }
func derive(f func(map[string]any) (Val, bool)) mod {
	return func(a *Attr) { a.Derive = f }
}

// stateIs derives a bool attribute from the view's `field` string: true when it equals `value`.
func stateIs(field, value string) func(map[string]any) (Val, bool) {
	return func(view map[string]any) (Val, bool) {
		s, ok := view[field].(string)
		if !ok {
			return Val{}, false
		}
		return Val{B: s == value}, true
	}
}

func deletedView(view map[string]any) bool {
	deleted, _ := view["deleted"].(bool)
	return deleted
}

// compositeID splits `a/b/c` import ids into the named attributes.
func compositeID(names ...string) func(string) (map[string]string, error) {
	return func(id string) (map[string]string, error) {
		parts := strings.Split(id, "/")
		if len(parts) != len(names) {
			return nil, fmt.Errorf("the import id is %s", strings.Join(names, "/"))
		}
		out := map[string]string{}
		for i, n := range names {
			if parts[i] == "" {
				return nil, fmt.Errorf("the import id is %s with every part set", strings.Join(names, "/"))
			}
			out[n] = parts[i]
		}
		return out, nil
	}
}

// Blocked names a resource of the inventory that has no admin route, with the evidence.
type Blocked struct {
	Name   string
	Route  string
	Reason string
}

// BlockedResources are inventory entries without a route: not invented.
var BlockedResources = []Blocked{
	{Name: "router_profile", Route: "/router-profiles", Reason: "console/openapi/admin.json has no path containing `router`; the inventory row E-T1-4 states the route does not exist"},
	{Name: "vector_store", Route: "/vector-stores", Reason: "console/openapi/admin.json has no path containing `vector`; no admin route manages vector stores"},
}

// All is the constructor list of every resource of the provider.
func All() []func() resource.Resource {
	specs := Specs()
	out := make([]func() resource.Resource, 0, len(specs))
	for _, s := range specs {
		out = append(out, New(s))
	}
	return out
}
