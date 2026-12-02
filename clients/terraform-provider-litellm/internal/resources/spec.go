// Package resources holds the Terraform resources of the provider. Every resource is one Spec: the
// admin route it maps to and its attributes. One engine (engine.go) turns a Spec into the schema and
// the Create, Read, Update, Delete and import behaviour, so the optimistic-concurrency, idempotency
// and secret rules exist in one place.
package resources

import "strings"

// Kind is the type of an attribute.
type Kind int

const (
	// KindString is a Terraform string.
	KindString Kind = iota
	// KindBool is a Terraform bool.
	KindBool
	// KindInt64 is a Terraform number held as int64.
	KindInt64
	// KindList is a list of strings.
	KindList
	// KindJSON is a JSON object carried as a string (`jsonencode(...)`). It is config-authoritative:
	// a value in state is never overwritten by what the gateway returns, because the gateway masks
	// secrets and adds defaults; the gateway's value only fills an empty attribute (import).
	KindJSON
)

// Attr is one attribute of a resource.
type Attr struct {
	Name        string
	Description string
	Kind        Kind
	// Wire is the JSON field of the request body (dots nest: `owner.user_id`); default Name.
	Wire string
	// ViewPath is where the gateway's view holds the value (dots nest); default Wire.
	ViewPath string
	// Required attributes must be configured; ReadOnly ones are only set by the gateway.
	Required bool
	ReadOnly bool
	// Stable read-only attributes never change after creation (no "known after apply" on update).
	Stable bool
	// Sensitive attributes are hidden from plan output and logs.
	Sensitive bool
	// Mutable attributes are updated in place; every other configurable attribute forces a new
	// resource when it changes.
	Mutable bool
	// WriteOnly attributes are sent but never read back (secrets, or values the view does not hold).
	WriteOnly bool
	// NoCreate attributes are not in the create body: a follow-up update sets them.
	NoCreate bool
	// RejectSecrets refuses a JSON value that names a credential field (api_key, password, ...): a
	// credential is only referenced by id.
	RejectSecrets bool
	// NoBody attributes are not sent in create or update bodies (they select a path, or drive an action).
	NoBody bool
	// NullableList lists have no empty default: absent and empty differ at the gateway.
	NullableList bool
	// Derive computes the value from the view when the view has no field of its own.
	Derive func(view map[string]any) (Val, bool)
}

func (a Attr) wire() string {
	if a.Wire != "" {
		return a.Wire
	}
	return a.Name
}

func (a Attr) viewPath() string {
	if a.ViewPath != "" {
		return a.ViewPath
	}
	return a.wire()
}

// UpdateMode is how a resource changes in place.
type UpdateMode int

const (
	// UpdateNone resources are replaced on every change.
	UpdateNone UpdateMode = iota
	// UpdatePatch sends the changed mutable attributes.
	UpdatePatch
	// UpdatePut sends every mutable attribute.
	UpdatePut
)

// Toggle is a bool attribute driven by two action routes instead of a body field (`blocked`).
type Toggle struct {
	Attr      string
	OnSuffix  string
	OffSuffix string
}

// Spec describes one resource.
type Spec struct {
	// TypeName is the name after the provider prefix: `key` is `litellm_key`.
	TypeName    string
	Description string
	// Path is the collection under /admin/v1 (the item is Path + "/" + id).
	Path string
	// Collection overrides Path when the collection depends on attributes (memberships).
	Collection func(Values) (string, error)
	// IDPath is the field of the create answer holding the id (default `id`).
	IDPath string
	// IDAttr names an attribute whose value is the id (price overrides are addressed by key).
	IDAttr string
	Attrs  []Attr
	Update UpdateMode
	// NoIfMatch skips the version header on updates (routes that take none).
	NoIfMatch bool
	// DeleteVia replaces the DELETE call by a POST of Path/{id}+DeleteVia (a key is revoked).
	DeleteVia string
	// ReadPath is the route a read uses when it differs from the write route (access group members
	// are written at /members and read with the group).
	ReadPath func(Values) (string, error)
	// ListRead reads an item from the collection listing (routes without a GET by id).
	ListRead bool
	// QueryAttrs are attributes sent as query parameters on item and list calls.
	QueryAttrs []string
	// SecretAttr is the attribute receiving the create answer's `secret`, written once.
	SecretAttr string
	Toggle     *Toggle
	// Gone reports a view that stands for a removed resource.
	Gone func(view map[string]any) bool
	// ImportParse splits a composite import id into attribute values; nil is a plain id.
	ImportParse func(id string) (map[string]string, error)
	// BodyAttr is the JSON attribute that is the whole request body (a singleton setting).
	BodyAttr string
	// Singleton resources have one fixed route and cannot be deleted.
	Singleton bool
}

func (s *Spec) idPath() string {
	if s.IDPath != "" {
		return s.IDPath
	}
	return "id"
}

// AllAttrs is the declared attributes plus the synthetic `id` and `version`.
func (s *Spec) AllAttrs() []Attr {
	out := []Attr{
		{Name: "id", Kind: KindString, ReadOnly: true, Stable: true, Description: "The id the gateway assigned."},
		{Name: "version", Kind: KindInt64, ReadOnly: true, Description: "The version used as If-Match for the next update."},
	}
	return append(out, s.Attrs...)
}

// Attr finds a declared attribute.
func (s *Spec) Attr(name string) (Attr, bool) {
	for _, a := range s.AllAttrs() {
		if a.Name == name {
			return a, true
		}
	}
	return Attr{}, false
}

// BodyFields are the wire names of the request body fields the resource can write, with the dots
// of nested names kept as the top-level field (`owner.user_id` is `owner`).
func (s *Spec) BodyFields() []string {
	var out []string
	for _, a := range s.Attrs {
		if a.ReadOnly || a.NoBody {
			continue
		}
		out = append(out, strings.SplitN(a.wire(), ".", 2)[0])
	}
	return out
}

// Val is one attribute value.
type Val struct {
	Null    bool
	Unknown bool
	S       string
	B       bool
	I       int64
	L       []string
}

// Values maps attribute names to values.
type Values map[string]Val

func str(s string) Val { return Val{S: s} }

func (v Val) equal(o Val) bool {
	if v.Null != o.Null || v.Unknown != o.Unknown {
		return false
	}
	if v.S != o.S || v.B != o.B || v.I != o.I || len(v.L) != len(o.L) {
		return false
	}
	for i := range v.L {
		if v.L[i] != o.L[i] {
			return false
		}
	}
	return true
}
