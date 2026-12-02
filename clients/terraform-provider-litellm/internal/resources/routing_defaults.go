package resources

var routingDefaultsSpec = &Spec{
	TypeName:    "routing_defaults",
	Description: "The gateway-wide routing defaults. A setting: destroying it only removes it from the state.",
	Path:        "/routing-defaults",
	Update:      UpdatePut,
	Singleton:   true,
	BodyAttr:    "value_json",
	Attrs: []Attr{
		object("value_json", required, mutable, view("value")),
	},
}
