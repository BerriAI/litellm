// Package datasources holds the read-only Terraform data sources of the provider. Each one reads
// one resource by id, or by unique name, through the same admin route as its resource.
package datasources

import (
	"context"
	"fmt"
	"net/http"
	"net/url"

	"github.com/hashicorp/terraform-plugin-framework/datasource"
	"github.com/hashicorp/terraform-plugin-framework/datasource/schema"
	"github.com/hashicorp/terraform-plugin-framework/path"
	"github.com/hashicorp/terraform-plugin-framework/types"

	"github.com/litellm/terraform-provider-litellm/internal/client"
	"github.com/litellm/terraform-provider-litellm/internal/resources"
)

// Names are the resource type names that have a data source, as the inventory lists them.
var Names = []string{"model_group", "organization", "team", "credential", "vector_store"}

var (
	_ datasource.DataSource              = (*byIDOrName)(nil)
	_ datasource.DataSourceWithConfigure = (*byIDOrName)(nil)
)

type byIDOrName struct {
	spec *resources.Spec
	c    *client.Client
}

// All is the constructor list of every data source.
func All() []func() datasource.DataSource {
	var out []func() datasource.DataSource
	for _, name := range Names {
		spec, ok := resources.SpecByName(name)
		if !ok {
			continue
		}
		out = append(out, func() datasource.DataSource { return &byIDOrName{spec: spec} })
	}
	return out
}

func (d *byIDOrName) Metadata(_ context.Context, req datasource.MetadataRequest, resp *datasource.MetadataResponse) {
	resp.TypeName = req.ProviderTypeName + "_" + d.spec.TypeName
}

func (d *byIDOrName) Configure(_ context.Context, req datasource.ConfigureRequest, resp *datasource.ConfigureResponse) {
	if req.ProviderData == nil {
		return
	}
	c, ok := req.ProviderData.(*client.Client)
	if !ok {
		resp.Diagnostics.AddError("Unexpected provider data", "the provider handed the data source something other than its client")
		return
	}
	d.c = c
}

// readable reports whether the data source exposes the attribute: secrets and values the gateway
// never returns are not part of it.
func readable(a resources.Attr) bool { return !a.WriteOnly }

// Schema builds the schema of the data source of a spec: `id` and `name` select, the rest is computed.
func Schema(spec *resources.Spec) schema.Schema {
	attrs := map[string]schema.Attribute{}
	for _, a := range spec.AllAttrs() {
		if !readable(a) {
			continue
		}
		selector := a.Name == "id" || a.Name == "name"
		optional, computed := selector, true
		switch a.Kind {
		case resources.KindBool:
			attrs[a.Name] = schema.BoolAttribute{Optional: optional, Computed: computed, Sensitive: a.Sensitive, Description: a.Description}
		case resources.KindInt64:
			attrs[a.Name] = schema.Int64Attribute{Optional: optional, Computed: computed, Sensitive: a.Sensitive, Description: a.Description}
		case resources.KindList:
			attrs[a.Name] = schema.ListAttribute{ElementType: types.StringType, Optional: optional, Computed: computed, Sensitive: a.Sensitive, Description: a.Description}
		default:
			attrs[a.Name] = schema.StringAttribute{Optional: optional, Computed: computed, Sensitive: a.Sensitive, Description: a.Description}
		}
	}
	return schema.Schema{Description: "Reads a " + spec.TypeName + " by id or by unique name.", Attributes: attrs}
}

func (d *byIDOrName) Schema(_ context.Context, _ datasource.SchemaRequest, resp *datasource.SchemaResponse) {
	resp.Schema = Schema(d.spec)
}

// lookup finds the view by id or by unique name.
func lookup(ctx context.Context, c *client.Client, spec *resources.Spec, id, name string) (map[string]any, error) {
	if id != "" {
		res, err := c.Do(ctx, http.MethodGet, spec.Path+"/"+url.PathEscape(id), client.Opts{})
		if err != nil {
			return nil, err
		}
		return res.Body, nil
	}
	items, err := c.ListAll(ctx, spec.Path, nil)
	if err != nil {
		return nil, err
	}
	var found []map[string]any
	for _, item := range items {
		if n, _ := item["name"].(string); n == name {
			found = append(found, item)
		}
	}
	switch len(found) {
	case 0:
		return nil, fmt.Errorf("no %s is named %q", spec.TypeName, name)
	case 1:
		// The listing is a summary: the full view is read by id.
		itemID, _ := found[0]["id"].(string)
		return lookup(ctx, c, spec, itemID, "")
	}
	return nil, fmt.Errorf("%d %s resources are named %q: select one by id", len(found), spec.TypeName, name)
}

func (d *byIDOrName) Read(ctx context.Context, req datasource.ReadRequest, resp *datasource.ReadResponse) {
	var id, name types.String
	resp.Diagnostics.Append(req.Config.GetAttribute(ctx, path.Root("id"), &id)...)
	resp.Diagnostics.Append(req.Config.GetAttribute(ctx, path.Root("name"), &name)...)
	if resp.Diagnostics.HasError() {
		return
	}
	if id.IsUnknown() || name.IsUnknown() {
		resp.Diagnostics.AddError("Selector not known", "id and name must be known to read the data source")
		return
	}
	if id.IsNull() == name.IsNull() {
		resp.Diagnostics.AddError("Select by id or by name", "set exactly one of id and name")
		return
	}
	view, err := lookup(ctx, d.c, d.spec, id.ValueString(), name.ValueString())
	if err != nil {
		resp.Diagnostics.AddError("Reading the "+d.spec.TypeName+" failed", err.Error())
		return
	}
	vals := resources.Values{}
	for _, a := range d.spec.AllAttrs() {
		vals[a.Name] = resources.Val{Null: true}
	}
	if err := resources.ApplyView(d.spec, vals, view); err != nil {
		resp.Diagnostics.AddError("Reading the "+d.spec.TypeName+" failed", err.Error())
		return
	}
	if viewID, ok := view["id"].(string); ok {
		vals["id"] = resources.Val{S: viewID}
	}
	if v, ok := (&client.Response{Body: view}).Version(); ok {
		vals["version"] = resources.Val{I: v}
	}
	for _, a := range d.spec.AllAttrs() {
		if !readable(a) {
			continue
		}
		av, diags := resources.AttrValue(ctx, a, vals[a.Name])
		resp.Diagnostics.Append(diags...)
		if diags.HasError() {
			continue
		}
		resp.Diagnostics.Append(resp.State.SetAttribute(ctx, path.Root(a.Name), av)...)
	}
}
