package resources

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"

	"github.com/hashicorp/terraform-plugin-framework/attr"
	"github.com/hashicorp/terraform-plugin-framework/diag"
	"github.com/hashicorp/terraform-plugin-framework/path"
	"github.com/hashicorp/terraform-plugin-framework/resource"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/boolplanmodifier"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/int64planmodifier"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/listdefault"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/listplanmodifier"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/stringplanmodifier"
	"github.com/hashicorp/terraform-plugin-framework/schema/validator"
	"github.com/hashicorp/terraform-plugin-framework/types"

	"github.com/litellm/terraform-provider-litellm/internal/client"
)

var (
	_ resource.Resource                = (*generic)(nil)
	_ resource.ResourceWithConfigure   = (*generic)(nil)
	_ resource.ResourceWithImportState = (*generic)(nil)
)

type generic struct {
	spec *Spec
	c    *client.Client
}

// New returns the constructor of the resource a spec describes.
func New(spec *Spec) func() resource.Resource {
	return func() resource.Resource { return &generic{spec: spec} }
}

func (r *generic) Metadata(_ context.Context, req resource.MetadataRequest, resp *resource.MetadataResponse) {
	resp.TypeName = req.ProviderTypeName + "_" + r.spec.TypeName
}

func (r *generic) Configure(_ context.Context, req resource.ConfigureRequest, resp *resource.ConfigureResponse) {
	if req.ProviderData == nil {
		return
	}
	c, ok := req.ProviderData.(*client.Client)
	if !ok {
		resp.Diagnostics.AddError("Unexpected provider data", "the provider handed the resource something other than its client")
		return
	}
	r.c = c
}

func (r *generic) Schema(_ context.Context, _ resource.SchemaRequest, resp *resource.SchemaResponse) {
	resp.Schema = Schema(r.spec)
}

// jsonObject validates that a string holds a JSON object.
type jsonObject struct{ rejectSecrets bool }

func (jsonObject) Description(context.Context) string {
	return "must be a JSON object (use jsonencode)"
}
func (j jsonObject) MarkdownDescription(ctx context.Context) string {
	return j.Description(ctx)
}

func (j jsonObject) ValidateString(_ context.Context, req validator.StringRequest, resp *validator.StringResponse) {
	if req.ConfigValue.IsNull() || req.ConfigValue.IsUnknown() {
		return
	}
	var v any
	if err := json.Unmarshal([]byte(req.ConfigValue.ValueString()), &v); err != nil {
		resp.Diagnostics.AddAttributeError(req.Path, "Invalid JSON", "the value is not valid JSON; build it with jsonencode()")
		return
	}
	if _, ok := v.(map[string]any); !ok {
		resp.Diagnostics.AddAttributeError(req.Path, "Invalid JSON object", "the value must be a JSON object; build it with jsonencode()")
		return
	}
	if j.rejectSecrets {
		if name, found := inlineCredentialKey(v); found {
			resp.Diagnostics.AddAttributeError(req.Path, "Inline credential refused", "the JSON names the field "+strconv.Quote(name)+": a credential is referenced by credential_id, never written inline")
		}
	}
}

// inlineCredentialKey finds a key that names a credential value at any depth.
func inlineCredentialKey(v any) (string, bool) {
	switch x := v.(type) {
	case map[string]any:
		for k, child := range x {
			lower := strings.ToLower(k)
			if lower != "credential_id" {
				for _, bad := range []string{"api_key", "apikey", "password", "secret", "authorization", "private_key", "access_token", "bearer"} {
					if strings.Contains(lower, bad) {
						return k, true
					}
				}
			}
			if name, found := inlineCredentialKey(child); found {
				return name, true
			}
		}
	case []any:
		for _, child := range x {
			if name, found := inlineCredentialKey(child); found {
				return name, true
			}
		}
	}
	return "", false
}

// Schema builds the Terraform schema of a spec.
func Schema(s *Spec) schema.Schema {
	attrs := map[string]schema.Attribute{}
	for _, a := range s.AllAttrs() {
		attrs[a.Name] = buildAttr(a)
	}
	return schema.Schema{Description: s.Description, Attributes: attrs}
}

func flags(a Attr) (required, optional, computed bool) {
	required = a.Required
	computed = a.ReadOnly || (!a.Required && !a.WriteOnly)
	optional = !a.Required && !a.ReadOnly
	return
}

func replaceOnChange(a Attr) bool { return !a.Mutable && !a.ReadOnly }

func keepKnown(a Attr) bool {
	required, _, computed := flags(a)
	return !required && computed && (!a.ReadOnly || a.Stable)
}

func buildAttr(a Attr) schema.Attribute {
	required, optional, computed := flags(a)
	switch a.Kind {
	case KindBool:
		at := schema.BoolAttribute{Description: a.Description, Required: required, Optional: optional, Computed: computed, Sensitive: a.Sensitive}
		if keepKnown(a) {
			at.PlanModifiers = append(at.PlanModifiers, boolplanmodifier.UseStateForUnknown())
		}
		if replaceOnChange(a) {
			at.PlanModifiers = append(at.PlanModifiers, boolplanmodifier.RequiresReplace())
		}
		return at
	case KindInt64:
		at := schema.Int64Attribute{Description: a.Description, Required: required, Optional: optional, Computed: computed, Sensitive: a.Sensitive}
		if keepKnown(a) {
			at.PlanModifiers = append(at.PlanModifiers, int64planmodifier.UseStateForUnknown())
		}
		if replaceOnChange(a) {
			at.PlanModifiers = append(at.PlanModifiers, int64planmodifier.RequiresReplace())
		}
		return at
	case KindList:
		at := schema.ListAttribute{ElementType: types.StringType, Description: a.Description, Required: required, Optional: optional, Computed: computed, Sensitive: a.Sensitive}
		if computed && !a.ReadOnly && !a.NullableList {
			at.Default = listdefault.StaticValue(types.ListValueMust(types.StringType, []attr.Value{}))
		} else if keepKnown(a) {
			at.PlanModifiers = append(at.PlanModifiers, listplanmodifier.UseStateForUnknown())
		}
		if replaceOnChange(a) {
			at.PlanModifiers = append(at.PlanModifiers, listplanmodifier.RequiresReplace())
		}
		return at
	default:
		at := schema.StringAttribute{Description: a.Description, Required: required, Optional: optional, Computed: computed, Sensitive: a.Sensitive}
		if keepKnown(a) {
			at.PlanModifiers = append(at.PlanModifiers, stringplanmodifier.UseStateForUnknown())
		}
		if replaceOnChange(a) {
			at.PlanModifiers = append(at.PlanModifiers, stringplanmodifier.RequiresReplace())
		}
		if a.Kind == KindJSON {
			at.Validators = []validator.String{jsonObject{rejectSecrets: a.RejectSecrets}}
		}
		return at
	}
}

// ---- values <-> Terraform ----

type getter interface {
	GetAttribute(context.Context, path.Path, any) diag.Diagnostics
}

type setter interface {
	SetAttribute(context.Context, path.Path, any) diag.Diagnostics
}

func load(ctx context.Context, g getter, s *Spec) (Values, diag.Diagnostics) {
	var diags diag.Diagnostics
	out := Values{}
	for _, a := range s.AllAttrs() {
		p := path.Root(a.Name)
		switch a.Kind {
		case KindBool:
			var v types.Bool
			diags.Append(g.GetAttribute(ctx, p, &v)...)
			out[a.Name] = Val{Null: v.IsNull(), Unknown: v.IsUnknown(), B: v.ValueBool()}
		case KindInt64:
			var v types.Int64
			diags.Append(g.GetAttribute(ctx, p, &v)...)
			out[a.Name] = Val{Null: v.IsNull(), Unknown: v.IsUnknown(), I: v.ValueInt64()}
		case KindList:
			var v types.List
			diags.Append(g.GetAttribute(ctx, p, &v)...)
			val := Val{Null: v.IsNull(), Unknown: v.IsUnknown()}
			if !val.Null && !val.Unknown {
				diags.Append(v.ElementsAs(ctx, &val.L, false)...)
			}
			out[a.Name] = val
		default:
			var v types.String
			diags.Append(g.GetAttribute(ctx, p, &v)...)
			out[a.Name] = Val{Null: v.IsNull(), Unknown: v.IsUnknown(), S: v.ValueString()}
		}
	}
	return out, diags
}

// AttrValue converts a value into the Terraform value of its attribute.
func AttrValue(ctx context.Context, a Attr, v Val) (attr.Value, diag.Diagnostics) {
	switch a.Kind {
	case KindBool:
		switch {
		case v.Unknown:
			return types.BoolUnknown(), nil
		case v.Null:
			return types.BoolNull(), nil
		}
		return types.BoolValue(v.B), nil
	case KindInt64:
		switch {
		case v.Unknown:
			return types.Int64Unknown(), nil
		case v.Null:
			return types.Int64Null(), nil
		}
		return types.Int64Value(v.I), nil
	case KindList:
		switch {
		case v.Unknown:
			return types.ListUnknown(types.StringType), nil
		case v.Null:
			return types.ListNull(types.StringType), nil
		}
		items := v.L
		if items == nil {
			items = []string{}
		}
		return types.ListValueFrom(ctx, types.StringType, items)
	default:
		switch {
		case v.Unknown:
			return types.StringUnknown(), nil
		case v.Null:
			return types.StringNull(), nil
		}
		return types.StringValue(v.S), nil
	}
}

func store(ctx context.Context, st setter, s *Spec, vals Values) diag.Diagnostics {
	var diags diag.Diagnostics
	for _, a := range s.AllAttrs() {
		v, ok := vals[a.Name]
		if !ok {
			v = Val{Null: true}
		}
		av, d := AttrValue(ctx, a, v)
		diags.Append(d...)
		if d.HasError() {
			continue
		}
		diags.Append(st.SetAttribute(ctx, path.Root(a.Name), av)...)
	}
	return diags
}

func cloneVals(v Values) Values {
	out := make(Values, len(v))
	for k, x := range v {
		out[k] = x
	}
	return out
}

func nullUnknown(v Values) Values {
	out := cloneVals(v)
	for k, x := range out {
		if x.Unknown {
			out[k] = Val{Null: true}
		}
	}
	return out
}

// ---- wire <-> values ----

func valToJSON(a Attr, v Val) (any, error) {
	switch a.Kind {
	case KindBool:
		return v.B, nil
	case KindInt64:
		return v.I, nil
	case KindList:
		if v.L == nil {
			return []string{}, nil
		}
		return v.L, nil
	case KindJSON:
		var out any
		dec := json.NewDecoder(strings.NewReader(v.S))
		dec.UseNumber()
		if err := dec.Decode(&out); err != nil {
			return nil, fmt.Errorf("attribute %q is not valid JSON", a.Name)
		}
		return out, nil
	default:
		return v.S, nil
	}
}

func setPath(body map[string]any, wire string, value any) {
	parts := strings.Split(wire, ".")
	cur := body
	for _, p := range parts[:len(parts)-1] {
		next, ok := cur[p].(map[string]any)
		if !ok {
			next = map[string]any{}
			cur[p] = next
		}
		cur = next
	}
	cur[parts[len(parts)-1]] = value
}

func getPath(view map[string]any, p string) (any, bool) {
	var cur any = view
	for _, part := range strings.Split(p, ".") {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil, false
		}
		cur, ok = m[part]
		if !ok {
			return nil, false
		}
	}
	return cur, true
}

func fromJSON(a Attr, raw any) (Val, error) {
	if raw == nil {
		return Val{Null: true}, nil
	}
	switch a.Kind {
	case KindBool:
		if b, ok := raw.(bool); ok {
			return Val{B: b}, nil
		}
	case KindInt64:
		if n, ok := raw.(json.Number); ok {
			if i, err := n.Int64(); err == nil {
				return Val{I: i}, nil
			}
		}
	case KindList:
		if list, ok := raw.([]any); ok {
			out := make([]string, 0, len(list))
			for _, item := range list {
				s, ok := item.(string)
				if !ok {
					return Val{}, fmt.Errorf("attribute %q holds a list item that is not a string", a.Name)
				}
				out = append(out, s)
			}
			return Val{L: out}, nil
		}
	case KindJSON:
		b, err := json.Marshal(raw)
		if err != nil {
			return Val{}, err
		}
		return Val{S: string(b)}, nil
	default:
		if s, ok := raw.(string); ok {
			return Val{S: s}, nil
		}
	}
	return Val{}, fmt.Errorf("attribute %q has an unexpected type in the gateway's answer", a.Name)
}

// ApplyView copies a gateway view into vals. Write-only attributes and, once set, JSON attributes
// are left as they are; an attribute the view does not carry keeps its value (or becomes null when
// it was still unknown).
func ApplyView(s *Spec, vals Values, view map[string]any) error {
	for _, a := range s.Attrs {
		if a.WriteOnly {
			continue
		}
		cur := vals[a.Name]
		var v Val
		var present bool
		if a.Derive != nil {
			v, present = a.Derive(view)
		} else if raw, ok := getPath(view, a.viewPath()); ok {
			parsed, err := fromJSON(a, raw)
			if err != nil {
				return err
			}
			v, present = parsed, true
		}
		switch {
		case !present:
			if cur.Unknown {
				vals[a.Name] = Val{Null: true}
			}
		case a.Kind == KindJSON && !cur.Null && !cur.Unknown:
		default:
			vals[a.Name] = v
		}
	}
	return nil
}

func (r *generic) createBody(plan Values) (map[string]any, error) {
	if r.spec.BodyAttr != "" {
		return r.bodyAttr(plan)
	}
	body := map[string]any{}
	for _, a := range r.spec.Attrs {
		v := plan[a.Name]
		if a.ReadOnly || a.NoBody || a.NoCreate || v.Null || v.Unknown {
			continue
		}
		j, err := valToJSON(a, v)
		if err != nil {
			return nil, err
		}
		setPath(body, a.wire(), j)
	}
	return body, nil
}

func (r *generic) bodyAttr(plan Values) (map[string]any, error) {
	a, _ := r.spec.Attr(r.spec.BodyAttr)
	j, err := valToJSON(a, plan[a.Name])
	if err != nil {
		return nil, err
	}
	obj, ok := j.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("attribute %q must be a JSON object", a.Name)
	}
	return obj, nil
}

func (r *generic) updateBody(plan, state Values) (map[string]any, error) {
	if r.spec.BodyAttr != "" {
		return r.bodyAttr(plan)
	}
	body := map[string]any{}
	for _, a := range r.spec.Attrs {
		v := plan[a.Name]
		if !a.Mutable || a.NoBody || a.ReadOnly || v.Null || v.Unknown {
			continue
		}
		if r.spec.Update == UpdatePatch && v.equal(state[a.Name]) {
			continue
		}
		j, err := valToJSON(a, v)
		if err != nil {
			return nil, err
		}
		setPath(body, a.wire(), j)
	}
	return body, nil
}

// ---- paths ----

func (r *generic) collection(v Values) (string, error) {
	if r.spec.Collection != nil {
		return r.spec.Collection(v)
	}
	return r.spec.Path, nil
}

func (r *generic) itemPath(v Values) (string, error) {
	if r.spec.Singleton {
		if r.spec.Collection != nil {
			return r.spec.Collection(v)
		}
		return r.spec.Path, nil
	}
	coll, err := r.collection(v)
	if err != nil {
		return "", err
	}
	return coll + "/" + url.PathEscape(v["id"].S), nil
}

func (r *generic) query(v Values) url.Values {
	q := url.Values{}
	for _, name := range r.spec.QueryAttrs {
		a, _ := r.spec.Attr(name)
		if x := v[name]; !x.Null && !x.Unknown && x.S != "" {
			q.Set(a.wire(), x.S)
		}
	}
	return q
}

func apiDiag(d *diag.Diagnostics, summary string, err error) {
	switch client.Code(err) {
	case "version_conflict":
		d.AddError(summary, "version_conflict: the resource changed at the gateway after Terraform read it; run the plan again and re-apply")
	case "precondition_required":
		d.AddError(summary, "precondition_required: the update carried no version; refresh the state and re-apply")
	default:
		d.AddError(summary, err.Error())
	}
}

// ---- reading ----

// fetch reads the view of the resource; found is false when it is gone.
func (r *generic) fetch(ctx context.Context, v Values) (view map[string]any, version int64, hasVersion bool, found bool, err error) {
	if r.spec.ListRead {
		coll, err := r.collection(v)
		if err != nil {
			return nil, 0, false, false, err
		}
		field := "id"
		if r.spec.IDAttr != "" {
			a, _ := r.spec.Attr(r.spec.IDAttr)
			field = a.wire()
		}
		items, err := r.c.ListAll(ctx, coll, r.query(v))
		if err != nil {
			return nil, 0, false, false, err
		}
		for _, item := range items {
			if id, _ := item[field].(string); id == v["id"].S {
				ver, ok := (&client.Response{Body: item}).Version()
				return item, ver, ok, true, nil
			}
		}
		return nil, 0, false, false, nil
	}
	p, err := r.itemPath(v)
	if r.spec.ReadPath != nil {
		p, err = r.spec.ReadPath(v)
	}
	if err != nil {
		return nil, 0, false, false, err
	}
	res, err := r.c.Do(ctx, http.MethodGet, p, client.Opts{Query: r.query(v)})
	if err != nil {
		if client.IsNotFound(err) {
			return nil, 0, false, false, nil
		}
		return nil, 0, false, false, err
	}
	ver, ok := res.Version()
	return res.Body, ver, ok, true, nil
}

// refresh re-reads the resource into vals; found is false when it is gone.
func (r *generic) refresh(ctx context.Context, vals Values) (Values, bool, error) {
	view, ver, hasVersion, found, err := r.fetch(ctx, vals)
	if err != nil || !found {
		return vals, false, err
	}
	if r.spec.Gone != nil && r.spec.Gone(view) {
		return vals, false, nil
	}
	out := cloneVals(vals)
	if hasVersion {
		out["version"] = Val{I: ver}
	}
	if err := ApplyView(r.spec, out, view); err != nil {
		return vals, true, err
	}
	return out, true, nil
}

func (r *generic) Read(ctx context.Context, req resource.ReadRequest, resp *resource.ReadResponse) {
	state, d := load(ctx, req.State, r.spec)
	resp.Diagnostics.Append(d...)
	if resp.Diagnostics.HasError() {
		return
	}
	next, found, err := r.refresh(ctx, state)
	if err != nil {
		apiDiag(&resp.Diagnostics, "Reading litellm_"+r.spec.TypeName+" failed", err)
		return
	}
	if !found {
		resp.State.RemoveResource(ctx)
		return
	}
	resp.Diagnostics.Append(store(ctx, &resp.State, r.spec, nullUnknown(next))...)
}

// ---- create ----

func (r *generic) Create(ctx context.Context, req resource.CreateRequest, resp *resource.CreateResponse) {
	plan, d := load(ctx, req.Plan, r.spec)
	resp.Diagnostics.Append(d...)
	if resp.Diagnostics.HasError() {
		return
	}
	vals, d := r.create(ctx, plan)
	resp.Diagnostics.Append(d...)
	if vals != nil {
		resp.Diagnostics.Append(store(ctx, &resp.State, r.spec, vals)...)
	}
}

func (r *generic) create(ctx context.Context, plan Values) (Values, diag.Diagnostics) {
	var diags diag.Diagnostics
	summary := "Creating litellm_" + r.spec.TypeName + " failed"
	if r.spec.Singleton {
		return r.createSingleton(ctx, plan)
	}
	coll, err := r.collection(plan)
	if err != nil {
		diags.AddError(summary, err.Error())
		return nil, diags
	}
	body, err := r.createBody(plan)
	if err != nil {
		diags.AddError(summary, err.Error())
		return nil, diags
	}
	key, err := client.NewIdempotencyKey(r.spec.TypeName, body)
	if err != nil {
		diags.AddError(summary, err.Error())
		return nil, diags
	}
	vals := cloneVals(plan)
	res, err := r.c.Do(ctx, http.MethodPost, coll, client.Opts{Body: body, IdempotencyKey: key})
	var id string
	secret, hasSecret := "", false
	switch {
	case err == nil:
		if r.spec.IDAttr != "" {
			id = plan[r.spec.IDAttr].S
		} else if raw, ok := getPath(res.Body, r.spec.idPath()); ok {
			id, _ = raw.(string)
		}
		secret, hasSecret = res.Body["secret"].(string)
	case r.spec.SecretAttr != "" && client.Code(err) == "secret_already_issued":
		// An earlier attempt of this call created the key and its answer was lost: adopt it, the
		// secret is not shown again.
		var apiErr *client.APIError
		if errors.As(err, &apiErr) {
			id, _ = apiErr.Details["key_id"].(string)
		}
		diags.AddWarning(summary+" (adopted)", "the key was created by an earlier attempt of this apply; its secret is not shown again, so the secret attribute is empty. Rotate the key to obtain a new secret.")
	default:
		apiDiag(&diags, summary, err)
		return nil, diags
	}
	if id == "" {
		diags.AddError(summary, "the gateway's answer carries no id")
		return nil, diags
	}
	vals["id"] = str(id)
	if r.spec.SecretAttr != "" {
		if hasSecret {
			vals[r.spec.SecretAttr] = str(secret)
		} else {
			vals[r.spec.SecretAttr] = Val{Null: true}
		}
	}
	// The resource exists now: whatever fails below, its id must reach the state.
	provisional := nullUnknown(vals)
	next, found, err := r.refresh(ctx, vals)
	if err != nil || !found {
		if err == nil {
			err = fmt.Errorf("the resource was created but cannot be read back")
		}
		apiDiag(&diags, summary, err)
		return r.withoutFollowUp(provisional, plan), diags
	}
	vals = next
	if r.hasConfiguredFollowUp(plan) {
		// What the gateway holds is judged from its own answer only: a field it does not echo is
		// not applied, whatever the plan says.
		held, _, err := r.viewOnly(ctx, vals)
		if err != nil {
			apiDiag(&diags, summary, err)
			return r.withoutFollowUp(provisional, plan), diags
		}
		updated, d := r.update(ctx, plan, held)
		diags.Append(d...)
		if updated == nil {
			return r.withoutFollowUp(provisional, plan), diags
		}
		vals = updated
		after, _, err := r.viewOnly(ctx, vals)
		if err != nil {
			apiDiag(&diags, summary, err)
			return r.withoutFollowUp(provisional, plan), diags
		}
		if missing := r.unreflected(plan, after); len(missing) > 0 {
			diags.AddError(summary, "the gateway created the resource but does not reflect "+strings.Join(missing, ", ")+" after the follow-up update; the resource is kept in the state tainted without those settings")
			return withoutAttrs(provisional, missing), diags
		}
	}
	if t := r.spec.Toggle; t != nil && plan[t.Attr].B && !plan[t.Attr].Null && !plan[t.Attr].Unknown {
		held, _, err := r.viewOnly(ctx, vals)
		if err != nil {
			apiDiag(&diags, summary, err)
			return nullUnknown(vals), diags
		}
		if held[t.Attr].Null || !held[t.Attr].B {
			if err := r.toggle(ctx, vals, true); err != nil {
				apiDiag(&diags, summary, err)
				return nullUnknown(vals), diags
			}
			vals[t.Attr] = Val{B: true}
		}
	}
	return nullUnknown(vals), diags
}

func (r *generic) toggle(ctx context.Context, vals Values, on bool) error {
	p, err := r.itemPath(vals)
	if err != nil {
		return err
	}
	suffix := r.spec.Toggle.OffSuffix
	if on {
		suffix = r.spec.Toggle.OnSuffix
	}
	_, err = r.c.Do(ctx, http.MethodPost, p+suffix, client.Opts{})
	return err
}

func (r *generic) createSingleton(ctx context.Context, plan Values) (Values, diag.Diagnostics) {
	var diags diag.Diagnostics
	path, err := r.itemPath(plan)
	if err != nil {
		diags.AddError("Creating litellm_"+r.spec.TypeName+" failed", err.Error())
		return nil, diags
	}
	cur, err := r.c.Do(ctx, http.MethodGet, path, client.Opts{})
	if err != nil {
		apiDiag(&diags, "Creating litellm_"+r.spec.TypeName+" failed", err)
		return nil, diags
	}
	state := cloneVals(plan)
	state["id"] = str(strings.TrimPrefix(r.spec.Path, "/"))
	if r.spec.IDAttr != "" {
		state["id"] = str(plan[r.spec.IDAttr].S)
	}
	if v, ok := cur.Version(); ok {
		state["version"] = Val{I: v}
	}
	return r.update(ctx, plan, state)
}

// viewOnly reads the resource into values built from the gateway's answer alone: only the id and the
// attributes that select a route are carried over, every other attribute the view does not carry is
// null.
func (r *generic) viewOnly(ctx context.Context, vals Values) (Values, bool, error) {
	base := Values{}
	for _, a := range r.spec.AllAttrs() {
		base[a.Name] = Val{Null: true}
	}
	for name, v := range vals {
		a, _ := r.spec.Attr(name)
		if name == "id" || a.NoBody || contains(r.spec.QueryAttrs, name) {
			base[name] = v
		}
	}
	return r.refresh(ctx, base)
}

func contains(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

// hasConfiguredFollowUp reports whether a mutable attribute outside the create body is configured:
// it is then always sent in a follow-up update.
func (r *generic) hasConfiguredFollowUp(plan Values) bool {
	for _, a := range r.spec.Attrs {
		if a.NoCreate && a.Mutable && !a.NoBody && !plan[a.Name].Null && !plan[a.Name].Unknown {
			return true
		}
	}
	return false
}

// unreflected names the configured follow-up attributes the gateway's own view does not hold with the
// configured value. Write-only attributes are never in a view and cannot be checked; a JSON
// attribute must be present (its text can differ).
func (r *generic) unreflected(plan, held Values) []string {
	var out []string
	for _, a := range r.spec.Attrs {
		want := plan[a.Name]
		if !a.NoCreate || !a.Mutable || a.NoBody || a.WriteOnly || want.Null || want.Unknown {
			continue
		}
		got := held[a.Name]
		switch {
		case got.Null || got.Unknown:
			out = append(out, a.Name)
		case a.Kind != KindJSON && !got.equal(want):
			out = append(out, a.Name)
		}
	}
	return out
}

// withoutFollowUp is vals without the configured follow-up attributes: until the gateway has shown them,
// the state must not claim them.
func (r *generic) withoutFollowUp(vals, plan Values) Values {
	var names []string
	for _, a := range r.spec.Attrs {
		if a.NoCreate && a.Mutable && !a.NoBody && !plan[a.Name].Null && !plan[a.Name].Unknown {
			names = append(names, a.Name)
		}
	}
	return withoutAttrs(vals, names)
}

// withoutAttrs is vals with the named attributes null.
func withoutAttrs(vals Values, names []string) Values {
	out := cloneVals(vals)
	for _, n := range names {
		out[n] = Val{Null: true}
	}
	return out
}

// ---- update ----

func (r *generic) Update(ctx context.Context, req resource.UpdateRequest, resp *resource.UpdateResponse) {
	plan, d := load(ctx, req.Plan, r.spec)
	resp.Diagnostics.Append(d...)
	state, d := load(ctx, req.State, r.spec)
	resp.Diagnostics.Append(d...)
	if resp.Diagnostics.HasError() {
		return
	}
	vals, d := r.update(ctx, plan, state)
	resp.Diagnostics.Append(d...)
	if vals != nil {
		resp.Diagnostics.Append(store(ctx, &resp.State, r.spec, vals)...)
	}
}

func (r *generic) update(ctx context.Context, plan, state Values) (Values, diag.Diagnostics) {
	var diags diag.Diagnostics
	summary := "Updating litellm_" + r.spec.TypeName + " failed"
	vals := cloneVals(plan)
	vals["id"] = state["id"]
	for _, a := range r.spec.AllAttrs() {
		if (a.ReadOnly && a.Stable) || (a.WriteOnly && vals[a.Name].Unknown) {
			vals[a.Name] = state[a.Name]
		}
	}
	body, err := r.updateBody(plan, state)
	if err != nil {
		diags.AddError(summary, err.Error())
		return nil, diags
	}
	if r.spec.Update != UpdateNone && (len(body) > 0 || r.spec.Update == UpdatePut) {
		p, err := r.itemPath(vals)
		if err != nil {
			diags.AddError(summary, err.Error())
			return nil, diags
		}
		method := http.MethodPatch
		if r.spec.Update == UpdatePut {
			method = http.MethodPut
		}
		opts := client.Opts{Query: r.query(vals), Body: body}
		if !r.spec.NoIfMatch && !state["version"].Null && !state["version"].Unknown {
			opts.IfMatch = client.QuoteVersion(state["version"].I)
		}
		if _, err := r.c.Do(ctx, method, p, opts); err != nil {
			apiDiag(&diags, summary, err)
			return nil, diags
		}
	}
	if t := r.spec.Toggle; t != nil && !plan[t.Attr].Null && !plan[t.Attr].Unknown && plan[t.Attr].B != state[t.Attr].B {
		if err := r.toggle(ctx, vals, plan[t.Attr].B); err != nil {
			apiDiag(&diags, summary, err)
			return nil, diags
		}
	}
	next, found, err := r.refresh(ctx, vals)
	if err != nil || !found {
		if err == nil {
			err = fmt.Errorf("the resource was updated but cannot be read back")
		}
		apiDiag(&diags, summary, err)
		return nil, diags
	}
	return nullUnknown(next), diags
}

// ---- delete and import ----

func (r *generic) Delete(ctx context.Context, req resource.DeleteRequest, resp *resource.DeleteResponse) {
	state, d := load(ctx, req.State, r.spec)
	resp.Diagnostics.Append(d...)
	if resp.Diagnostics.HasError() {
		return
	}
	if r.spec.Singleton {
		resp.Diagnostics.AddWarning("Setting kept", "litellm_"+r.spec.TypeName+" is a setting the gateway keeps for ever; destroying it only removes it from the state and leaves its last value.")
		return
	}
	if err := r.remove(ctx, state); err != nil {
		apiDiag(&resp.Diagnostics, "Deleting litellm_"+r.spec.TypeName+" failed", err)
	}
}

// remove deletes the resource at the gateway (a key is revoked); an already missing one is done.
func (r *generic) remove(ctx context.Context, state Values) error {
	p, err := r.itemPath(state)
	if err != nil {
		return err
	}
	method := http.MethodDelete
	if r.spec.DeleteVia != "" {
		method, p = http.MethodPost, p+r.spec.DeleteVia
	}
	if _, err := r.c.Do(ctx, method, p, client.Opts{Query: r.query(state)}); err != nil && !client.IsNotFound(err) {
		return err
	}
	return nil
}

func (r *generic) ImportState(ctx context.Context, req resource.ImportStateRequest, resp *resource.ImportStateResponse) {
	if r.spec.ImportParse == nil {
		resource.ImportStatePassthroughID(ctx, path.Root("id"), req, resp)
		return
	}
	parts, err := r.spec.ImportParse(req.ID)
	if err != nil {
		resp.Diagnostics.AddError("Invalid import id", err.Error())
		return
	}
	for name, value := range parts {
		resp.Diagnostics.Append(resp.State.SetAttribute(ctx, path.Root(name), value)...)
	}
}
