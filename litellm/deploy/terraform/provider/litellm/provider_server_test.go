package litellm

import (
	"context"
	"encoding/json"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/go-cty/cty/msgpack"
	"github.com/hashicorp/terraform-plugin-go/tfprotov5"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
)

func nullObject(ty cty.Type, set map[string]cty.Value) cty.Value {
	vals := map[string]cty.Value{}
	for name, attrType := range ty.AttributeTypes() {
		vals[name] = cty.NullVal(attrType)
	}
	maps.Copy(vals, set)
	return cty.ObjectVal(vals)
}

func dynamicValue(t *testing.T, val cty.Value) *tfprotov5.DynamicValue {
	t.Helper()
	encoded, err := msgpack.Marshal(val, val.Type())
	if err != nil {
		t.Fatalf("encode failed: %v", err)
	}
	return &tfprotov5.DynamicValue{MsgPack: encoded}
}

func decodeDynamicValue(t *testing.T, val *tfprotov5.DynamicValue, ty cty.Type) cty.Value {
	t.Helper()
	decoded, err := msgpack.Unmarshal(val.MsgPack, ty)
	if err != nil {
		t.Fatalf("decode failed: %v", err)
	}
	return decoded
}

func failOnDiagnostics(t *testing.T, step string, err error, diags []*tfprotov5.Diagnostic) {
	t.Helper()
	if err != nil {
		t.Fatalf("%s failed: %v", step, err)
	}
	for _, d := range diags {
		if d.Severity == tfprotov5.DiagnosticSeverityError {
			t.Fatalf("%s failed: %s %s", step, d.Summary, d.Detail)
		}
	}
}

func configuredProviderServer(t *testing.T, apiBase string) tfprotov5.ProviderServer {
	t.Helper()
	server := ProviderServer()
	config := nullObject(schema.InternalMap(Provider().Schema).CoreConfigSchema().ImpliedType(), map[string]cty.Value{
		"api_base": cty.StringVal(apiBase),
		"api_key":  cty.StringVal("<API_KEY>"),
	})
	resp, err := server.ConfigureProvider(context.Background(), &tfprotov5.ConfigureProviderRequest{Config: dynamicValue(t, config)})
	failOnDiagnostics(t, "configure", err, resp.Diagnostics)
	return server
}

func TestModelAccessGroupsWithoutRefreshAfterUpgrade(t *testing.T) {
	groupsType := cty.Set(cty.String)
	omitted, none := cty.NullVal(groupsType), cty.SetValEmpty(cty.String)
	g1, g2 := cty.SetVal([]cty.Value{cty.StringVal("g1")}), cty.SetVal([]cty.Value{cty.StringVal("g2")})
	found := func(groups string) string {
		return `{"data": [{"model_name": "sonnet", "litellm_params": {"model": "anthropic/claude-sonnet-4-5"}, "model_info": {"id": "model-123"` + groups + `}}]}`
	}
	cases := map[string]struct {
		savedGroups string
		status      int
		reply       string
		config      cty.Value
		wantState   cty.Value
		wantPlanned cty.Value
		wantReads   int
		wantPatch   []string
	}{
		"omitted keeps the model's groups":      {status: 200, reply: found(`, "access_groups": ["g1"]`), config: omitted, wantState: g1, wantPlanned: g1, wantReads: 1},
		"omitted on a model without groups":     {status: 200, reply: found(""), config: omitted, wantState: none, wantPlanned: none, wantReads: 1},
		"empty list removes the model's groups": {status: 200, reply: found(`, "access_groups": ["g1"]`), config: none, wantState: g1, wantPlanned: none, wantReads: 1, wantPatch: []string{}},
		"new list replaces the model's groups":  {status: 200, reply: found(`, "access_groups": ["g1"]`), config: g2, wantState: g1, wantPlanned: g2, wantReads: 1, wantPatch: []string{"g2"}},
		"saved null is read again":              {savedGroups: `, "access_groups": null`, status: 200, reply: found(`, "access_groups": ["g1"]`), config: omitted, wantState: g1, wantPlanned: g1, wantReads: 1},
		"saved groups are not read again":       {savedGroups: `, "access_groups": ["g2"]`, status: 200, reply: found(`, "access_groups": ["g1"]`), config: omitted, wantState: g2, wantPlanned: g2},
		"saved empty list is not read again":    {savedGroups: `, "access_groups": []`, status: 200, reply: found(`, "access_groups": ["g1"]`), config: omitted, wantState: none, wantPlanned: none},
		"missing model is planned as unknown":   {status: 200, reply: `{"data": []}`, config: omitted, wantState: omitted, wantPlanned: cty.UnknownVal(groupsType), wantReads: 1},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			reads := 0
			var patched []string
			proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == http.MethodGet && r.URL.Query().Get("litellm_model_id") == "model-123" {
					reads++
					w.WriteHeader(tc.status)
					_, _ = io.WriteString(w, tc.reply)
					return
				}
				if r.Method == http.MethodPatch {
					var body ModelAccessGroupsPatch
					if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
						t.Errorf("bad patch body: %v", err)
					}
					patched = body.ModelInfo.AccessGroups
				}
				_, _ = io.WriteString(w, `{}`)
			}))
			defer proxy.Close()

			ctx := context.Background()
			server := configuredProviderServer(t, proxy.URL)
			modelType := resourceLiteLLMModel().CoreConfigSchema().ImpliedType()
			saved := `{"id": "model-123", "model_name": "sonnet", "custom_llm_provider": "anthropic", "base_model": "claude-sonnet-4-5",
				"tier": "free", "thinking_enabled": false, "thinking_budget_tokens": 1024, "tpm": 1000` + tc.savedGroups + `}`
			upgrade, err := server.UpgradeResourceState(ctx, &tfprotov5.UpgradeResourceStateRequest{TypeName: "litellm_model", RawState: &tfprotov5.RawState{JSON: []byte(saved)}})
			failOnDiagnostics(t, "upgrade", err, upgrade.Diagnostics)
			state := decodeDynamicValue(t, upgrade.UpgradedState, modelType)
			if got := state.GetAttr("access_groups"); !got.RawEquals(tc.wantState) {
				t.Errorf("state access_groups %#v, want %#v", got, tc.wantState)
			}
			if reads != tc.wantReads {
				t.Errorf("read the model %d times, want %d", reads, tc.wantReads)
			}

			config := nullObject(modelType, map[string]cty.Value{
				"model_name":          cty.StringVal("sonnet"),
				"custom_llm_provider": cty.StringVal("anthropic"),
				"base_model":          cty.StringVal("claude-sonnet-4-5"),
				"tpm":                 cty.NumberIntVal(1000),
				"access_groups":       tc.config,
			})
			proposed := state.AsValueMap()
			if !tc.config.IsNull() {
				proposed["access_groups"] = tc.config
			}
			plan, err := server.PlanResourceChange(ctx, &tfprotov5.PlanResourceChangeRequest{
				TypeName:         "litellm_model",
				PriorState:       upgrade.UpgradedState,
				ProposedNewState: dynamicValue(t, cty.ObjectVal(proposed)),
				Config:           dynamicValue(t, config),
			})
			failOnDiagnostics(t, "plan", err, plan.Diagnostics)
			planned := decodeDynamicValue(t, plan.PlannedState, modelType)
			if got := planned.GetAttr("access_groups"); !got.RawEquals(tc.wantPlanned) {
				t.Errorf("planned access_groups %#v, want %#v", got, tc.wantPlanned)
			}
			if tc.wantState.RawEquals(tc.wantPlanned) {
				if !planned.RawEquals(state) {
					t.Errorf("planned an update of an unchanged model: %#v", planned)
				}
			}
			if tc.wantPatch == nil {
				return
			}

			apply, err := server.ApplyResourceChange(ctx, &tfprotov5.ApplyResourceChangeRequest{
				TypeName:       "litellm_model",
				PriorState:     upgrade.UpgradedState,
				PlannedState:   plan.PlannedState,
				PlannedPrivate: plan.PlannedPrivate,
				Config:         dynamicValue(t, config),
			})
			failOnDiagnostics(t, "apply", err, apply.Diagnostics)
			if patched == nil || strings.Join(patched, ",") != strings.Join(tc.wantPatch, ",") {
				t.Errorf("sent access_groups %#v, want %#v", patched, tc.wantPatch)
			}
		})
	}
}

func TestUnreadableModelAccessGroupsStopTheRun(t *testing.T) {
	replies := map[string]struct {
		status int
		reply  string
	}{
		"server error":  {status: 500, reply: `{}`},
		"not permitted": {status: 403, reply: `{"error": {"message": "not allowed"}}`},
		"broken reply":  {status: 200, reply: `{"data": [`},
	}
	for name, tc := range replies {
		t.Run(name, func(t *testing.T) {
			proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.reply)
			}))
			defer proxy.Close()
			ctx := context.Background()
			server := configuredProviderServer(t, proxy.URL)
			modelType := resourceLiteLLMModel().CoreConfigSchema().ImpliedType()
			upgrade, err := server.UpgradeResourceState(ctx, &tfprotov5.UpgradeResourceStateRequest{
				TypeName: "litellm_model",
				RawState: &tfprotov5.RawState{JSON: []byte(`{"id": "model-123", "model_name": "sonnet", "custom_llm_provider": "anthropic", "base_model": "claude-sonnet-4-5"}`)},
			})
			failOnDiagnostics(t, "upgrade of a model that may not be planned, such as one a removed block forgets", err, upgrade.Diagnostics)
			state := decodeDynamicValue(t, upgrade.UpgradedState, modelType)

			config := nullObject(modelType, map[string]cty.Value{
				"model_name":          cty.StringVal("sonnet"),
				"custom_llm_provider": cty.StringVal("anthropic"),
				"base_model":          cty.StringVal("claude-sonnet-4-5"),
			})
			plan, err := server.PlanResourceChange(ctx, &tfprotov5.PlanResourceChangeRequest{
				TypeName:         "litellm_model",
				PriorState:       upgrade.UpgradedState,
				ProposedNewState: dynamicValue(t, state),
				Config:           dynamicValue(t, config),
			})
			if err != nil {
				t.Fatalf("plan returned %v, want an error diagnostic", err)
			}
			if plan.PlannedState != nil {
				t.Errorf("returned a plan Terraform would use without the model's groups")
			}
			failed := false
			for _, d := range plan.Diagnostics {
				if d.Severity == tfprotov5.DiagnosticSeverityError && strings.Contains(d.Detail, "model-123") {
					failed = true
				}
			}
			if !failed {
				t.Errorf("diagnostics %#v, want an error naming the model", plan.Diagnostics)
			}
		})
	}
}

func TestCancelStopsReadingModelAccessGroups(t *testing.T) {
	reading, release := make(chan struct{}), make(chan struct{})
	proxy := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		close(reading)
		<-release
	}))
	defer proxy.Close()
	defer close(release)
	server := configuredProviderServer(t, proxy.URL)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = server.UpgradeResourceState(ctx, &tfprotov5.UpgradeResourceStateRequest{
			TypeName: "litellm_model",
			RawState: &tfprotov5.RawState{JSON: []byte(`{"id": "model-123", "model_name": "sonnet"}`)},
		})
	}()
	<-reading
	cancel()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("the read kept running after the cancel")
	}
}
