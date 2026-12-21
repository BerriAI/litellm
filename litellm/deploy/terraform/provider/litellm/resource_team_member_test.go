package litellm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/go-cty/cty/convert"
	"github.com/hashicorp/go-cty/cty/msgpack"
	"github.com/hashicorp/terraform-plugin-go/tfprotov5"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

func TestTeamMemberUpdateSendsRole(t *testing.T) {
	var captured map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &captured)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "test-key", true)
	d := schema.TestResourceDataRaw(t, resourceLiteLLMTeamMember().Schema, map[string]interface{}{
		"team_id":    "team-1",
		"user_id":    "user-1",
		"user_email": "user@example.com",
		"role":       "user",
	})
	d.SetId("team-1:user-1")

	if err := resourceLiteLLMTeamMemberUpdate(d, client); err != nil {
		t.Fatalf("update failed: %v", err)
	}

	role, ok := captured["role"]
	if !ok {
		t.Fatalf("update payload missing role field: %v", captured)
	}
	if role != "user" {
		t.Fatalf("update payload sent role %v, want user", role)
	}
}

func newTeamMemberDeleteServer(t *testing.T, status int, body string) (*httptest.Server, *[]map[string]interface{}) {
	t.Helper()
	var calls []map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/team/member_delete" {
			t.Errorf("unexpected request path: %s", r.URL.Path)
		}
		raw, _ := io.ReadAll(r.Body)
		var payload map[string]interface{}
		json.Unmarshal(raw, &payload)
		calls = append(calls, payload)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv, &calls
}

var teamMemberDeleteCases = []struct {
	name    string
	status  int
	body    string
	wantErr bool
}{
	{"removed", http.StatusOK, `{}`, false},
	{"already removed from team", http.StatusBadRequest, `{"detail":{"error":"User not found in team"}}`, false},
	{"route not found", http.StatusNotFound, `{"detail":"Not Found"}`, true},
	{"team missing", http.StatusBadRequest, `{"detail":{"error":"Team id=team-1 does not exist in db"}}`, true},
	{"team missing with the phrase in its id", http.StatusBadRequest, `{"detail":{"error":"Team id=User not found in team does not exist in db"}}`, true},
	{"non-JSON bad request", http.StatusBadRequest, `<html>Bad Request</html>`, true},
	{"forbidden", http.StatusForbidden, `{"detail":{"error":"Call not allowed"}}`, true},
	{"server error", http.StatusInternalServerError, `{"detail":{"error":"boom"}}`, true},
}

func TestTeamMemberDeleteTreatsAlreadyRemovedMemberAsDeleted(t *testing.T) {
	for _, tc := range teamMemberDeleteCases {
		t.Run(tc.name, func(t *testing.T) {
			srv, calls := newTeamMemberDeleteServer(t, tc.status, tc.body)
			d := schema.TestResourceDataRaw(t, resourceLiteLLMTeamMember().Schema, map[string]interface{}{
				"team_id":    "team-1",
				"user_id":    "user-1",
				"user_email": "user@example.com",
				"role":       "user",
			})
			d.SetId("team-1:user-1")

			err := resourceLiteLLMTeamMemberDelete(d, NewClient(srv.URL, "test-key", true))

			if len(*calls) != 1 || (*calls)[0]["user_id"] != "user-1" || (*calls)[0]["team_id"] != "team-1" {
				t.Fatalf("member_delete calls = %v, want one for team-1/user-1", *calls)
			}
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected an error for %d %s", tc.status, tc.body)
				}
				if d.Id() == "" {
					t.Fatalf("failed delete must keep the resource in state")
				}
				return
			}
			if err != nil {
				t.Fatalf("delete failed: %v", err)
			}
			if d.Id() != "" {
				t.Fatalf("expected ID cleared, got %q", d.Id())
			}
		})
	}
}

func TestTeamMemberAddDeleteTreatsAlreadyRemovedMembersAsDeleted(t *testing.T) {
	for _, tc := range teamMemberDeleteCases {
		t.Run(tc.name, func(t *testing.T) {
			srv, calls := newTeamMemberDeleteServer(t, tc.status, tc.body)
			d := schema.TestResourceDataRaw(t, resourceLiteLLMTeamMemberAdd().Schema, map[string]interface{}{
				"team_id": "team-1",
				"member": []interface{}{
					map[string]interface{}{"user_id": "user-1", "role": "user"},
					map[string]interface{}{"user_id": "user-2", "role": "user"},
				},
			})
			d.SetId("team-1")

			err := resourceLiteLLMTeamMemberAddDelete(d, NewClient(srv.URL, "test-key", true))

			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected an error for %d %s", tc.status, tc.body)
				}
				if d.Id() == "" {
					t.Fatalf("failed delete must keep the resource in state")
				}
				return
			}
			if err != nil {
				t.Fatalf("delete failed: %v", err)
			}
			if len(*calls) != 2 {
				t.Fatalf("expected a member_delete call per member, got %v", *calls)
			}
			if d.Id() != "" {
				t.Fatalf("expected ID cleared, got %q", d.Id())
			}
		})
	}
}

func TestTeamMemberDeleteRejectsIncompleteResponse(t *testing.T) {
	body := io.MultiReader(strings.NewReader(`{"detail":{"error":"User not found in team"}}`), iotest.ErrReader(io.ErrUnexpectedEOF))
	resp := &http.Response{StatusCode: http.StatusBadRequest, Body: io.NopCloser(body)}
	if err := handleTeamMemberDeleteResponse(resp); err == nil {
		t.Fatal("an incomplete response must leave the delete retryable")
	}
}

func newTeamMemberBudgetServer(t *testing.T, alreadyMember, denyUpdate bool) (*httptest.Server, map[string]interface{}) {
	t.Helper()
	isMember := alreadyMember
	budgets := map[string]interface{}{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]interface{}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Errorf("decoding %s payload: %v", r.URL.Path, err)
		}
		budget, hasBudget := payload["max_budget_in_team"]
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/team/member_add":
			if isMember {
				w.Write([]byte(`{"updated_team_memberships":[]}`))
				return
			}
			isMember = true
			if hasBudget {
				budgets["user-1"] = budget
			}
			w.Write([]byte(`{"updated_team_memberships":[{"user_id":"user-1","team_id":"team-1"}]}`))
		case "/team/member_update":
			if denyUpdate {
				w.WriteHeader(http.StatusForbidden)
				w.Write([]byte(`{"detail":"Virtual key is not allowed to call this route"}`))
				return
			}
			if hasBudget {
				budgets[payload["user_id"].(string)] = budget
			}
			w.Write([]byte(`{}`))
		default:
			t.Errorf("unexpected request path: %s", r.URL.Path)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, budgets
}

func teamMemberCreateData(t *testing.T, maxBudget *float64) *schema.ResourceData {
	t.Helper()
	res := resourceLiteLLMTeamMember()
	config := map[string]interface{}{"team_id": "team-1", "user_id": "user-1", "user_email": "user@example.com", "role": "user"}
	if maxBudget != nil {
		config["max_budget_in_team"] = strconv.FormatFloat(*maxBudget, 'f', -1, 64)
	}
	diff, err := res.Diff(context.Background(), nil, terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatal(err)
	}
	d, err := schema.InternalMap(res.Schema).Data(nil, diff)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestTeamMemberCreateSetsConfiguredBudget(t *testing.T) {
	two, zero := 2.0, 0.0
	for _, tc := range []struct {
		name          string
		alreadyMember bool
		denyUpdate    bool
		maxBudget     *float64
	}{
		{"new member", false, false, &two},
		{"new member with a key that cannot call member_update", false, true, &two},
		{"already a member", true, false, &two},
		{"explicit zero on an existing member", true, false, &zero},
		{"new member without a budget", false, false, nil},
		{"existing member without a budget", true, false, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, budgets := newTeamMemberBudgetServer(t, tc.alreadyMember, tc.denyUpdate)

			if err := resourceLiteLLMTeamMemberCreate(teamMemberCreateData(t, tc.maxBudget), NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("create failed: %v", err)
			}

			got, set := budgets["user-1"]
			if tc.maxBudget == nil {
				if set {
					t.Fatalf("budget = %v, want none when max_budget_in_team is unset", got)
				}
				return
			}
			if !set || got != *tc.maxBudget {
				t.Fatalf("budget = %v (set=%v), want %v", got, set, *tc.maxBudget)
			}
		})
	}
}

func teamMemberUpdateData(t *testing.T, priorBudget, maxBudget *float64) *schema.ResourceData {
	t.Helper()
	res := resourceLiteLLMTeamMember()
	base := map[string]interface{}{"team_id": "team-1", "user_id": "user-1", "user_email": "user@example.com", "role": "user"}
	prior := schema.TestResourceDataRaw(t, res.Schema, base)
	if priorBudget != nil {
		prior.Set("max_budget_in_team", strconv.FormatFloat(*priorBudget, 'f', -1, 64))
	}
	prior.SetId("team-1:user-1")
	config := map[string]interface{}{"team_id": "team-1", "user_id": "user-1", "user_email": "renamed@example.com", "role": "user"}
	if maxBudget != nil {
		config["max_budget_in_team"] = strconv.FormatFloat(*maxBudget, 'f', -1, 64)
	}
	diff, err := res.Diff(context.Background(), prior.State(), terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatal(err)
	}
	d, err := schema.InternalMap(res.Schema).Data(prior.State(), diff)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestTeamMemberUpdateKeepsUnsetBudgetUnset(t *testing.T) {
	two, five, zero := 2.0, 5.0, 0.0
	for _, tc := range []struct {
		name        string
		priorBudget *float64
		maxBudget   *float64
		want        *float64
	}{
		{"budget never set", nil, nil, nil},
		{"budget unchanged", &two, &two, &two},
		{"budget changed", &two, &five, &five},
		{"budget set to zero", &two, &zero, &zero},
		{"budget removed", &two, nil, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			budgets := map[string]interface{}{}
			if tc.priorBudget != nil {
				budgets["user-1"] = *tc.priorBudget
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var payload map[string]interface{}
				json.NewDecoder(r.Body).Decode(&payload)
				if budget, sent := payload["max_budget_in_team"]; sent {
					if budget == nil {
						delete(budgets, "user-1")
					} else {
						budgets["user-1"] = budget
					}
				}
				w.Header().Set("Content-Type", "application/json")
				w.Write([]byte(`{}`))
			}))
			defer srv.Close()

			if err := resourceLiteLLMTeamMemberUpdate(teamMemberUpdateData(t, tc.priorBudget, tc.maxBudget), NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("update failed: %v", err)
			}

			got, set := budgets["user-1"]
			if tc.want == nil {
				if set {
					t.Fatalf("budget = %v, want none", got)
				}
				return
			}
			if !set || got != *tc.want {
				t.Fatalf("budget = %v (set=%v), want %v", got, set, *tc.want)
			}
		})
	}
}

func planTeamMemberBudget(t *testing.T, priorBudgetJSON string, configBudget cty.Value) (cty.Value, cty.Value) {
	t.Helper()
	ctx := context.Background()
	server := schema.NewGRPCProviderServer(Provider())
	ty := resourceLiteLLMTeamMember().CoreConfigSchema().ImpliedType()
	encode := func(v cty.Value) *tfprotov5.DynamicValue {
		b, err := msgpack.Marshal(v, ty)
		if err != nil {
			t.Fatal(err)
		}
		return &tfprotov5.DynamicValue{MsgPack: b}
	}

	upgraded, err := server.UpgradeResourceState(ctx, &tfprotov5.UpgradeResourceStateRequest{
		TypeName: "litellm_team_member",
		RawState: &tfprotov5.RawState{JSON: []byte(`{"id":"team-1:user-1","team_id":"team-1","user_id":"user-1","user_email":"user@example.com","role":"user","max_budget_in_team":` + priorBudgetJSON + `}`)},
	})
	if err != nil || len(upgraded.Diagnostics) > 0 {
		t.Fatalf("upgrading state: %v %v", err, upgraded.Diagnostics)
	}
	prior, err := msgpack.Unmarshal(upgraded.UpgradedState.MsgPack, ty)
	if err != nil {
		t.Fatal(err)
	}

	budget, err := convert.Convert(configBudget, ty.AttributeType("max_budget_in_team"))
	if err != nil {
		t.Fatal(err)
	}
	attrs := func(id cty.Value) cty.Value {
		return cty.ObjectVal(map[string]cty.Value{
			"id":                 id,
			"team_id":            cty.StringVal("team-1"),
			"user_id":            cty.StringVal("user-1"),
			"user_email":         cty.StringVal("user@example.com"),
			"role":               cty.StringVal("user"),
			"max_budget_in_team": budget,
		})
	}
	resp, err := server.PlanResourceChange(ctx, &tfprotov5.PlanResourceChangeRequest{
		TypeName:         "litellm_team_member",
		PriorState:       encode(prior),
		ProposedNewState: encode(attrs(prior.GetAttr("id"))),
		Config:           encode(attrs(cty.NullVal(cty.String))),
	})
	if err != nil || len(resp.Diagnostics) > 0 {
		t.Fatalf("planning: %v %v", err, resp.Diagnostics)
	}
	planned, err := msgpack.Unmarshal(resp.PlannedState.MsgPack, ty)
	if err != nil {
		t.Fatal(err)
	}
	return prior, planned
}

func TestTeamMemberPlanShowsBudgetChanges(t *testing.T) {
	for _, tc := range []struct {
		name            string
		priorBudgetJSON string
		configBudget    cty.Value
		wantChange      bool
	}{
		{"unset to zero", `null`, cty.NumberIntVal(0), true},
		{"zero to unset", `"0"`, cty.NullVal(cty.Number), true},
		{"budget changed", `"2"`, cty.NumberIntVal(5), true},
		{"budget unchanged", `"2"`, cty.NumberIntVal(2), false},
		{"still unset", `null`, cty.NullVal(cty.Number), false},
		{"budget from an older provider", `2`, cty.NumberIntVal(2), false},
		{"zero from an older provider", `0`, cty.NumberIntVal(0), false},
		{"same budget spelled differently", `2`, cty.StringVal("2.00"), false},
		{"unset to zero spelled as a decimal", `null`, cty.StringVal("0.0"), true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			prior, planned := planTeamMemberBudget(t, tc.priorBudgetJSON, tc.configBudget)
			if changed := !planned.RawEquals(prior); changed != tc.wantChange {
				t.Fatalf("plan changed = %v, want %v (prior %#v, planned %#v)", changed, tc.wantChange, prior.GetAttr("max_budget_in_team"), planned.GetAttr("max_budget_in_team"))
			}
		})
	}
}

func TestTeamMemberRejectsNonNumericBudget(t *testing.T) {
	for budget, wantErr := range map[string]bool{"2.5": false, "0": false, "lots": true, "NaN": true, "Inf": true} {
		diags := resourceLiteLLMTeamMember().Validate(terraform.NewResourceConfigRaw(map[string]interface{}{
			"team_id": "team-1", "user_id": "user-1", "user_email": "user@example.com", "role": "user", "max_budget_in_team": budget,
		}))
		if diags.HasError() != wantErr {
			t.Errorf("max_budget_in_team = %q: validation error = %v, want %v", budget, diags.HasError(), wantErr)
		}
	}
}

func TestTeamMemberCreateFailsOnNonNumericBudget(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Errorf("unexpected request to %s", r.URL.Path)
	}))
	defer srv.Close()
	d := schema.TestResourceDataRaw(t, resourceLiteLLMTeamMember().Schema, map[string]interface{}{
		"team_id": "team-1", "user_id": "user-1", "user_email": "user@example.com", "role": "user", "max_budget_in_team": "lots",
	})
	if err := resourceLiteLLMTeamMemberCreate(d, NewClient(srv.URL, "test-key", true)); err == nil {
		t.Fatal("create with a non-numeric budget must fail instead of adding the member without one")
	}
}

func TestTeamMemberCreateLeavesNoStateWhenBudgetFails(t *testing.T) {
	two := 2.0
	srv, _ := newTeamMemberBudgetServer(t, true, true)
	d := teamMemberCreateData(t, &two)
	if err := resourceLiteLLMTeamMemberCreate(d, NewClient(srv.URL, "test-key", true)); err == nil {
		t.Fatal("create must fail when the budget cannot be set")
	}
	if d.Id() != "" {
		t.Fatalf("id %q is set, so Terraform taints the existing member and deletes it on the next apply", d.Id())
	}
}
