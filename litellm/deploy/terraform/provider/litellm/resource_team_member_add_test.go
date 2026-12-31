package litellm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
	"testing"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

func TestTeamMemberAddCreateSendsMemberSettings(t *testing.T) {
	var addPayload map[string]interface{}
	var updatePayloads []map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var payload map[string]interface{}
		json.Unmarshal(body, &payload)
		switch r.URL.Path {
		case "/team/member_add":
			addPayload = payload
		case "/team/member_update":
			updatePayloads = append(updatePayloads, payload)
		case endpointTeamInfo:
		default:
			t.Errorf("unexpected request path: %s", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "test-key", true)
	d := schema.TestResourceDataRaw(t, resourceLiteLLMTeamMemberAdd().Schema, map[string]interface{}{
		"team_id": "team-1",
		"member": []interface{}{
			map[string]interface{}{
				"user_id": "user-1",
				"role":    "user",
			},
		},
		"max_budget_in_team": 25.0,
		"tpm_limit":          1000,
		"rpm_limit":          10,
		"budget_duration":    "30d",
		"allowed_models":     []interface{}{"claude-opus-4-6-v1"},
	})

	if err := resourceLiteLLMTeamMemberAddCreate(d, client); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	if addPayload["budget_duration"] != "30d" {
		t.Fatalf("member_add payload sent budget_duration %v, want 30d", addPayload["budget_duration"])
	}
	wantModels := []interface{}{"claude-opus-4-6-v1"}
	if !reflect.DeepEqual(addPayload["allowed_models"], wantModels) {
		t.Fatalf("member_add payload sent allowed_models %v, want %v", addPayload["allowed_models"], wantModels)
	}
	if _, ok := addPayload["tpm_limit"]; ok {
		t.Fatalf("member_add payload must not carry tpm_limit, got %v", addPayload["tpm_limit"])
	}

	if len(updatePayloads) != 1 {
		t.Fatalf("expected 1 member_update call for limits, got %d", len(updatePayloads))
	}
	update := updatePayloads[0]
	if update["tpm_limit"] != float64(1000) {
		t.Fatalf("member_update payload sent tpm_limit %v, want 1000", update["tpm_limit"])
	}
	if update["rpm_limit"] != float64(10) {
		t.Fatalf("member_update payload sent rpm_limit %v, want 10", update["rpm_limit"])
	}
	if update["user_id"] != "user-1" {
		t.Fatalf("member_update payload sent user_id %v, want user-1", update["user_id"])
	}
}

func TestTeamMemberAddCreateOmitsUnsetSettings(t *testing.T) {
	var addPayload map[string]interface{}
	updateCalls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		switch r.URL.Path {
		case "/team/member_add":
			json.Unmarshal(body, &addPayload)
		case "/team/member_update":
			updateCalls++
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "test-key", true)
	d := schema.TestResourceDataRaw(t, resourceLiteLLMTeamMemberAdd().Schema, map[string]interface{}{
		"team_id": "team-1",
		"member": []interface{}{
			map[string]interface{}{
				"user_id": "user-1",
				"role":    "user",
			},
		},
	})

	if err := resourceLiteLLMTeamMemberAddCreate(d, client); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	for _, field := range []string{"tpm_limit", "rpm_limit", "budget_duration", "allowed_models"} {
		if _, ok := addPayload[field]; ok {
			t.Fatalf("member_add payload must not carry unset %s, got %v", field, addPayload[field])
		}
	}
	if updateCalls != 0 {
		t.Fatalf("expected no member_update calls without limits, got %d", updateCalls)
	}
}

func TestTeamMemberAddCreateSetsIDBeforeLimitsFail(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/team/member_update" {
			w.WriteHeader(http.StatusInternalServerError)
			w.Write([]byte(`{"error":"boom"}`))
			return
		}
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "test-key", true)
	d := schema.TestResourceDataRaw(t, resourceLiteLLMTeamMemberAdd().Schema, map[string]interface{}{
		"team_id": "team-1",
		"member": []interface{}{
			map[string]interface{}{
				"user_id": "user-1",
				"role":    "user",
			},
		},
		"tpm_limit": 1000,
	})

	if err := resourceLiteLLMTeamMemberAddCreate(d, client); err == nil {
		t.Fatal("create should fail when member_update fails")
	}
	if d.Id() != "team-1" {
		t.Fatalf("resource ID = %q after failed limits call, want team-1 so Terraform can taint and recreate it", d.Id())
	}
}

// newTeamMemberUpdateResourceData builds a ResourceData with one member in state
// and a real old -> new diff on the scalar settings, so d.HasChange and d.GetOk
// behave as they do during a real Update call
func newTeamMemberUpdateResourceData(t *testing.T, old, new map[string]string) *schema.ResourceData {
	t.Helper()
	attrs := map[string]string{
		"team_id":             "team-1",
		"member.#":            "1",
		"member.1.user_id":    "user-1",
		"member.1.user_email": "",
		"member.1.role":       "user",
		"allowed_models.#":    "0",
		"max_budget_in_team":  "25",
	}
	for k, v := range old {
		attrs[k] = v
	}
	diffAttrs := map[string]*terraform.ResourceAttrDiff{}
	for k, v := range new {
		diffAttrs[k] = &terraform.ResourceAttrDiff{Old: attrs[k], New: v}
	}
	for k := range old {
		if _, ok := new[k]; !ok {
			diffAttrs[k] = &terraform.ResourceAttrDiff{Old: attrs[k], New: "", NewRemoved: true}
		}
	}
	state := &terraform.InstanceState{ID: "team-1", Attributes: attrs}
	d, err := schema.InternalMap(resourceLiteLLMTeamMemberAdd().Schema).Data(state, &terraform.InstanceDiff{Attributes: diffAttrs})
	if err != nil {
		t.Fatalf("building ResourceData returned error: %v", err)
	}
	return d
}

func runTeamMemberUpdate(t *testing.T, d *schema.ResourceData) []map[string]interface{} {
	t.Helper()
	var updatePayloads []map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == endpointTeamInfo {
			w.Write([]byte(`{}`))
			return
		}
		if r.URL.Path != "/team/member_update" {
			t.Errorf("unexpected request path: %s", r.URL.Path)
		}
		body, _ := io.ReadAll(r.Body)
		var payload map[string]interface{}
		json.Unmarshal(body, &payload)
		updatePayloads = append(updatePayloads, payload)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	if err := resourceLiteLLMTeamMemberAddUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	if len(updatePayloads) != 1 {
		t.Fatalf("expected 1 member_update call, got %d", len(updatePayloads))
	}
	return updatePayloads
}

func TestTeamMemberAddUpdateSendsChangedSettings(t *testing.T) {
	d := newTeamMemberUpdateResourceData(t,
		map[string]string{"tpm_limit": "1000", "rpm_limit": "10", "budget_duration": "30d"},
		map[string]string{"tpm_limit": "500", "rpm_limit": "5", "budget_duration": "7d", "allowed_models.#": "1", "allowed_models.0": "gpt-5.2"},
	)

	update := runTeamMemberUpdate(t, d)[0]
	if update["tpm_limit"] != float64(500) || update["rpm_limit"] != float64(5) {
		t.Fatalf("member_update payload limits = %v/%v, want 500/5", update["tpm_limit"], update["rpm_limit"])
	}
	if update["budget_duration"] != "7d" {
		t.Fatalf("member_update payload budget_duration = %v, want 7d", update["budget_duration"])
	}
	if !reflect.DeepEqual(update["allowed_models"], []interface{}{"gpt-5.2"}) {
		t.Fatalf("member_update payload allowed_models = %v, want [gpt-5.2]", update["allowed_models"])
	}
	if update["user_id"] != "user-1" {
		t.Fatalf("member_update payload user_id = %v, want user-1", update["user_id"])
	}
}

func TestTeamMemberAddUpdateClearsRemovedSettings(t *testing.T) {
	d := newTeamMemberUpdateResourceData(t,
		map[string]string{"tpm_limit": "1000", "rpm_limit": "10", "budget_duration": "30d", "allowed_models.#": "1", "allowed_models.0": "gpt-5.2"},
		map[string]string{"allowed_models.#": "0"},
	)

	update := runTeamMemberUpdate(t, d)[0]
	for _, field := range []string{"tpm_limit", "rpm_limit", "budget_duration"} {
		v, present := update[field]
		if !present {
			t.Fatalf("member_update payload omitted removed %s, so the proxy would keep the old value", field)
		}
		if v != nil {
			t.Fatalf("member_update payload %s = %v, want explicit null", field, v)
		}
	}
	if !reflect.DeepEqual(update["allowed_models"], []interface{}{}) {
		t.Fatalf("member_update payload allowed_models = %v, want empty list", update["allowed_models"])
	}
}

func TestTeamMemberAddUpdateLeavesUnchangedSettingsAlone(t *testing.T) {
	d := newTeamMemberUpdateResourceData(t,
		map[string]string{"budget_duration": "30d"},
		map[string]string{"budget_duration": "7d"},
	)

	update := runTeamMemberUpdate(t, d)[0]
	for _, field := range []string{"tpm_limit", "rpm_limit"} {
		if v, present := update[field]; present {
			t.Fatalf("member_update payload must not touch never-set %s, got %v", field, v)
		}
	}
	if _, present := update["allowed_models"]; present {
		t.Fatalf("member_update payload must not touch unchanged allowed_models, got %v", update["allowed_models"])
	}
}

func TestTeamMemberAddUpdateRewritesMembersThatDriftedApart(t *testing.T) {
	d := newTeamMemberUpdateResourceData(t,
		map[string]string{memberBudgetConfiguredAttr: "true", memberSettingsInSyncAttr: "false"},
		map[string]string{memberBudgetConfiguredAttr: "true", memberSettingsInSyncAttr: "true"},
	)

	update := runTeamMemberUpdate(t, d)[0]
	if update["user_id"] != "user-1" || update["max_budget_in_team"] != float64(25) {
		t.Fatalf("member_update payload = %v, want user-1 written back to the configured budget 25", update)
	}
}

func readTeamMemberAdd(t *testing.T, status int, body string, members []interface{}, settings map[string]interface{}) *schema.ResourceData {
	t.Helper()
	srv := newTeamInfoServer(t, "team-1", status, body)
	defer srv.Close()

	raw := map[string]interface{}{"team_id": "team-1", "member": members}
	for k, v := range settings {
		raw[k] = v
	}
	d := schema.TestResourceDataRaw(t, resourceLiteLLMTeamMemberAdd().Schema, raw)
	d.SetId("team-1")
	if err := resourceLiteLLMTeamMemberAddRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	return d
}

func TestTeamMemberAddReadKeepsOnlyMembersStillOnTheTeam(t *testing.T) {
	d := readTeamMemberAdd(t, http.StatusOK, `{"team_id":"team-1","team_info":{"members_with_roles":[
		{"user_id":"user-kept","user_email":null,"role":"admin"},
		{"user_id":"generated-id","user_email":"Kept@Example.com","role":"user"},
		{"user_id":"stored-id","user_email":"both@example.com","role":"user"},
		{"user_id":"user-unmanaged","user_email":"unmanaged@example.com","role":"user"}
	]},"team_memberships":[]}`, []interface{}{
		map[string]interface{}{"user_id": "user-kept", "role": "user"},
		map[string]interface{}{"user_id": "user-removed", "user_email": "removed@example.com", "role": "user"},
		map[string]interface{}{"user_id": "configured-id", "user_email": "both@example.com", "role": "user"},
		map[string]interface{}{"user_email": "kept@example.com", "role": "user"},
		map[string]interface{}{"user_email": "gone@example.com", "role": "user"},
	}, nil)

	got := map[string]string{}
	for _, raw := range d.Get("member").(*schema.Set).List() {
		member := raw.(map[string]interface{})
		got[getMemberKey(member)] = member["role"].(string)
	}
	want := map[string]string{"id:user-kept": "admin", "email:kept@example.com": "user"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("members in state after read = %v, want %v", got, want)
	}
}

func TestTeamMemberAddReadRemovesResourceWhenTeamIsGone(t *testing.T) {
	d := readTeamMemberAdd(t, http.StatusNotFound, `{"detail":{"error":"Team not found, passed team id: team-1."}}`, []interface{}{
		map[string]interface{}{"user_id": "user-1", "role": "user"},
	}, nil)
	if d.Id() != "" {
		t.Fatalf("resource ID = %q after the team was deleted, want it removed from state", d.Id())
	}
}

func TestTeamMemberAddReadRefreshesMemberSettings(t *testing.T) {
	configured := map[string]interface{}{
		"max_budget_in_team": 25.0,
		"tpm_limit":          1000,
		"rpm_limit":          10,
		"budget_duration":    "30d",
		"allowed_models":     []interface{}{"gpt-5.2"},
	}
	members := []interface{}{
		map[string]interface{}{"user_id": "user-1", "role": "user"},
		map[string]interface{}{"user_id": "user-2", "role": "user"},
	}
	inSync := `{"max_budget":25,"tpm_limit":1000,"rpm_limit":10,"budget_duration":"30d","allowed_models":["gpt-5.2"]}`
	roster := func(secondMembership string) string {
		return `{"team_id":"team-1","team_info":{"members_with_roles":[
			{"user_id":"user-1","role":"user"},{"user_id":"user-2","role":"user"}
		]},"team_memberships":[{"user_id":"user-1","litellm_budget_table":` + inSync + `}` + secondMembership + `]}`
	}
	cases := []struct {
		name             string
		secondMembership string
		want             map[string]interface{}
	}{
		{"every member matches", `,{"user_id":"user-2","litellm_budget_table":` + inSync + `}`, configured},
		{
			"one member was changed on the proxy",
			`,{"user_id":"user-2","litellm_budget_table":{"max_budget":5,"tpm_limit":null,"rpm_limit":3,"budget_duration":"7d","allowed_models":[]}}`,
			map[string]interface{}{"max_budget_in_team": 5.0, "tpm_limit": 0, "rpm_limit": 3, "budget_duration": "7d", "allowed_models": []interface{}{}},
		},
		{
			"one member lost its budget row",
			`,{"user_id":"user-2","litellm_budget_table":null}`,
			map[string]interface{}{"max_budget_in_team": 0.0, "tpm_limit": 0, "rpm_limit": 0, "budget_duration": "", "allowed_models": []interface{}{}},
		},
		{
			"one member has no membership",
			``,
			map[string]interface{}{"max_budget_in_team": 0.0, "tpm_limit": 0, "rpm_limit": 0, "budget_duration": "", "allowed_models": []interface{}{}},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := readTeamMemberAdd(t, http.StatusOK, roster(tc.secondMembership), members, configured)
			for key, want := range tc.want {
				if got := d.Get(key); !reflect.DeepEqual(got, want) {
					t.Errorf("%s after read = %#v, want %#v", key, got, want)
				}
			}
		})
	}
}

func TestTeamMemberAddReadLeavesUnconfiguredSettingsUnset(t *testing.T) {
	d := readTeamMemberAdd(t, http.StatusOK, `{"team_id":"team-1","team_info":{"members_with_roles":[{"user_id":"user-1","role":"user"}]},
		"team_memberships":[{"user_id":"user-1","litellm_budget_table":
			{"max_budget":50,"tpm_limit":500,"rpm_limit":5,"budget_duration":"1d","allowed_models":["inherited-model"]}}]}`,
		[]interface{}{map[string]interface{}{"user_id": "user-1", "role": "user"}},
		map[string]interface{}{"max_budget_in_team": 25.0})

	if got := d.Get("max_budget_in_team"); got != 50.0 {
		t.Errorf("max_budget_in_team after read = %v, want the configured setting refreshed to 50", got)
	}
	for _, key := range []string{"tpm_limit", "rpm_limit", "budget_duration", "allowed_models"} {
		if got, ok := d.GetOk(key); ok {
			t.Errorf("%s after read = %#v, want it left unset because the configuration omits it", key, got)
		}
	}
}

func TestTeamMemberAddReadFindsDriftBehindAnInheritedSetting(t *testing.T) {
	d := readTeamMemberAdd(t, http.StatusOK, `{"team_id":"team-1","team_info":{"members_with_roles":[
		{"user_id":"user-1","role":"user"},{"user_id":"user-2","role":"user"}
	]},"team_memberships":[
		{"user_id":"user-1","litellm_budget_table":{"max_budget":25,"rpm_limit":9}},
		{"user_id":"user-2","litellm_budget_table":{"max_budget":5,"rpm_limit":9}}
	]}`, []interface{}{
		map[string]interface{}{"user_id": "user-1", "role": "user"},
		map[string]interface{}{"user_id": "user-2", "role": "user"},
	}, map[string]interface{}{"max_budget_in_team": 25.0})

	if got := d.Get("max_budget_in_team"); got != 5.0 {
		t.Errorf("max_budget_in_team after read = %v, want the second member's changed budget of 5", got)
	}
	if got, ok := d.GetOk("rpm_limit"); ok {
		t.Errorf("rpm_limit after read = %v, want it left unset because the configuration omits it", got)
	}
}

func TestTeamMemberAddReadFlagsMembersWithDifferentSettings(t *testing.T) {
	members := []interface{}{
		map[string]interface{}{"user_id": "user-1", "role": "user"},
		map[string]interface{}{"user_id": "user-2", "role": "user"},
	}
	roster := func(secondBudget string) string {
		return `{"team_id":"team-1","team_info":{"members_with_roles":[
			{"user_id":"user-1","role":"user"},{"user_id":"user-2","role":"user"}
		]},"team_memberships":[
			{"user_id":"user-1","litellm_budget_table":{"max_budget":25}},
			{"user_id":"user-2","litellm_budget_table":{"max_budget":` + secondBudget + `}}
		]}`
	}
	cases := []struct {
		name         string
		secondBudget string
		stateBudget  float64
		wantInSync   bool
	}{
		{"members agree", "25", 25, true},
		{"one member drifted", "5", 25, false},
		{"state already refreshed to the drifted member", "5", 5, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := readTeamMemberAdd(t, http.StatusOK, roster(tc.secondBudget), members,
				map[string]interface{}{"max_budget_in_team": tc.stateBudget})
			if got := d.Get(memberSettingsInSyncAttr); got != tc.wantInSync {
				t.Errorf("%s = %v, want %v", memberSettingsInSyncAttr, got, tc.wantInSync)
			}
		})
	}
}

func TestTeamMemberAddSendsBudgetOnlyAsConfigured(t *testing.T) {
	res := resourceLiteLLMTeamMemberAdd()
	client, requests := newTeamMemberRecordingClient(t)
	config := func(users []string, budget ...float64) map[string]interface{} {
		members := make([]interface{}, 0, len(users))
		for _, user := range users {
			members = append(members, map[string]interface{}{"user_id": user, "role": "user"})
		}
		c := map[string]interface{}{"team_id": "team-1", "member": members}
		if len(budget) == 1 {
			c["max_budget_in_team"] = budget[0]
		}
		return c
	}

	state := planAndApplyTeamMember(t, res, client, nil, config([]string{"user-1"}))
	assertMemberBudget(t, "create without a budget", lastTeamMemberPayload(t, requests, "/team/member_add"), false, nil)

	state = planAndApplyTeamMember(t, res, client, state, config([]string{"user-1", "user-2"}))
	assertMemberBudget(t, "member added without a budget", lastTeamMemberPayload(t, requests, "/team/member_add"), false, nil)

	state = planAndApplyTeamMember(t, res, client, state, config([]string{"user-1"}))
	*requests = nil

	state = planAndApplyTeamMember(t, res, client, state, config([]string{"user-1"}, 0))
	assertMemberBudget(t, "explicit zero added", lastTeamMemberPayload(t, requests, "/team/member_update"), true, float64(0))

	state = planAndApplyTeamMember(t, res, client, state, config([]string{"user-1"}))
	assertMemberBudget(t, "explicit zero removed", lastTeamMemberPayload(t, requests, "/team/member_update"), true, nil)

	state = planAndApplyTeamMember(t, res, client, state, config([]string{"user-1"}, 25))
	assertMemberBudget(t, "budget added", lastTeamMemberPayload(t, requests, "/team/member_update"), true, float64(25))

	planAndApplyTeamMember(t, res, client, state, config([]string{"user-1"}))
	assertMemberBudget(t, "budget removed", lastTeamMemberPayload(t, requests, "/team/member_update"), true, nil)

	planAndApplyTeamMember(t, res, client, nil, config([]string{"user-1"}, 0))
	assertMemberBudget(t, "create with an explicit zero", lastTeamMemberPayload(t, requests, "/team/member_add"), true, float64(0))
}

func TestTeamMemberAddPlansSettingsInSyncOnlyOnceRefreshHasSetIt(t *testing.T) {
	res := resourceLiteLLMTeamMemberAdd()
	members := []interface{}{map[string]interface{}{"user_id": "user-1", "role": "user"}}
	cfg := terraform.NewResourceConfigRaw(map[string]interface{}{"team_id": "team-1", "member": members})

	cases := []struct {
		name     string
		inSync   cty.Value
		wantPlan bool
	}{
		{"state from before the attribute existed", cty.NullVal(cty.Bool), false},
		{"refresh found members that differ", cty.False, true},
		{"refresh found members in sync", cty.True, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{"team_id": "team-1", "member": members})
			d.SetId("team-1")
			if !tc.inSync.IsNull() {
				if err := d.Set(memberSettingsInSyncAttr, tc.inSync.True()); err != nil {
					t.Fatal(err)
				}
			}
			state := d.State()
			raw := map[string]cty.Value{}
			for name, ty := range res.CoreConfigSchema().ImpliedType().AttributeTypes() {
				raw[name] = cty.NullVal(ty)
			}
			raw[memberSettingsInSyncAttr] = tc.inSync
			state.RawState = cty.ObjectVal(raw)

			diff, err := res.Diff(context.Background(), state, cfg, nil)
			if err != nil {
				t.Fatalf("diff failed: %v", err)
			}
			planned := false
			if diff != nil {
				_, planned = diff.Attributes[memberSettingsInSyncAttr]
			}
			if planned != tc.wantPlan {
				t.Errorf("planned %s = %v, want %v (diff %+v)", memberSettingsInSyncAttr, planned, tc.wantPlan, diff)
			}
		})
	}
}

func TestTeamMemberAddCreateSucceedsWhenTheReadBackFails(t *testing.T) {
	d := schema.TestResourceDataRaw(t, resourceLiteLLMTeamMemberAdd().Schema, map[string]interface{}{
		"team_id":            "team-1",
		"member":             []interface{}{map[string]interface{}{"user_id": "user-1", "role": "user"}},
		"max_budget_in_team": 5.0,
	})
	if err := resourceLiteLLMTeamMemberAddCreate(d, NewClient(newTeamInfoDownServer(t).URL, "test-key", true)); err != nil {
		t.Fatalf("create failed after the members were added, so Terraform taints it and the next apply deletes and re-adds them: %v", err)
	}
	if d.Id() != "team-1" {
		t.Fatalf("resource ID = %q, want team-1", d.Id())
	}
	if got := d.Get("member").(*schema.Set).Len(); got != 1 {
		t.Fatalf("members in state = %d, want the configured member kept", got)
	}
}

func TestTeamMemberAddReadKeepsSettingsWhenTheProxyDoesNotReportThem(t *testing.T) {
	member := `{"team_info":{"members_with_roles":[{"user_id":"user-1","user_email":null,"role":"admin"}]}`
	for name, body := range map[string]string{
		"no team_memberships":     member + `}`,
		"no litellm_budget_table": member + `,"team_memberships":[{"user_id":"user-1"}]}`,
	} {
		t.Run(name, func(t *testing.T) {
			d := readTeamMemberAdd(t, http.StatusOK, body, []interface{}{
				map[string]interface{}{"user_id": "user-1", "role": "user"},
			}, map[string]interface{}{"max_budget_in_team": 25.0, "tpm_limit": 100, "budget_duration": "30d"})
			if got := d.Get("max_budget_in_team"); got != 25.0 {
				t.Errorf("max_budget_in_team after read = %v, want 25", got)
			}
			if got := d.Get("tpm_limit"); got != 100 {
				t.Errorf("tpm_limit after read = %v, want 100", got)
			}
			if got := d.Get("budget_duration"); got != "30d" {
				t.Errorf("budget_duration after read = %v, want 30d", got)
			}
			members := d.Get("member").(*schema.Set).List()
			if len(members) != 1 || members[0].(map[string]interface{})["role"] != "admin" {
				t.Errorf("members after read = %v, want the role still refreshed to admin", members)
			}
		})
	}
}

func rawStateWithBudgetConfigured(res *schema.Resource, configured cty.Value) cty.Value {
	raw := map[string]cty.Value{}
	for name, ty := range res.CoreConfigSchema().ImpliedType().AttributeTypes() {
		raw[name] = cty.NullVal(ty)
	}
	raw[memberBudgetConfiguredAttr] = configured
	return cty.ObjectVal(raw)
}

func countMemberUpdates(t *testing.T, update func(*schema.ResourceData, interface{}) error, d *schema.ResourceData) int {
	t.Helper()
	updates := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/team/member_update" {
			updates++
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{}`))
	}))
	defer srv.Close()
	if err := update(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	return updates
}

func TestTeamMemberAddUpdateOnlyRewritesMembersWhenASettingChanged(t *testing.T) {
	res := resourceLiteLLMTeamMemberAdd()
	cases := []struct {
		name        string
		stateFlag   cty.Value
		old         string
		budget      string
		extraDiff   map[string]*terraform.ResourceAttrDiff
		wantUpdates int
	}{
		{"state from before the flag existed", cty.NullVal(cty.Bool), "", "25", nil, 0},
		{"older state and an explicit 0 budget", cty.NullVal(cty.Bool), "", "0", nil, 1},
		{"an omitted budget became an explicit one", cty.False, "false", "25", nil, 1},
		{"older state and a changed limit", cty.NullVal(cty.Bool), "", "25", map[string]*terraform.ResourceAttrDiff{"tpm_limit": {Old: "", New: "500"}}, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			attrs := map[string]string{
				"team_id": "team-1", "member.#": "1", "member.1.user_id": "user-1", "member.1.user_email": "", "member.1.role": "user",
				"allowed_models.#": "0", "max_budget_in_team": tc.budget,
			}
			if tc.old != "" {
				attrs[memberBudgetConfiguredAttr] = tc.old
			}
			diffAttrs := map[string]*terraform.ResourceAttrDiff{memberBudgetConfiguredAttr: {Old: tc.old, New: "true"}}
			for k, v := range tc.extraDiff {
				diffAttrs[k] = v
			}
			budget, _ := strconv.ParseFloat(tc.budget, 64)
			rawConfig := rawStateWithBudgetConfigured(res, cty.NullVal(cty.Bool)).AsValueMap()
			rawConfig["max_budget_in_team"] = cty.NumberFloatVal(budget)
			diff := &terraform.InstanceDiff{Attributes: diffAttrs, RawState: rawStateWithBudgetConfigured(res, tc.stateFlag), RawConfig: cty.ObjectVal(rawConfig)}
			d, err := schema.InternalMap(res.Schema).Data(&terraform.InstanceState{ID: "team-1", Attributes: attrs}, diff)
			if err != nil {
				t.Fatalf("building ResourceData returned error: %v", err)
			}
			if got := countMemberUpdates(t, resourceLiteLLMTeamMemberAddUpdate, d); got != tc.wantUpdates {
				t.Errorf("member_update calls = %d, want %d", got, tc.wantUpdates)
			}
		})
	}
}
