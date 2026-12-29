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
	"time"

	"github.com/hashicorp/go-cty/cty"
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

// membersKeptByDelete applies the proxy's /team/member_delete rule: a member is
// removed when the request carries its user_id or its email.
func membersKeptByDelete(request map[string]interface{}, roster []teamRosterMember) []string {
	if len(roster) == 0 {
		return nil
	}
	member := roster[0]
	rest := membersKeptByDelete(request, roster[1:])
	userEmail, hasEmail := request["user_email"]
	if request["user_id"] == member.UserID || (hasEmail && userEmail == member.UserEmail) {
		return rest
	}
	return append([]string{member.UserID}, rest...)
}

func TestTeamMemberDeleteKeepsTeammatesWithTheSameEmail(t *testing.T) {
	for _, tc := range []struct {
		name          string
		stateEmail    string
		teammateEmail string
	}{
		{"both emails empty", "", ""},
		{"only the removed member has an email", "user@example.com", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, calls := newTeamMemberDeleteServer(t, http.StatusOK, `{}`)
			d := schema.TestResourceDataRaw(t, resourceLiteLLMTeamMember().Schema, map[string]interface{}{
				"team_id":    "team-1",
				"user_id":    "user-1",
				"user_email": tc.stateEmail,
				"role":       "user",
			})
			d.SetId("team-1:user-1")

			if err := resourceLiteLLMTeamMemberDelete(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("delete failed: %v", err)
			}
			if len(*calls) != 1 {
				t.Fatalf("member_delete calls = %v, want one", *calls)
			}

			kept := membersKeptByDelete((*calls)[0], []teamRosterMember{
				{UserID: "user-1", UserEmail: "user@example.com", Role: "user"},
				{UserID: "user-2", UserEmail: tc.teammateEmail, Role: "user"},
			})
			if len(kept) != 1 || kept[0] != "user-2" {
				t.Fatalf("members left after removing user-1 = %v, want only user-2", kept)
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
		if r.URL.Path == endpointTeamInfo {
			json.NewEncoder(w).Encode(map[string]interface{}{
				"team_info": map[string]interface{}{"members_with_roles": []map[string]interface{}{{"user_id": "user-1", "role": "user"}}},
				"team_memberships": []map[string]interface{}{
					{"user_id": "user-1", "litellm_budget_table": map[string]interface{}{"max_budget": budgets["user-1"]}},
				},
			})
			return
		}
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
	rawBudget := cty.NullVal(cty.Number)
	if maxBudget != nil {
		config["max_budget_in_team"] = *maxBudget
		rawBudget = cty.NumberFloatVal(*maxBudget)
	}
	diff, err := res.Diff(context.Background(), nil, terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatal(err)
	}
	diff.RawConfig = cty.ObjectVal(map[string]cty.Value{"max_budget_in_team": rawBudget})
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

func newTeamInfoServer(t *testing.T, teamID string, status int, body string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != endpointTeamInfo || r.URL.Query().Get("team_id") != teamID {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		w.Write([]byte(body))
	}))
}

func readTeamMember(t *testing.T, status int, body string) (*schema.ResourceData, error) {
	t.Helper()
	return readTeamMemberWithBudget(t, status, body, 25.0)
}

func readTeamMemberWithBudget(t *testing.T, status int, body string, budget float64) (*schema.ResourceData, error) {
	t.Helper()
	srv := newTeamInfoServer(t, "team 1", status, body)
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMTeamMember().Schema, map[string]interface{}{
		"team_id":            "team 1",
		"user_id":            "user-1",
		"user_email":         "user@example.com",
		"role":               "user",
		"max_budget_in_team": budget,
	})
	d.SetId("team 1:user-1")
	return d, resourceLiteLLMTeamMemberRead(d, NewClient(srv.URL, "test-key", true))
}

func TestTeamMemberReadRefreshesMemberFromTeamInfo(t *testing.T) {
	cases := []struct {
		name       string
		body       string
		wantRole   string
		wantEmail  string
		wantBudget float64
	}{
		{
			"role, email, and budget changed on the proxy",
			`{"team_info":{"members_with_roles":[
				{"user_id":"user-2","user_email":"user@example.com","role":"user"},
				{"user_id":"user-1","user_email":"new@example.com","role":"admin"}
			]},"team_memberships":[
				{"user_id":"user-2","litellm_budget_table":{"max_budget":99}},
				{"user_id":"user-1","litellm_budget_table":{"max_budget":7.5}}
			]}`,
			"admin", "new@example.com", 7.5,
		},
		{
			"budget row removed and email not stored on the roster",
			`{"team_info":{"members_with_roles":[{"user_id":"user-1","user_email":null,"role":"user"}]},
			"team_memberships":[{"user_id":"user-1","litellm_budget_table":null}]}`,
			"user", "user@example.com", 0,
		},
		{
			"budget cleared on the budget row",
			`{"team_info":{"members_with_roles":[{"user_id":"user-1","user_email":"user@example.com","role":"user"}]},
			"team_memberships":[{"user_id":"user-1","litellm_budget_table":{"max_budget":null}}]}`,
			"user", "user@example.com", 0,
		},
		{
			"no membership row",
			`{"team_info":{"members_with_roles":[{"user_id":"user-1","user_email":"user@example.com","role":"user"}]},"team_memberships":[]}`,
			"user", "user@example.com", 0,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d, err := readTeamMember(t, http.StatusOK, tc.body)
			if err != nil {
				t.Fatalf("read failed: %v", err)
			}
			if d.Id() != "team 1:user-1" {
				t.Fatalf("resource ID = %q, want the member kept in state", d.Id())
			}
			if got := d.Get("role"); got != tc.wantRole {
				t.Errorf("role = %v, want %v", got, tc.wantRole)
			}
			if got := d.Get("user_email"); got != tc.wantEmail {
				t.Errorf("user_email = %v, want %v", got, tc.wantEmail)
			}
			if got := d.Get("max_budget_in_team"); got != tc.wantBudget {
				t.Errorf("max_budget_in_team = %v, want %v", got, tc.wantBudget)
			}
		})
	}
}

func TestTeamMemberReadRemovesMissingMemberFromState(t *testing.T) {
	cases := []struct {
		name   string
		status int
		body   string
	}{
		{"member removed from the team", http.StatusOK, `{"team_info":{"members_with_roles":[{"user_id":"user-2","user_email":"user@example.com","role":"user"}]},"team_memberships":[]}`},
		{"team deleted", http.StatusNotFound, `{"detail":{"error":"Team not found, passed team id: team 1."}}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d, err := readTeamMember(t, tc.status, tc.body)
			if err != nil {
				t.Fatalf("read failed: %v", err)
			}
			if d.Id() != "" {
				t.Fatalf("resource ID = %q, want the member removed from state", d.Id())
			}
		})
	}
}

func TestTeamMemberReadKeepsStateWhenTeamInfoFails(t *testing.T) {
	d, err := readTeamMember(t, http.StatusInternalServerError, `{"detail":{"error":"boom"}}`)
	if err == nil {
		t.Fatal("read should fail when /team/info fails")
	}
	if d.Id() != "team 1:user-1" {
		t.Fatalf("resource ID = %q after a failed read, want the member kept in state", d.Id())
	}
}

func TestTeamMemberReadLeavesUnconfiguredBudgetUnset(t *testing.T) {
	d, err := readTeamMemberWithBudget(t, http.StatusOK, `{"team_info":{"members_with_roles":[
		{"user_id":"user-1","user_email":"user@example.com","role":"user"}
	]},"team_memberships":[{"user_id":"user-1","litellm_budget_table":{"max_budget":50}}]}`, 0)
	if err != nil {
		t.Fatalf("read failed: %v", err)
	}
	if got, ok := d.GetOk("max_budget_in_team"); ok {
		t.Fatalf("max_budget_in_team after read = %v, want it left unset because the configuration omits it", got)
	}
}

func readTeamMemberFromState(t *testing.T, body string, attributes map[string]string) *schema.ResourceData {
	t.Helper()
	srv := newTeamInfoServer(t, "team 1", http.StatusOK, body)
	defer srv.Close()

	state := map[string]string{"team_id": "team 1", "user_id": "user-1", "user_email": "user@example.com", "role": "user"}
	for k, v := range attributes {
		state[k] = v
	}
	d := resourceLiteLLMTeamMember().Data(&terraform.InstanceState{ID: "team 1:user-1", Attributes: state})
	if err := resourceLiteLLMTeamMemberRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	return d
}

func teamInfoWithBudget(budget string) string {
	return `{"team_info":{"members_with_roles":[
		{"user_id":"user-1","user_email":"user@example.com","role":"user"}
	]},"team_memberships":[{"user_id":"user-1","litellm_budget_table":{"max_budget":` + budget + `}}]}`
}

func TestTeamMemberReadRefreshesAnExplicitZeroBudget(t *testing.T) {
	d := readTeamMemberFromState(t, teamInfoWithBudget("5"), map[string]string{
		"max_budget_in_team": "0", memberBudgetConfiguredAttr: "true",
	})
	if got := d.Get("max_budget_in_team"); got != 5.0 {
		t.Fatalf("max_budget_in_team after read = %v, want the proxy budget of 5 because the configuration sets an explicit 0", got)
	}
}

func TestTeamMemberReadLeavesABudgetRemovedFromConfigAlone(t *testing.T) {
	d := readTeamMemberFromState(t, teamInfoWithBudget("33"), map[string]string{
		"max_budget_in_team": "0", memberBudgetConfiguredAttr: "false",
	})
	if got := d.Get("max_budget_in_team"); got != 0.0 {
		t.Fatalf("max_budget_in_team after read = %v, want 0 because the configuration no longer sets a budget", got)
	}
}

func TestTeamMemberReadFlagsABudgetClearedOnTheProxy(t *testing.T) {
	for _, stateBudget := range []string{"0", "10"} {
		t.Run("configured budget "+stateBudget, func(t *testing.T) {
			d := readTeamMemberFromState(t, teamInfoWithBudget("null"), map[string]string{
				"max_budget_in_team": stateBudget, memberBudgetConfiguredAttr: "true",
			})
			if got := d.Get("max_budget_in_team"); got != 0.0 {
				t.Errorf("max_budget_in_team after read = %v, want 0", got)
			}
			if d.Get(memberBudgetConfiguredAttr).(bool) {
				t.Errorf("%s stayed true, want false so the next plan sets the cleared budget again", memberBudgetConfiguredAttr)
			}
		})
	}
}

type teamMemberRequest struct {
	path    string
	payload map[string]interface{}
}

func newTeamMemberRecordingClient(t *testing.T) (*Client, *[]teamMemberRequest) {
	t.Helper()
	var requests []teamMemberRequest
	type storedMember struct {
		role   string
		budget interface{}
	}
	roster := map[string]*storedMember{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == endpointTeamInfo {
			members := []map[string]interface{}{}
			memberships := []map[string]interface{}{}
			for userID, member := range roster {
				members = append(members, map[string]interface{}{"user_id": userID, "role": member.role})
				memberships = append(memberships, map[string]interface{}{
					"user_id":              userID,
					"litellm_budget_table": map[string]interface{}{"max_budget": member.budget},
				})
			}
			json.NewEncoder(w).Encode(map[string]interface{}{
				"team_info":        map[string]interface{}{"members_with_roles": members},
				"team_memberships": memberships,
			})
			return
		}
		raw, _ := io.ReadAll(r.Body)
		var payload map[string]interface{}
		json.Unmarshal(raw, &payload)
		requests = append(requests, teamMemberRequest{path: r.URL.Path, payload: payload})
		targets, _ := payload["member"].([]interface{})
		if targets == nil {
			targets = []interface{}{payload}
		}
		for _, target := range targets {
			fields := target.(map[string]interface{})
			userID, _ := fields["user_id"].(string)
			if r.URL.Path == "/team/member_delete" {
				delete(roster, userID)
				continue
			}
			if roster[userID] == nil {
				roster[userID] = &storedMember{}
			}
			if role, ok := fields["role"].(string); ok {
				roster[userID].role = role
			}
			if budget, ok := payload["max_budget_in_team"]; ok {
				roster[userID].budget = budget
			}
		}
		if r.URL.Path == "/team/member_add" {
			json.NewEncoder(w).Encode(map[string]interface{}{"updated_team_memberships": targets})
			return
		}
		w.Write([]byte(`{}`))
	}))
	t.Cleanup(srv.Close)
	return NewClient(srv.URL, "test-key", true), &requests
}

// planAndApplyTeamMember runs the plan and apply a real terraform apply does, with
// the raw config attached, so a null max_budget_in_team and an explicit 0 differ
func planAndApplyTeamMember(t *testing.T, res *schema.Resource, client *Client, prior *terraform.InstanceState, config map[string]interface{}) *terraform.InstanceState {
	t.Helper()
	overrides := map[string]cty.Value{}
	if budget, ok := config["max_budget_in_team"]; ok {
		overrides["max_budget_in_team"] = cty.NumberFloatVal(budget.(float64))
	}
	rawConfig := teamRawConfigWithNulls(res, overrides)
	if prior == nil {
		prior = &terraform.InstanceState{}
	}
	prior.RawConfig = rawConfig
	diff, err := res.Diff(context.Background(), prior, terraform.NewResourceConfigRaw(config), client)
	if err != nil {
		t.Fatalf("plan failed: %v", err)
	}
	if diff == nil {
		return prior
	}
	diff.RawConfig = rawConfig
	state, diags := res.Apply(context.Background(), prior, diff, client)
	if diags.HasError() {
		t.Fatalf("apply failed: %v", diags)
	}
	return state
}

func lastTeamMemberPayload(t *testing.T, requests *[]teamMemberRequest, wantPath string) map[string]interface{} {
	t.Helper()
	if len(*requests) == 0 {
		t.Fatalf("no request sent, want one to %s", wantPath)
	}
	last := (*requests)[len(*requests)-1]
	if last.path != wantPath {
		t.Fatalf("last request went to %s, want %s", last.path, wantPath)
	}
	*requests = nil
	return last.payload
}

func assertMemberBudget(t *testing.T, step string, payload map[string]interface{}, wantPresent bool, want interface{}) {
	t.Helper()
	got, present := payload["max_budget_in_team"]
	if present != wantPresent || got != want {
		t.Fatalf("%s: max_budget_in_team = %v (present=%v), want %v (present=%v)", step, got, present, want, wantPresent)
	}
}

func TestTeamMemberSendsBudgetOnlyAsConfigured(t *testing.T) {
	res := resourceLiteLLMTeamMember()
	client, requests := newTeamMemberRecordingClient(t)
	config := func(role string, budget ...float64) map[string]interface{} {
		c := map[string]interface{}{
			"team_id":    "team-1",
			"user_id":    "user-1",
			"user_email": "user@example.com",
			"role":       role,
		}
		if len(budget) == 1 {
			c["max_budget_in_team"] = budget[0]
		}
		return c
	}

	state := planAndApplyTeamMember(t, res, client, nil, config("user"))
	assertMemberBudget(t, "create without a budget", lastTeamMemberPayload(t, requests, "/team/member_add"), false, nil)

	state = planAndApplyTeamMember(t, res, client, state, config("admin"))
	assertMemberBudget(t, "role change without a budget", lastTeamMemberPayload(t, requests, "/team/member_update"), false, nil)

	state = planAndApplyTeamMember(t, res, client, state, config("admin", 0))
	assertMemberBudget(t, "explicit zero added", lastTeamMemberPayload(t, requests, "/team/member_update"), true, float64(0))

	state = planAndApplyTeamMember(t, res, client, state, config("admin"))
	assertMemberBudget(t, "explicit zero removed", lastTeamMemberPayload(t, requests, "/team/member_update"), true, nil)

	state = planAndApplyTeamMember(t, res, client, state, config("admin", 25))
	assertMemberBudget(t, "budget added", lastTeamMemberPayload(t, requests, "/team/member_update"), true, float64(25))

	planAndApplyTeamMember(t, res, client, state, config("admin"))
	assertMemberBudget(t, "budget removed", lastTeamMemberPayload(t, requests, "/team/member_update"), true, nil)

	planAndApplyTeamMember(t, res, client, nil, config("user", 0))
	assertMemberBudget(t, "create with an explicit zero", lastTeamMemberPayload(t, requests, "/team/member_add"), true, float64(0))
}

// The proxy has the members once /team/member_add succeeds, so a failed read
// afterwards must not fail the create: Terraform taints a failed create, and
// the next apply removes and re-adds the members, which resets their spend.
func newTeamInfoDownServer(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == endpointTeamInfo {
			w.WriteHeader(http.StatusServiceUnavailable)
			w.Write([]byte(`{"error":"unavailable"}`))
			return
		}
		w.Write([]byte(`{"updated_team_memberships":[{"user_id":"user-1","team_id":"team-1"}]}`))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestTeamMemberCreateSucceedsWhenTheReadBackFails(t *testing.T) {
	five := 5.0
	d := teamMemberCreateData(t, &five)
	if err := resourceLiteLLMTeamMemberCreate(d, NewClient(newTeamInfoDownServer(t).URL, "test-key", true)); err != nil {
		t.Fatalf("create failed after the member was added, so Terraform taints it and the next apply deletes and re-adds the member: %v", err)
	}
	if d.Id() != "team-1:user-1" {
		t.Fatalf("resource ID = %q, want team-1:user-1", d.Id())
	}
	if got := d.Get("max_budget_in_team"); got != 5.0 {
		t.Fatalf("max_budget_in_team = %v, want the configured 5 kept in state", got)
	}
}

func TestTeamMemberReadKeepsAnEmptyConfiguredEmail(t *testing.T) {
	d := readTeamMemberFromState(t, teamInfoWithBudget("5"), map[string]string{"user_email": ""})
	if got := d.Get("user_email"); got != "" {
		t.Fatalf("user_email after read = %q, want it left empty so the next plan has no change", got)
	}
}

func TestTeamMemberReadKeepsBudgetWhenTheProxyDoesNotReportIt(t *testing.T) {
	member := `{"team_info":{"members_with_roles":[{"user_id":"user-1","user_email":"user@example.com","role":"admin"}]}`
	for name, body := range map[string]string{
		"no team_memberships":     member + `}`,
		"null team_memberships":   member + `,"team_memberships":null}`,
		"no litellm_budget_table": member + `,"team_memberships":[{"user_id":"user-1"}]}`,
	} {
		t.Run(name, func(t *testing.T) {
			d := readTeamMemberFromState(t, body, map[string]string{
				"max_budget_in_team": "25", memberBudgetConfiguredAttr: "true",
			})
			if got := d.Get("max_budget_in_team"); got != 25.0 {
				t.Errorf("max_budget_in_team after read = %v, want 25 kept because the response does not say what the budget is", got)
			}
			if !d.Get(memberBudgetConfiguredAttr).(bool) {
				t.Errorf("%s turned false, which plans a budget update on every run", memberBudgetConfiguredAttr)
			}
			if got := d.Get("role"); got != "admin" {
				t.Errorf("role = %v, want admin still refreshed from the roster", got)
			}
		})
	}
}

func TestTeamRosterReadGivesUpOnAProxyThatNeverAnswers(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-release
	}))
	t.Cleanup(srv.Close)
	t.Cleanup(func() { close(release) })

	configured := teamRosterTimeout
	teamRosterTimeout = 50 * time.Millisecond
	t.Cleanup(func() { teamRosterTimeout = configured })

	client := NewClient(srv.URL, "test-key", true)
	done := make(chan error, 1)
	go func() {
		_, err := getTeamRoster(client, "team-1")
		done <- err
	}()
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("read returned no error from a proxy that never answered")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("read is still waiting on a proxy that never answers")
	}
}

func TestTeamMemberReadFailsOnAMalformedBudgetTable(t *testing.T) {
	d, err := readTeamMember(t, http.StatusOK, `{"team_info":{"members_with_roles":[{"user_id":"user-1","user_email":"user@example.com","role":"user"}]},
		"team_memberships":[{"user_id":"user-1","litellm_budget_table":{"max_budget":"not a number"}}]}`)
	if err == nil {
		t.Fatal("read should fail on a budget table it cannot decode, instead of storing zero settings as drift")
	}
	if got := d.Get("max_budget_in_team"); got != 25.0 {
		t.Fatalf("max_budget_in_team = %v after a failed read, want 25 kept", got)
	}
}

func TestTeamMemberUpdateOnlyWritesWhenASettingChanged(t *testing.T) {
	res := resourceLiteLLMTeamMember()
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
		{"older state and a changed role", cty.NullVal(cty.Bool), "", "25", map[string]*terraform.ResourceAttrDiff{"role": {Old: "user", New: "admin"}}, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			attrs := map[string]string{
				"team_id": "team-1", "user_id": "user-1", "user_email": "user@example.com", "role": "user", "max_budget_in_team": tc.budget,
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
			d, err := schema.InternalMap(res.Schema).Data(&terraform.InstanceState{ID: "team-1:user-1", Attributes: attrs}, diff)
			if err != nil {
				t.Fatalf("building ResourceData returned error: %v", err)
			}
			if got := countMemberUpdates(t, resourceLiteLLMTeamMemberUpdate, d); got != tc.wantUpdates {
				t.Errorf("member_update calls = %d, want %d", got, tc.wantUpdates)
			}
		})
	}
}
