package litellm

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/iotest"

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
		{"member removed from the team", http.StatusOK, `{"team_info":{"members_with_roles":[{"user_id":"user-2","user_email":"other@example.com","role":"user"}]},"team_memberships":[]}`},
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

func TestTeamMemberReadFallsBackToEmailWhenTheProxyStoredAnotherID(t *testing.T) {
	d, err := readTeamMember(t, http.StatusOK, `{"team_info":{"members_with_roles":[
		{"user_id":"stored-id","user_email":"USER@example.com","role":"admin"}
	]},"team_memberships":[]}`)
	if err != nil {
		t.Fatalf("read failed: %v", err)
	}
	if d.Id() == "" || d.Get("role") != "admin" || d.Get("user_id") != "stored-id" {
		t.Fatalf("ID = %q, role = %v, user_id = %v, want the member matched by email and its stored ID in state", d.Id(), d.Get("role"), d.Get("user_id"))
	}
}

func TestTeamMemberReadRefreshesAnExplicitZeroBudget(t *testing.T) {
	srv := newTeamInfoServer(t, "team 1", http.StatusOK, `{"team_info":{"members_with_roles":[
		{"user_id":"user-1","user_email":"user@example.com","role":"user"}
	]},"team_memberships":[{"user_id":"user-1","litellm_budget_table":{"max_budget":5}}]}`)
	defer srv.Close()

	d := resourceLiteLLMTeamMember().Data(&terraform.InstanceState{
		ID: "team 1:user-1",
		Attributes: map[string]string{
			"team_id": "team 1", "user_id": "user-1", "user_email": "user@example.com", "role": "user", "max_budget_in_team": "0",
		},
		RawState: cty.ObjectVal(map[string]cty.Value{
			"id":                 cty.StringVal("team 1:user-1"),
			"team_id":            cty.StringVal("team 1"),
			"user_id":            cty.StringVal("user-1"),
			"user_email":         cty.StringVal("user@example.com"),
			"role":               cty.StringVal("user"),
			"max_budget_in_team": cty.NumberIntVal(0),
		}),
	})
	if err := resourceLiteLLMTeamMemberRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	if got := d.Get("max_budget_in_team"); got != 5.0 {
		t.Fatalf("max_budget_in_team after read = %v, want the proxy budget of 5 because the configuration sets an explicit 0", got)
	}
}
