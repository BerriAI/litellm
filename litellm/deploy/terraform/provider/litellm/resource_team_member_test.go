package litellm

import (
	"context"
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

type teamMemberRequest struct {
	path    string
	payload map[string]interface{}
}

func newTeamMemberRecordingClient(t *testing.T) (*Client, *[]teamMemberRequest) {
	t.Helper()
	var requests []teamMemberRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var payload map[string]interface{}
		json.Unmarshal(raw, &payload)
		requests = append(requests, teamMemberRequest{path: r.URL.Path, payload: payload})
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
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
