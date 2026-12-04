package resources

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/litellm/terraform-provider-litellm/internal/client"
)

// subGateway serves the four versioned child routes of the model-group and access-group routes:
// each keeps its own body and version, answers GET in the shape of the real view, and requires
// If-Match on PUT.
type subGateway struct {
	mu       sync.Mutex
	versions map[string]int
	bodies   map[string]map[string]any
	puts     []http.Header
	paths    []string
}

func (g *subGateway) handler(w http.ResponseWriter, r *http.Request) {
	g.mu.Lock()
	defer g.mu.Unlock()
	rest := strings.TrimPrefix(r.URL.Path, "/admin/v1")
	g.paths = append(g.paths, r.Method+" "+rest)
	w.Header().Set("Content-Type", "application/json")
	key := rest
	if strings.HasSuffix(rest, "/members") || strings.HasPrefix(rest, "/access-groups/") {
		key = "/access-groups/" + strings.Split(rest, "/")[2]
	}
	if g.versions[key] == 0 {
		g.versions[key] = 1
		g.bodies[key] = map[string]any{}
	}
	switch r.Method {
	case http.MethodPut:
		g.puts = append(g.puts, r.Header.Clone())
		if strings.Trim(r.Header.Get("If-Match"), `"`) != json.Number(itoa(g.versions[key])).String() {
			w.WriteHeader(http.StatusConflict)
			_, _ = w.Write([]byte(`{"error":{"code":"version_conflict","message":"the resource changed since it was read","details":{}}}`))
			return
		}
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		g.bodies[key] = body
		g.versions[key]++
		_ = json.NewEncoder(w).Encode(map[string]any{"version": g.versions[key]})
	default:
		view := map[string]any{"version": g.versions[key]}
		body := g.bodies[key]
		switch {
		case strings.HasSuffix(rest, "/routing-policy"):
			view["routing_policy"] = body
		case strings.HasSuffix(rest, "/cache-policy"):
			view["cache_policy"] = body
		default:
			for k, v := range body {
				view[k] = v
			}
		}
		w.Header().Set("ETag", `"`+itoa(g.versions[key])+`"`)
		_ = json.NewEncoder(w).Encode(view)
	}
}

func itoa(i int) string {
	b, _ := json.Marshal(i)
	return string(b)
}

func subEngine(t *testing.T, spec *Spec) (*generic, *subGateway) {
	t.Helper()
	g := &subGateway{versions: map[string]int{}, bodies: map[string]map[string]any{}}
	srv := httptest.NewServer(http.HandlerFunc(g.handler))
	t.Cleanup(srv.Close)
	c, err := client.New(srv.URL, "test-key", "")
	if err != nil {
		t.Fatal(err)
	}
	c.SetRetryBackoff(time.Millisecond)
	return &generic{spec: spec, c: c}, g
}

func TestModelGroupPoliciesAreVersionedChildResources(t *testing.T) {
	cases := []struct {
		spec   *Spec
		parent string
		cfg    Values
		update string
		to     Val
		route  string
	}{
		{modelGroupFallbacksSpec, "model_group_id", Values{"general": lv("b"), "context_window": lv(), "content_policy": lv()}, "general", lv("b", "c"), "/model-groups/mg1/fallbacks"},
		{modelGroupRoutingPolicySpec, "model_group_id", Values{"policy_json": jv(`{"strategy":"latency"}`)}, "policy_json", jv(`{"strategy":"cost"}`), "/model-groups/mg1/routing-policy"},
		{modelGroupCachePolicySpec, "model_group_id", Values{"enabled": bv(true), "ttl_s": iv(60)}, "ttl_s", iv(120), "/model-groups/mg1/cache-policy"},
		{accessGroupMembersSpec, "access_group_id", Values{"model_group_ids": lv("mg1"), "mcp_server_ids": lv()}, "mcp_server_ids", lv("s1"), "/access-groups/mg1/members"},
	}
	for _, tc := range cases {
		t.Run(tc.spec.TypeName, func(t *testing.T) {
			r, g := subEngine(t, tc.spec)
			cfg := Values{tc.parent: sv("mg1")}
			for k, v := range tc.cfg {
				cfg[k] = v
			}
			ctx := context.Background()
			vals, diags := r.create(ctx, planOf(tc.spec, cfg))
			if diags.HasError() {
				t.Fatalf("create: %v", diags)
			}
			if vals["id"].S != "mg1" || vals["version"].I != 2 {
				t.Fatalf("id %q version %d (a PUT after the read of version 1)", vals["id"].S, vals["version"].I)
			}
			if len(g.puts) != 1 || g.puts[0].Get("If-Match") != `"1"` {
				t.Fatalf("PUT headers %v", g.puts)
			}
			found := false
			for _, p := range g.paths {
				found = found || p == "PUT "+tc.route
			}
			if !found {
				t.Fatalf("paths %v, want PUT %s", g.paths, tc.route)
			}
			plan := cloneVals(vals)
			plan[tc.update] = tc.to
			updated, diags := r.update(ctx, plan, vals)
			if diags.HasError() {
				t.Fatalf("update: %v", diags)
			}
			if !updated[tc.update].equal(tc.to) || updated["version"].I != 3 {
				t.Fatalf("after update %+v version %d", updated[tc.update], updated["version"].I)
			}
			if g.puts[1].Get("If-Match") != `"2"` {
				t.Fatalf("update If-Match %q", g.puts[1].Get("If-Match"))
			}
			stale := cloneVals(updated)
			stale["version"] = iv(1)
			stale[tc.update] = tc.cfg[tc.update]
			if _, diags := r.update(ctx, stale, stale); !diags.HasError() || !strings.Contains(diags.Errors()[0].Detail(), "version_conflict") {
				t.Fatalf("a stale version must conflict: %v", diags)
			}
		})
	}
}
