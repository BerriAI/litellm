package resources

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/litellm/terraform-provider-litellm/internal/client"
	"github.com/litellm/terraform-provider-litellm/internal/fakegateway"
)

func testClient(t *testing.T, g *fakegateway.Gateway) *client.Client {
	t.Helper()
	c, err := client.New(g.URL(), "test-key", "")
	if err != nil {
		t.Fatal(err)
	}
	c.SetRetryBackoff(time.Millisecond)
	return c
}

func newEngine(t *testing.T, spec *Spec, g *fakegateway.Gateway) *generic {
	t.Helper()
	g.NoIfMatch[strings.TrimPrefix(spec.Path, "/")] = spec.NoIfMatch
	return &generic{spec: spec, c: testClient(t, g)}
}

func sv(s string) Val        { return Val{S: s} }
func bv(b bool) Val          { return Val{B: b} }
func iv(i int64) Val         { return Val{I: i} }
func lv(items ...string) Val { return Val{L: items} }
func jv(text string) Val     { return Val{S: text} }

// planOf is what Terraform hands Create: the configured values, unknown for every attribute the
// gateway fills, null for the rest.
func planOf(spec *Spec, set Values) Values {
	out := Values{}
	for _, a := range spec.AllAttrs() {
		if v, ok := set[a.Name]; ok {
			out[a.Name] = v
			continue
		}
		if _, _, computed := flags(a); computed {
			out[a.Name] = Val{Unknown: true}
		} else {
			out[a.Name] = Val{Null: true}
		}
	}
	return out
}

func writes(g *fakegateway.Gateway) []fakegateway.Request {
	var out []fakegateway.Request
	for _, r := range g.Requests() {
		if r.Method != http.MethodGet {
			out = append(out, r)
		}
	}
	return out
}

func jsonNumber(s string) json.Number { return json.Number(s) }
