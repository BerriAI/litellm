package resources

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/litellm/terraform-provider-litellm/internal/fakegateway"
)

func keyGateway(t *testing.T) (*fakegateway.Gateway, *generic) {
	t.Helper()
	g := fakegateway.New()
	t.Cleanup(g.Close)
	g.Rename["keys"] = map[string]string{"owner.service_account_id": "owner_service_account_id"}
	return g, newEngine(t, keySpec, g)
}

func keyConfig() Values {
	return Values{
		"team_id":                  sv("t1"),
		"name":                     sv("ci"),
		"scopes":                   lv("admin:write"),
		"owner_service_account_id": sv("sa1"),
	}
}

func TestKeyCreateIsIdempotentAcrossRetries(t *testing.T) {
	g, r := keyGateway(t)
	g.FailPosts = 1
	vals, diags := r.create(context.Background(), planOf(keySpec, keyConfig()))
	if diags.HasError() {
		t.Fatal(diags)
	}
	if g.Count("keys") != 1 {
		t.Fatalf("%d keys were created", g.Count("keys"))
	}
	posts := writes(g)
	if len(posts) != 2 || posts[0].Header.Get("Idempotency-Key") == "" ||
		posts[0].Header.Get("Idempotency-Key") != posts[1].Header.Get("Idempotency-Key") {
		t.Fatalf("attempts: %+v", posts)
	}
	if vals["secret"].Null || !strings.HasPrefix(vals["secret"].S, "sk-test-secret-") {
		t.Fatalf("secret %+v", vals["secret"])
	}
}

func TestKeyCreateAdoptsTheKeyWhenTheAnswerWasLost(t *testing.T) {
	g, r := keyGateway(t)
	g.AfterStoreFail = 1
	vals, diags := r.create(context.Background(), planOf(keySpec, keyConfig()))
	if diags.HasError() {
		t.Fatal(diags)
	}
	if g.Count("keys") != 1 || vals["id"].S != "id-1" {
		t.Fatalf("%d keys, id %q", g.Count("keys"), vals["id"].S)
	}
	if !vals["secret"].Null {
		t.Fatal("a secret that was never shown is in the state")
	}
	if len(diags.Warnings()) != 1 {
		t.Fatalf("warnings: %v", diags)
	}
}

func TestKeyUpdateSendsIfMatchAndMapsConflictToDiagnostic(t *testing.T) {
	g, r := keyGateway(t)
	ctx := context.Background()
	vals, diags := r.create(ctx, planOf(keySpec, keyConfig()))
	if diags.HasError() {
		t.Fatal(diags)
	}
	plan := cloneVals(vals)
	plan["name"] = sv("ci-2")
	updated, diags := r.update(ctx, plan, vals)
	if diags.HasError() {
		t.Fatal(diags)
	}
	sent := writes(g)
	last := sent[len(sent)-1]
	if last.Method != http.MethodPatch || last.Header.Get("If-Match") != `"1"` || last.Body["name"] != "ci-2" || len(last.Body) != 1 {
		t.Fatalf("update sent %s If-Match %q body %v", last.Method, last.Header.Get("If-Match"), last.Body)
	}
	if updated["version"].I != 2 {
		t.Fatalf("version %d", updated["version"].I)
	}

	g.Bump("keys", vals["id"].S)
	stale := cloneVals(updated)
	stale["name"] = sv("ci-3")
	if _, diags := r.update(ctx, stale, updated); !diags.HasError() ||
		!strings.Contains(diags.Errors()[0].Detail(), "version_conflict") {
		t.Fatalf("a stale version must be a version_conflict diagnostic: %v", diags)
	}
}

func TestKeyResourceMarksPlaintextSensitiveAndNeverReadsItBack(t *testing.T) {
	secret := Schema(keySpec).Attributes["secret"]
	if !secret.IsSensitive() || !secret.IsComputed() || secret.IsRequired() {
		t.Fatal("secret must be a sensitive computed attribute")
	}
	g, r := keyGateway(t)
	ctx := context.Background()
	vals, diags := r.create(ctx, planOf(keySpec, keyConfig()))
	if diags.HasError() {
		t.Fatal(diags)
	}
	created := vals["secret"].S
	// The gateway's view of a key carries a secret field: the read must not take it.
	g.Put("keys", vals["id"].S, map[string]any{"secret": "sk-from-the-view", "name": "ci", "state": "active", "deleted": false})
	next, found, err := r.refresh(ctx, vals)
	if err != nil || !found {
		t.Fatalf("found %v err %v", found, err)
	}
	if next["secret"].S != created {
		t.Fatalf("a read replaced the secret: %q", next["secret"].S)
	}
	imported := cloneVals(next)
	imported["secret"] = Val{Null: true}
	again, _, _ := r.refresh(ctx, imported)
	if !again["secret"].Null {
		t.Fatal("a read of an imported key filled the secret")
	}
	for _, request := range g.Requests() {
		if request.Method == http.MethodGet && strings.Contains(request.Path, "secret") {
			t.Fatal("a read asked for the secret")
		}
	}
}

func TestKeyBlockedAttributeReplacesBlockAction(t *testing.T) {
	g, r := keyGateway(t)
	ctx := context.Background()
	cfg := keyConfig()
	cfg["blocked"] = bv(true)
	vals, diags := r.create(ctx, planOf(keySpec, cfg))
	if diags.HasError() {
		t.Fatal(diags)
	}
	if !vals["blocked"].B {
		t.Fatal("the key is not blocked after create")
	}
	if last := writes(g); last[len(last)-1].Path != "/admin/v1/keys/id-1/block" {
		t.Fatalf("last write %s", last[len(last)-1].Path)
	}
	plan := cloneVals(vals)
	plan["blocked"] = bv(false)
	updated, diags := r.update(ctx, plan, vals)
	if diags.HasError() {
		t.Fatal(diags)
	}
	if updated["blocked"].B {
		t.Fatal("the key is still blocked")
	}
	if last := writes(g); last[len(last)-1].Path != "/admin/v1/keys/id-1/unblock" {
		t.Fatalf("last write %s", last[len(last)-1].Path)
	}
	for _, s := range Specs() {
		if strings.Contains(s.TypeName, "block") {
			t.Errorf("%s is an action resource", s.TypeName)
		}
	}
}

func TestKeyDestroyRevokesAndARevokedKeyIsGone(t *testing.T) {
	g, r := keyGateway(t)
	ctx := context.Background()
	vals, diags := r.create(ctx, planOf(keySpec, keyConfig()))
	if diags.HasError() {
		t.Fatal(diags)
	}
	if err := r.remove(ctx, vals); err != nil {
		t.Fatal(err)
	}
	if last := writes(g); last[len(last)-1].Method != http.MethodPost || last[len(last)-1].Path != "/admin/v1/keys/id-1/revoke" {
		t.Fatalf("destroy sent %+v", last[len(last)-1])
	}
	if _, found, err := r.refresh(ctx, vals); err != nil || found {
		t.Fatalf("found %v err %v", found, err)
	}
}
