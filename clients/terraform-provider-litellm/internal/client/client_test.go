package client_test

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/litellm/terraform-provider-litellm/internal/client"
	"github.com/litellm/terraform-provider-litellm/internal/fakegateway"
)

func newClient(t *testing.T, endpoint string) *client.Client {
	t.Helper()
	c, err := client.New(endpoint, "test-key", "")
	if err != nil {
		t.Fatal(err)
	}
	c.SetRetryBackoff(time.Millisecond)
	return c
}

func TestValidateEndpoint(t *testing.T) {
	good := []string{"https://gw.example.com", "https://gw.example.com:8443/", "http://127.0.0.1:4000", "http://[::1]:4000"}
	bad := []string{"", "http://gw.example.com", "http://localhost:4000", "ftp://gw.example.com", "https://user:pw@gw.example.com", "https://gw.example.com/base", "https://gw.example.com?x=1", "gw.example.com"}
	for _, e := range good {
		if _, err := client.ValidateEndpoint(e); err != nil {
			t.Errorf("%q refused: %v", e, err)
		}
	}
	for _, e := range bad {
		if _, err := client.ValidateEndpoint(e); err == nil {
			t.Errorf("%q accepted", e)
		}
	}
}

func TestNewRefusesAnEmptyKeyAndAnUnreadableCABundle(t *testing.T) {
	if _, err := client.New("https://gw.example.com", " ", ""); err == nil {
		t.Error("empty api key accepted")
	}
	if _, err := client.New("https://gw.example.com", "k", "/nonexistent/ca.pem"); err == nil {
		t.Error("missing CA bundle accepted")
	}
}

func TestPostWithIdempotencyKeyIsRetriedWithTheSameKeyAndCreatesOnce(t *testing.T) {
	g := fakegateway.New()
	defer g.Close()
	g.FailPosts = 2
	c := newClient(t, g.URL())
	key, err := client.NewIdempotencyKey("team", map[string]any{"name": "a"})
	if err != nil {
		t.Fatal(err)
	}
	res, err := c.Do(context.Background(), http.MethodPost, "/teams", client.Opts{Body: map[string]any{"name": "a"}, IdempotencyKey: key})
	if err != nil {
		t.Fatal(err)
	}
	if res.Body["id"] == nil || g.Count("teams") != 1 {
		t.Fatalf("answer %v, %d teams", res.Body, g.Count("teams"))
	}
	var keys []string
	for _, r := range g.Requests() {
		keys = append(keys, r.Header.Get("Idempotency-Key"))
	}
	if len(keys) != 3 || keys[0] != key || keys[1] != key || keys[2] != key {
		t.Fatalf("attempts carried keys %v", keys)
	}
}

func TestPostWithoutIdempotencyKeyIsNotRetried(t *testing.T) {
	g := fakegateway.New()
	defer g.Close()
	g.FailPosts = 1
	c := newClient(t, g.URL())
	_, err := c.Do(context.Background(), http.MethodPost, "/teams", client.Opts{Body: map[string]any{"name": "a"}})
	if err == nil || len(g.Requests()) != 1 {
		t.Fatalf("err %v after %d requests", err, len(g.Requests()))
	}
}

func TestIdempotencyKeysDifferBetweenCallsOfTheSameBody(t *testing.T) {
	body := map[string]any{"name": "a"}
	a, _ := client.NewIdempotencyKey("team", body)
	b, _ := client.NewIdempotencyKey("team", body)
	if a == b || !strings.HasPrefix(a, "tf-") || len(a) > 255 {
		t.Fatalf("keys %q %q", a, b)
	}
}

func TestErrorEnvelopeIsParsedAndTheBodyIsNotEchoed(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusConflict)
		fmt.Fprint(w, `{"error":{"code":"version_conflict","message":"the resource changed since it was read","details":{"x":1}},"leak":"sk-secret"}`)
	}))
	defer srv.Close()
	_, err := newClient(t, srv.URL).Do(context.Background(), http.MethodPatch, "/teams/a", client.Opts{IfMatch: `"1"`})
	var apiErr *client.APIError
	if !errors.As(err, &apiErr) || apiErr.Status != 409 || apiErr.Code != "version_conflict" {
		t.Fatalf("err %v", err)
	}
	if strings.Contains(err.Error(), "sk-secret") {
		t.Fatal("the error echoes the body")
	}
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprint(w, "sk-secret in plain text")
	}))
	defer srv2.Close()
	_, err = newClient(t, srv2.URL).Do(context.Background(), http.MethodGet, "/teams", client.Opts{})
	if err == nil || strings.Contains(err.Error(), "sk-secret") {
		t.Fatalf("err %v", err)
	}
}

func TestCredentialIsNotSentToARedirectTarget(t *testing.T) {
	var reached bool
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { reached = true }))
	defer other.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, other.URL+"/steal", http.StatusFound)
	}))
	defer srv.Close()
	if _, err := newClient(t, srv.URL).Do(context.Background(), http.MethodGet, "/teams", client.Opts{}); err == nil {
		t.Fatal("a redirect answer is not a success")
	}
	if reached {
		t.Fatal("the client followed the redirect")
	}
}

func TestListAllFollowsTheCursorThroughEveryPage(t *testing.T) {
	g := fakegateway.New()
	defer g.Close()
	g.PageSize = 2
	for i := 0; i < 5; i++ {
		g.Put("teams", fmt.Sprintf("t%d", i), map[string]any{"name": "n"})
	}
	items, err := newClient(t, g.URL()).ListAll(context.Background(), "/teams", nil)
	if err != nil || len(items) != 5 {
		t.Fatalf("%d items, err %v", len(items), err)
	}
}

func TestVersionPrefersTheETagAndFallsBackToTheBody(t *testing.T) {
	g := fakegateway.New()
	defer g.Close()
	g.Put("teams", "a", map[string]any{"name": "n"})
	res, err := newClient(t, g.URL()).Do(context.Background(), http.MethodGet, "/teams/a", client.Opts{})
	if err != nil {
		t.Fatal(err)
	}
	if v, ok := res.Version(); !ok || v != 1 || res.ETag != `"1"` {
		t.Fatalf("version %d %v etag %q", v, ok, res.ETag)
	}
	if v, ok := (&client.Response{Body: map[string]any{"version": res.Body["version"]}}).Version(); !ok || v != 1 {
		t.Fatalf("body version %d %v", v, ok)
	}
}
