package litellm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

func TestMCPServerOAuthRequestsAndReadBack(t *testing.T) {
	fields := map[string]interface{}{
		"issuer": "https://id.example.com", "authorization_url": "https://id.example.com/authorize",
		"token_url": "https://id.example.com/token", "registration_url": "https://id.example.com/register",
		"oauth2_flow": "client_credentials", "token_exchange_endpoint": "https://id.example.com/exchange",
		"audience": "api", "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
		"token_exchange_profile": "custom",
	}
	credentials := map[string]interface{}{
		"scopes": []interface{}{"read", "write"}, "token_endpoint_auth_method": "client_secret_basic",
		"upstream_resource": "https://api.example.com", "client_private_key_id": "key-1",
		"client_assertion_signing_alg": "RS256", "id_jag_resource_token_endpoint": "https://resource.example.com/token",
		"id_jag_resource": "resource", "id_jag_resource_client_id": "resource-client", "id_jag_subject_source": "refresh_token",
	}
	for _, operation := range []string{"create", "update"} {
		t.Run(operation, func(t *testing.T) {
			config := map[string]interface{}{"server_name": "crm", "url": "https://mcp.example.com", "transport": "http", "auth_type": "oauth2"}
			for k, v := range fields {
				config[k] = v
			}
			for k, v := range credentials {
				config[k] = v
			}
			config["client_private_key_wo"] = "private-key-fixture"
			config["client_private_key_wo_version"] = 1
			config["id_jag_resource_client_secret_wo"] = "resource-secret-fixture"
			config["id_jag_resource_client_secret_wo_version"] = 1
			calls := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				var body map[string]interface{}
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				for k, v := range fields {
					if body[k] != v {
						t.Errorf("%s request lost %s: %v", operation, k, body[k])
					}
				}
				got, _ := body["credentials"].(map[string]interface{})
				for k, v := range credentials {
					if !reflect.DeepEqual(got[k], v) {
						t.Errorf("credential %s: got %v want %v", k, got[k], v)
					}
				}
				if got["client_private_key"] != "private-key-fixture" || got["id_jag_resource_client_secret"] != "resource-secret-fixture" {
					t.Error("write-only credentials missing")
				}
				body["server_id"] = "srv-1"
				body["credentials"] = map[string]interface{}{"scopes": []string{"read", "write"}, "upstream_resource": "https://api.example.com", "client_private_key": "must-not-persist", "id_jag_resource_client_secret": "must-not-persist"}
				json.NewEncoder(w).Encode(body)
			}))
			defer srv.Close()
			res := resourceLiteLLMMCPServer()
			delete(config, "client_private_key_wo")
			delete(config, "id_jag_resource_client_secret_wo")
			var prior *terraform.InstanceState
			if operation == "update" {
				initial := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
					"server_name": "crm", "url": "https://mcp.example.com", "transport": "http", "auth_type": "oauth2",
				})
				initial.SetId("srv-1")
				prior = initial.State()
			}
			diff, err := res.Diff(context.Background(), prior, terraform.NewResourceConfigRaw(config), nil)
			if err != nil {
				t.Fatal(err)
			}
			diff.RawConfig = cty.ObjectVal(map[string]cty.Value{
				"client_private_key_wo":            cty.StringVal("private-key-fixture"),
				"id_jag_resource_client_secret_wo": cty.StringVal("resource-secret-fixture"),
			})
			d, err := schema.InternalMap(res.Schema).Data(prior, diff)
			if err != nil {
				t.Fatal(err)
			}
			client := NewClient(srv.URL, "test-key", true)
			if operation == "create" {
				err = resourceLiteLLMMCPServerCreate(d, client)
			} else {
				d.SetId("srv-1")
				err = resourceLiteLLMMCPServerUpdate(d, client)
			}
			if err != nil {
				t.Fatal(err)
			}
			if calls == 0 {
				t.Fatal("no request received")
			}
			for k, v := range fields {
				if d.Get(k) != v {
					t.Errorf("read-back lost %s", k)
				}
			}
			if !reflect.DeepEqual(d.Get("scopes"), credentials["scopes"]) || d.Get("upstream_resource") != credentials["upstream_resource"] {
				t.Fatal("credential read-back missing")
			}
			state, _ := json.Marshal(d.State().Attributes)
			if strings.Contains(string(state), "private-key-fixture") || strings.Contains(string(state), "resource-secret-fixture") || strings.Contains(string(state), "must-not-persist") {
				t.Fatal("secret persisted in state")
			}
		})
	}
}

func TestMCPServerOAuthUpdatePreservesOmittedAndClearsExplicit(t *testing.T) {
	for _, changed := range []string{"issuer", "url", "auth_type", "description", "omit_token_url", "omit_scopes", "scopes", "client_secret_wo_version", "token_endpoint_auth_method", "client_private_key_id", "client_assertion_signing_alg", "id_jag_resource_token_endpoint", "id_jag_resource", "id_jag_resource_client_id", "id_jag_subject_source"} {
		t.Run(changed, func(t *testing.T) {
			res := resourceLiteLLMMCPServer()
			config := map[string]interface{}{"server_name": "crm", "url": "https://mcp.example.com", "transport": "http", "auth_type": "oauth2", "issuer": "https://id.example.com", "token_url": "https://id.example.com/token", "authorization_url": "https://id.example.com/auth", "registration_url": "https://id.example.com/register", "client_id": "client", "scopes": []interface{}{"read"}, "upstream_resource": "api"}
			credentialStrings := map[string]interface{}{
				"upstream_resource": "api", "token_endpoint_auth_method": "client_secret_basic",
				"client_private_key_id": "key", "client_assertion_signing_alg": "RS256",
				"id_jag_resource_token_endpoint": "https://resource.example.com/token",
				"id_jag_resource":                "api", "id_jag_resource_client_id": "resource-client",
				"id_jag_subject_source": "refresh_token",
			}
			for field, value := range credentialStrings {
				config[field] = value
			}
			config["oauth2_flow"] = "client_credentials"
			config["audience"] = "unmanaged-audience"
			config["client_secret_wo_version"] = 1
			config["client_private_key_wo_version"] = 1
			prior := schema.TestResourceDataRaw(t, res.Schema, config)
			prior.SetId("srv-1")
			delete(config, "audience")
			if changed == "issuer" || changed == "url" {
				config[changed] = "https://new.example.com"
			} else if changed == "auth_type" {
				config[changed] = "oauth2_id_jag"
			} else if changed == "description" {
				config[changed] = "new description"
			} else if strings.HasPrefix(changed, "omit_") {
				delete(config, strings.TrimPrefix(changed, "omit_"))
				config["description"] = "new description"
			} else if changed == "scopes" {
				config[changed] = []interface{}{}
			} else if changed == "client_secret_wo_version" {
				config[changed] = 2
			} else {
				delete(config, changed)
			}
			diff, err := res.Diff(context.Background(), prior.State(), terraform.NewResourceConfigRaw(config), nil)
			if err != nil {
				t.Fatal(err)
			}
			rawConfig := map[string]cty.Value{
				"client_secret_wo":      cty.StringVal("client-secret-fixture"),
				"client_private_key_wo": cty.StringVal("private-key-fixture"),
			}
			for field, value := range config {
				if s, ok := value.(string); ok {
					rawConfig[field] = cty.StringVal(s)
				}
			}
			if changed != "omit_scopes" && changed != "scopes" {
				rawConfig["scopes"] = cty.ListVal([]cty.Value{cty.StringVal("read")})
			}
			diff.RawConfig = cty.ObjectVal(rawConfig)
			d, err := schema.InternalMap(res.Schema).Data(prior.State(), diff)
			if err != nil {
				t.Fatal(err)
			}
			calls := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				var body map[string]interface{}
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				creds, _ := body["credentials"].(map[string]interface{})
				if changed == "client_secret_wo_version" || changed == "auth_type" {
					if creds["client_secret"] != "client-secret-fixture" || creds["client_id"] != "client" {
						t.Error("secret rotation must send the OAuth client and its updated secret")
					}
				} else {
					if _, clientPresent := creds["client_id"]; clientPresent {
						t.Error("update replayed an unchanged OAuth client")
					}
					if _, secretPresent := creds["client_secret"]; secretPresent {
						t.Error("update replayed an unchanged OAuth secret")
					}
				}
				if changed == "url" || changed == "issuer" || changed == "auth_type" {
					if body["preserve_explicit_oauth_settings"] != true ||
						body["issuer"] != config["issuer"] || body["oauth2_flow"] != "client_credentials" ||
						body["token_url"] != config["token_url"] {
						t.Errorf("%s edit dropped explicitly configured OAuth settings", changed)
					}
					if _, present := body["audience"]; present {
						t.Errorf("%s edit replayed unmanaged OAuth settings", changed)
					}
					if creds["token_endpoint_auth_method"] != "client_secret_basic" {
						t.Errorf("%s edit dropped the configured token authentication method", changed)
					}
				}
				if changed == "auth_type" {
					scopes, ok := creds["scopes"].([]interface{})
					if !ok || len(scopes) != 1 || scopes[0] != "read" ||
						creds["client_private_key"] != "private-key-fixture" {
						t.Error("auth type switch dropped configured scopes or private key")
					}
				} else if _, present := creds["client_private_key"]; present {
					t.Error("update replayed an unchanged private key")
				}
				if changed == "issuer" && body["issuer"] != config["issuer"] {
					t.Error("issuer edit did not send the new issuer")
				}
				if changed == "omit_token_url" {
					if _, present := body["token_url"]; present {
						t.Error("update changed an omitted token URL")
					}
				}
				if changed == "omit_scopes" {
					if _, present := creds["scopes"]; present {
						t.Error("update changed omitted scopes")
					}
				}
				if _, clearingCredential := credentialStrings[changed]; clearingCredential {
					if value, present := creds[changed]; !present || value != nil {
						t.Errorf("removed credential %s must be explicit null", changed)
					}
				}
				if changed == "scopes" {
					if v, ok := creds["scopes"].([]interface{}); !ok || len(v) != 0 {
						t.Error("scopes were not cleared")
					}
				}
				body["server_id"] = "srv-1"
				json.NewEncoder(w).Encode(body)
			}))
			defer srv.Close()
			if err := resourceLiteLLMMCPServerUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatal(err)
			}
			if calls != 1 {
				t.Fatalf("got %d PUTs, want 1", calls)
			}
		})
	}
}

func TestMCPServerOAuthClearsWriteOnlySecrets(t *testing.T) {
	res := resourceLiteLLMMCPServer()
	config := map[string]interface{}{"server_name": "crm", "url": "https://mcp.example.com", "transport": "http", "auth_type": "oauth2", "client_id": "client"}
	prior := schema.TestResourceDataRaw(t, res.Schema, config)
	prior.SetId("srv-1")
	prior.Set("client_private_key_wo_version", 1)
	prior.Set("id_jag_resource_client_secret_wo_version", 1)
	diff, err := res.Diff(context.Background(), prior.State(), terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatal(err)
	}
	d, err := schema.InternalMap(res.Schema).Data(prior.State(), diff)
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]interface{}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		credentials, _ := body["credentials"].(map[string]interface{})
		for _, field := range []string{"client_private_key", "id_jag_resource_client_secret"} {
			if value, present := credentials[field]; !present || value != nil {
				t.Errorf("removed write-only credential %s must be explicit null", field)
			}
		}
		body["server_id"] = "srv-1"
		json.NewEncoder(w).Encode(body)
	}))
	defer srv.Close()
	if err := resourceLiteLLMMCPServerUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatal(err)
	}
}

func TestMCPServerDeleteAcceptsFullSuccessRange(t *testing.T) {
	tests := []struct {
		name       string
		statusCode int
		wantErr    bool
	}{
		{name: "200 OK", statusCode: http.StatusOK, wantErr: false},
		{name: "202 Accepted", statusCode: http.StatusAccepted, wantErr: false},
		{name: "404 Not Found", statusCode: http.StatusNotFound, wantErr: true},
		{name: "500 Internal Server Error", statusCode: http.StatusInternalServerError, wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tt.statusCode)
			}))
			defer srv.Close()

			d := schema.TestResourceDataRaw(t, resourceLiteLLMMCPServer().Schema, map[string]interface{}{
				"server_name": "gh",
				"transport":   "stdio",
				"command":     "npx",
			})
			d.SetId("srv-1")

			client := NewClient(srv.URL, "test-key", true)
			err := resourceLiteLLMMCPServerDelete(d, client)

			if tt.wantErr {
				if err == nil {
					t.Fatalf("resourceLiteLLMMCPServerDelete returned no error for status %d", tt.statusCode)
				}
				return
			}

			if err != nil {
				t.Fatalf("resourceLiteLLMMCPServerDelete returned unexpected error: %v", err)
			}
			if d.Id() != "" {
				t.Errorf("resource ID not cleared after successful delete, got %q", d.Id())
			}
		})
	}
}

func TestMCPServerReadDoesNotPersistServerEnv(t *testing.T) {
	d := schema.TestResourceDataRaw(t, resourceLiteLLMMCPServer().Schema, map[string]interface{}{
		"server_name": "gh",
		"transport":   "stdio",
		"command":     "npx",
		"env": map[string]interface{}{
			"GITHUB_TOKEN": "from-config",
		},
	})
	d.SetId("srv-1")

	resp := &MCPServerResponse{
		ServerID:   "srv-1",
		ServerName: "gh",
		Transport:  "stdio",
		Command:    "npx",
		Env: map[string]string{
			"GITHUB_TOKEN": "raw-from-server",
			"DB_PASSWORD":  "leaked-secret",
		},
	}
	if err := updateSchemaFromResponse(d, resp); err != nil {
		t.Fatalf("updateSchemaFromResponse failed: %v", err)
	}

	got := d.Get("env").(map[string]interface{})
	if got["GITHUB_TOKEN"] != "from-config" {
		t.Fatalf("config env overwritten by server response: %v", got)
	}
	if _, leaked := got["DB_PASSWORD"]; leaked {
		t.Fatalf("server-returned env var persisted into state: %v", got)
	}
	if d.Get("server_name").(string) != "gh" {
		t.Fatalf("read did not populate non-sensitive fields")
	}
}

func TestMCPServerCreateSendsWriteOnlyCredentials(t *testing.T) {
	var created map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/mcp/server" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&created); err != nil {
			t.Errorf("decode create payload: %v", err)
		}
		w.Write([]byte(`{"server_id":"srv-1","server_name":"crm","url":"https://mcp.example.com","transport":"http","auth_type":"oauth2"}`))
	}))
	defer srv.Close()

	d := resourceLiteLLMMCPServer().Data(&terraform.InstanceState{
		Attributes: map[string]string{
			"server_name":              "crm",
			"url":                      "https://mcp.example.com",
			"transport":                "http",
			"auth_type":                "oauth2",
			"client_id":                "client-123",
			"client_secret_wo_version": "1",
		},
		RawConfig: cty.ObjectVal(map[string]cty.Value{
			"client_secret_wo": cty.StringVal("secret-only-in-config"),
		}),
	})

	if err := resourceLiteLLMMCPServerCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	creds, ok := created["credentials"].(map[string]interface{})
	if !ok {
		t.Fatalf("expected credentials object in create payload, got %v", created)
	}
	if creds["client_id"] != "client-123" || creds["client_secret"] != "secret-only-in-config" {
		t.Fatalf("client_id/client_secret_wo not sent to the proxy, got %v", creds)
	}
	if _, present := creds["auth_value"]; present {
		t.Fatalf("auth_value must be omitted when auth_value_wo is unset, got %v", creds)
	}
	if d.Id() != "srv-1" {
		t.Fatalf("expected id srv-1, got %q", d.Id())
	}
}

func TestMCPServerUpdateSendsBearerAuthValue(t *testing.T) {
	var updated map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPut {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&updated); err != nil {
			t.Errorf("decode update payload: %v", err)
		}
		w.Write([]byte(`{"server_id":"srv-1","server_name":"crm","url":"https://mcp.example.com","transport":"http","auth_type":"bearer_token"}`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMMCPServer().Schema, map[string]interface{}{
		"server_name":           "crm",
		"url":                   "https://mcp.example.com",
		"transport":             "http",
		"auth_type":             "bearer_token",
		"auth_value_wo":         "rotated-token",
		"auth_value_wo_version": 2,
	})
	d.SetId("srv-1")

	if err := resourceLiteLLMMCPServerUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	creds, ok := updated["credentials"].(map[string]interface{})
	if !ok || creds["auth_value"] != "rotated-token" {
		t.Fatalf("auth_value_wo not sent on update, got %v", updated["credentials"])
	}
}

func TestMCPServerRequestOmitsCredentialsWhenNoneConfigured(t *testing.T) {
	d := schema.TestResourceDataRaw(t, resourceLiteLLMMCPServer().Schema, map[string]interface{}{
		"server_name": "plain",
		"url":         "https://mcp.example.com",
		"transport":   "http",
	})
	body, err := json.Marshal(buildMCPServerRequest(d))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(body), "credentials") {
		t.Fatalf("request must not carry an empty credentials object, got %s", body)
	}
}

func TestMCPServerSchemaWriteOnlyCredentialRules(t *testing.T) {
	base := map[string]interface{}{"server_name": "crm", "url": "https://mcp.example.com", "transport": "http"}
	cases := map[string]struct {
		extra   map[string]interface{}
		wantErr bool
	}{
		"private key without version":             {extra: map[string]interface{}{"client_private_key_wo": "key"}, wantErr: true},
		"resource client secret without version":  {extra: map[string]interface{}{"id_jag_resource_client_secret_wo": "secret"}, wantErr: true},
		"invalid flow":                            {extra: map[string]interface{}{"oauth2_flow": "implicit"}, wantErr: true},
		"unsupported token authentication method": {extra: map[string]interface{}{"token_endpoint_auth_method": "private_key_jwt"}, wantErr: true},
		"oauth2 client secret with id and version": {
			extra:   map[string]interface{}{"auth_type": "oauth2", "client_id": "c", "client_secret_wo": "s", "client_secret_wo_version": 1},
			wantErr: false,
		},
		"client secret without client_id": {
			extra:   map[string]interface{}{"auth_type": "oauth2", "client_secret_wo": "s", "client_secret_wo_version": 1},
			wantErr: true,
		},
		"auth value without version": {
			extra:   map[string]interface{}{"auth_type": "bearer_token", "auth_value_wo": "t"},
			wantErr: true,
		},
		"legacy bearer still accepted": {
			extra:   map[string]interface{}{"auth_type": "bearer"},
			wantErr: false,
		},
		"aws secret access key without version": {
			extra:   map[string]interface{}{"auth_type": "aws_sigv4", "aws_secret_access_key_wo": "aws-secret-fixture"},
			wantErr: true,
		},
		"aws session token without version": {
			extra:   map[string]interface{}{"auth_type": "aws_sigv4", "aws_session_token_wo": "aws-session-fixture"},
			wantErr: true,
		},
		"aws secret access key with version": {
			extra:   map[string]interface{}{"auth_type": "aws_sigv4", "aws_access_key_id": "aws-key-id-fixture", "aws_secret_access_key_wo": "aws-secret-fixture", "aws_secret_access_key_wo_version": 1},
			wantErr: false,
		},
		"aws session token with version": {
			extra:   map[string]interface{}{"auth_type": "aws_sigv4", "aws_session_token_wo": "aws-session-fixture", "aws_session_token_wo_version": 1},
			wantErr: false,
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			raw := map[string]interface{}{}
			for k, v := range base {
				raw[k] = v
			}
			for k, v := range tc.extra {
				raw[k] = v
			}
			diags := resourceLiteLLMMCPServer().Validate(terraform.NewResourceConfigRaw(raw))
			if diags.HasError() != tc.wantErr {
				t.Fatalf("wantErr=%v, got diags %v", tc.wantErr, diags)
			}
		})
	}
}

func TestMCPServerReadProducesStablePlan(t *testing.T) {
	const responseWithoutModeledMCPInfo = `{"alias":"lit9695_proof","approval_status":"active","args":[],"auth_type":"none","command":null,"created_at":"2026-10-15T22:48:21.530000Z","created_by":"default_user_id","credentials":null,"description":null,"env":{},"mcp_access_groups":[],"mcp_info":{"is_public":false,"is_public_explicit":false},"server_id":"dc577aa3-22ac-4fdf-a56b-f6c40e35c389","server_name":"lit9695_proof","status":"unknown","transport":"http","updated_at":"2026-10-15T22:48:21.530000Z","updated_by":"default_user_id","url":"https://mcp.example.com/mcp"}`
	responseWithLogoURL := strings.Replace(
		responseWithoutModeledMCPInfo,
		`"mcp_info":{"is_public":false,"is_public_explicit":false}`,
		`"mcp_info":{"is_public":false,"is_public_explicit":false,"logo_url":"https://x/logo.png"}`,
		1,
	)
	if responseWithLogoURL == responseWithoutModeledMCPInfo {
		t.Fatal("failed to add logo_url to MCP info response")
	}

	cases := []struct {
		name               string
		config             map[string]interface{}
		response           string
		wantEmptyDiff      bool
		wantChangedKey     string
		wantAlias          string
		wantSpecVersion    string
		wantMCPInfoLogoURL string
	}{
		{
			name: "minimal config",
			config: map[string]interface{}{
				"server_name": "lit9695_proof",
				"url":         "https://mcp.example.com/mcp",
				"transport":   "http",
			},
			response:        responseWithoutModeledMCPInfo,
			wantEmptyDiff:   true,
			wantAlias:       "lit9695_proof",
			wantSpecVersion: "2024-11-05",
		},
		{
			name: "configured spec version",
			config: map[string]interface{}{
				"server_name":  "lit9695_proof",
				"url":          "https://mcp.example.com/mcp",
				"transport":    "http",
				"spec_version": "2025-03-26",
			},
			response:        responseWithoutModeledMCPInfo,
			wantEmptyDiff:   true,
			wantSpecVersion: "2025-03-26",
		},
		{
			name: "configured alias drift remains visible",
			config: map[string]interface{}{
				"server_name": "lit9695_proof",
				"alias":       "custom",
				"url":         "https://mcp.example.com/mcp",
				"transport":   "http",
			},
			response:       responseWithoutModeledMCPInfo,
			wantChangedKey: "alias",
		},
		{
			name: "configured MCP info drift remains visible",
			config: map[string]interface{}{
				"server_name": "lit9695_proof",
				"url":         "https://mcp.example.com/mcp",
				"transport":   "http",
				"mcp_info": []interface{}{
					map[string]interface{}{"logo_url": "https://x/logo.png"},
				},
			},
			response:       responseWithoutModeledMCPInfo,
			wantChangedKey: "mcp_info",
		},
		{
			name: "modeled MCP info is retained",
			config: map[string]interface{}{
				"server_name": "lit9695_proof",
				"url":         "https://mcp.example.com/mcp",
				"transport":   "http",
				"mcp_info": []interface{}{
					map[string]interface{}{"logo_url": "https://x/logo.png"},
				},
			},
			response:           responseWithLogoURL,
			wantEmptyDiff:      true,
			wantMCPInfoLogoURL: "https://x/logo.png",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost && r.Method != http.MethodGet {
					t.Errorf("unexpected request method: %s", r.Method)
					w.WriteHeader(http.StatusNotFound)
					return
				}
				if r.URL.Path != "/v1/mcp/server" && r.URL.Path != "/v1/mcp/server/dc577aa3-22ac-4fdf-a56b-f6c40e35c389" {
					t.Errorf("unexpected request path: %s", r.URL.Path)
					w.WriteHeader(http.StatusNotFound)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(tc.response))
			}))
			defer server.Close()

			resource := resourceLiteLLMMCPServer()
			d := schema.TestResourceDataRaw(t, resource.Schema, tc.config)
			client := NewClient(server.URL, "test-key", true)
			if err := resourceLiteLLMMCPServerCreate(d, client); err != nil {
				t.Fatalf("create failed: %v", err)
			}
			if err := resourceLiteLLMMCPServerRead(d, client); err != nil {
				t.Fatalf("read failed: %v", err)
			}

			diff, err := resource.Diff(context.Background(), d.State(), terraform.NewResourceConfigRaw(tc.config), nil)
			if err != nil {
				t.Fatalf("plan diff failed: %v", err)
			}
			if tc.wantEmptyDiff {
				if diff != nil && !diff.Empty() {
					t.Fatalf("expected empty plan diff, got %v", diff.Attributes)
				}
				if diff != nil {
					for key := range diff.Attributes {
						if key == "alias" || key == "spec_version" || strings.HasPrefix(key, "mcp_info.") {
							t.Fatalf("unexpected diff on %s", key)
						}
					}
				}
			} else {
				if diff == nil || diff.Empty() {
					t.Fatal("expected a plan diff")
				}
				hasExpectedDiff := false
				for key := range diff.Attributes {
					hasExpectedDiff = hasExpectedDiff || key == tc.wantChangedKey ||
						(tc.wantChangedKey == "mcp_info" && strings.HasPrefix(key, "mcp_info."))
				}
				if !hasExpectedDiff {
					t.Fatalf("expected a plan diff on %s, got %v", tc.wantChangedKey, diff.Attributes)
				}
			}

			if tc.wantAlias != "" && d.Get("alias") != tc.wantAlias {
				t.Fatalf("alias = %v, want %s", d.Get("alias"), tc.wantAlias)
			}
			if tc.wantSpecVersion != "" && d.Get("spec_version") != tc.wantSpecVersion {
				t.Fatalf("spec_version = %v, want %s", d.Get("spec_version"), tc.wantSpecVersion)
			}
			if tc.wantMCPInfoLogoURL != "" {
				mcpInfo := d.Get("mcp_info").([]interface{})
				if len(mcpInfo) != 1 {
					t.Fatalf("mcp_info has %d blocks, want 1", len(mcpInfo))
				}
				gotLogoURL := mcpInfo[0].(map[string]interface{})["logo_url"]
				if gotLogoURL != tc.wantMCPInfoLogoURL {
					t.Fatalf("mcp_info logo_url = %v, want %s", gotLogoURL, tc.wantMCPInfoLogoURL)
				}
			}
		})
	}
}

func TestMCPServerForwardClientMetaRoundTrip(t *testing.T) {
	var created map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&created); err != nil {
			t.Errorf("decode create payload: %v", err)
		}
		w.Write([]byte(`{"server_id":"srv-1","server_name":"crm","url":"https://mcp.example.com","transport":"http","forward_client_meta":true}`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMMCPServer().Schema, map[string]interface{}{
		"server_name":         "crm",
		"url":                 "https://mcp.example.com",
		"transport":           "http",
		"forward_client_meta": true,
	})
	if err := resourceLiteLLMMCPServerCreate(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	if created["forward_client_meta"] != true {
		t.Fatalf("forward_client_meta not sent, got %v", created)
	}

	if err := updateSchemaFromResponse(d, &MCPServerResponse{ServerID: "srv-1", ServerName: "crm"}); err != nil {
		t.Fatal(err)
	}
	if !d.Get("forward_client_meta").(bool) {
		t.Fatal("a proxy that does not return forward_client_meta must not reset it in state")
	}

	off := false
	if err := updateSchemaFromResponse(d, &MCPServerResponse{ServerID: "srv-1", ServerName: "crm", ForwardClientMeta: &off}); err != nil {
		t.Fatal(err)
	}
	if d.Get("forward_client_meta").(bool) {
		t.Fatal("forward_client_meta drift from the proxy was not read back")
	}
}

func TestMCPServerOAuthIdentityBindingRoundTrip(t *testing.T) {
	var request struct {
		Binding map[string]interface{} `json:"oauth_identity_binding"`
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode request: %v", err)
		}
		w.Write([]byte(`{"server_id":"example","oauth_identity_binding":{"mode":"enforce","issuer":"https://id.example.com","audiences":["example"],"caller_field":"user_email","principal_claim":"email","require_email_verified":false}}`))
	}))
	defer srv.Close()
	d := schema.TestResourceDataRaw(t, resourceLiteLLMMCPServer().Schema, map[string]interface{}{
		"server_name": "example",
		"url":         "https://mcp.example.com",
		"oauth_identity_binding": []interface{}{map[string]interface{}{
			"mode": "audit", "issuer": "https://id.example.com", "audiences": []interface{}{"example"}, "require_email_verified": false,
		}},
	})
	if err := resourceLiteLLMMCPServerCreate(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatal(err)
	}
	if request.Binding["mode"] != "audit" || request.Binding["require_email_verified"] != false {
		t.Fatalf("identity binding request = %#v", request.Binding)
	}
	if got := d.Get("oauth_identity_binding.0.mode"); got != "enforce" {
		t.Fatalf("identity binding mode in state = %v", got)
	}
}

func TestMCPServerPlanPreservesUnconfiguredIdentityAndForwarding(t *testing.T) {
	res := resourceLiteLLMMCPServer()
	config := map[string]interface{}{"server_name": "example", "url": "https://mcp.example.com", "transport": "http"}
	d := schema.TestResourceDataRaw(t, res.Schema, config)
	d.SetId("example")
	forward := true
	if err := updateSchemaFromResponse(d, &MCPServerResponse{
		ServerID: "example", ServerName: "example", URL: "https://mcp.example.com", Transport: "http",
		ForwardClientMeta: &forward,
		OAuthIdentityBinding: optionalMCPOAuthIdentityBinding{
			Present: true,
			Value: &mcpOAuthIdentityBinding{
				Mode: "enforce", Issuer: "https://id.example.com", Audiences: []string{"example"},
				PrincipalClaim: "email", CallerField: "user_email", RequireEmailVerified: true,
			},
		},
	}); err != nil {
		t.Fatal(err)
	}
	check := func(wantChange bool) {
		t.Helper()
		state := d.State()
		diff, err := res.Diff(context.Background(), state, terraform.NewResourceConfigRaw(config), nil)
		if err != nil {
			t.Fatal(err)
		}
		planned, err := schema.InternalMap(res.Schema).Data(state, diff)
		if err != nil {
			t.Fatal(err)
		}
		for _, field := range []string{"oauth_identity_binding", "forward_client_meta"} {
			if got := planned.HasChange(field); got != wantChange {
				t.Errorf("%s planned change = %v, want %v", field, got, wantChange)
			}
		}
	}
	check(false)
	config["oauth_identity_binding"] = []interface{}{}
	config["forward_client_meta"] = false
	check(true)
}

func TestMCPServerOAuthIdentityBindingOmittedVsExplicitNullResponse(t *testing.T) {
	res := resourceLiteLLMMCPServer()
	d := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"server_name": "example",
		"url":         "https://mcp.example.com",
		"transport":   "http",
		"oauth_identity_binding": []interface{}{map[string]interface{}{
			"mode":                   "enforce",
			"issuer":                 "https://id.example.com",
			"audiences":              []interface{}{"example"},
			"principal_claim":        "email",
			"caller_field":           "user_email",
			"require_email_verified": true,
		}},
	})
	d.SetId("example")

	var omittedResp MCPServerResponse
	if err := json.Unmarshal([]byte(`{"server_id":"example","server_name":"example","url":"https://mcp.example.com","transport":"http"}`), &omittedResp); err != nil {
		t.Fatalf("unmarshal omitted response: %v", err)
	}
	if err := updateSchemaFromResponse(d, &omittedResp); err != nil {
		t.Fatalf("updateSchemaFromResponse (omitted): %v", err)
	}
	if got := d.Get("oauth_identity_binding").([]interface{}); len(got) != 1 {
		t.Fatalf("omitted oauth_identity_binding cleared state: got %#v", got)
	}

	var nullResp MCPServerResponse
	if err := json.Unmarshal([]byte(`{"server_id":"example","server_name":"example","url":"https://mcp.example.com","transport":"http","oauth_identity_binding":null}`), &nullResp); err != nil {
		t.Fatalf("unmarshal null response: %v", err)
	}
	if err := updateSchemaFromResponse(d, &nullResp); err != nil {
		t.Fatalf("updateSchemaFromResponse (explicit null): %v", err)
	}
	if got := d.Get("oauth_identity_binding").([]interface{}); len(got) != 0 {
		t.Fatalf("explicit null oauth_identity_binding did not clear state: got %#v", got)
	}
}

func TestMCPServerAWSSigV4AndAllowedToolsCreateAndReadBack(t *testing.T) {
	awsFields := map[string]string{
		"aws_access_key_id": "aws-key-id-fixture",
		"aws_region_name":   "us-east-1",
		"aws_service_name":  "bedrock-agentcore",
		"aws_role_name":     "arn:aws:iam::123456789012:role/agentcore",
		"aws_session_name":  "litellm-session",
	}
	wantTools := []interface{}{"ws___WebSearch", "ws___Fetch"}

	var created map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			if err := json.NewDecoder(r.Body).Decode(&created); err != nil {
				t.Errorf("decode create payload: %v", err)
			}
		}
		resp := map[string]interface{}{
			"server_id":     "srv-aws-1",
			"server_name":   "agentcore-gw",
			"url":           "https://gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp",
			"transport":     "http",
			"spec_version":  "2024-11-05",
			"auth_type":     "aws_sigv4",
			"allowed_tools": []string{"ws___WebSearch", "ws___Fetch"},
			"credentials": map[string]interface{}{
				"aws_secret_access_key": "must-not-persist-secret",
				"aws_session_token":     "must-not-persist-token",
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer srv.Close()

	res := resourceLiteLLMMCPServer()
	config := map[string]interface{}{
		"server_name":                      "agentcore-gw",
		"url":                              "https://gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp",
		"transport":                        "http",
		"auth_type":                        "aws_sigv4",
		"allowed_tools":                    wantTools,
		"aws_secret_access_key_wo_version": 1,
		"aws_session_token_wo_version":     1,
	}
	for k, v := range awsFields {
		config[k] = v
	}

	diff, err := res.Diff(context.Background(), nil, terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatal(err)
	}
	diff.RawConfig = cty.ObjectVal(map[string]cty.Value{
		"aws_secret_access_key_wo": cty.StringVal("aws-secret-fixture"),
		"aws_session_token_wo":     cty.StringVal("aws-session-fixture"),
	})
	d, err := schema.InternalMap(res.Schema).Data(nil, diff)
	if err != nil {
		t.Fatal(err)
	}

	client := NewClient(srv.URL, "test-key", true)
	if err := resourceLiteLLMMCPServerCreate(d, client); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	if !reflect.DeepEqual(created["allowed_tools"], wantTools) {
		t.Fatalf("create allowed_tools = %v, want %v", created["allowed_tools"], wantTools)
	}
	creds, ok := created["credentials"].(map[string]interface{})
	if !ok {
		t.Fatalf("expected credentials in create payload, got %v", created)
	}
	for k, v := range awsFields {
		if creds[k] != v {
			t.Errorf("credential %s = %v, want %v", k, creds[k], v)
		}
	}
	if creds["aws_secret_access_key"] != "aws-secret-fixture" {
		t.Errorf("aws_secret_access_key = %v, want aws-secret-fixture", creds["aws_secret_access_key"])
	}
	if creds["aws_session_token"] != "aws-session-fixture" {
		t.Errorf("aws_session_token = %v, want aws-session-fixture", creds["aws_session_token"])
	}

	if err := resourceLiteLLMMCPServerRead(d, client); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	if !reflect.DeepEqual(d.Get("allowed_tools"), wantTools) {
		t.Fatalf("read-back allowed_tools = %v, want %v", d.Get("allowed_tools"), wantTools)
	}

	postReadDiff, err := res.Diff(context.Background(), d.State(), terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatal(err)
	}
	if postReadDiff != nil && !postReadDiff.Empty() {
		t.Fatalf("expected empty plan diff after read-back, got %v", postReadDiff.Attributes)
	}

	if err := updateSchemaFromResponse(d, &MCPServerResponse{
		ServerID:    "srv-aws-1",
		ServerName:  "agentcore-gw",
		URL:         "https://gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp",
		Transport:   "http",
		SpecVersion: "2024-11-05",
		AuthType:    "aws_sigv4",
	}); err != nil {
		t.Fatal(err)
	}
	driftDiff, err := res.Diff(context.Background(), d.State(), terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatal(err)
	}
	if driftDiff == nil || driftDiff.Empty() {
		t.Fatal("expected plan diff when proxy clears allowed_tools out of band")
	}

	stateBytes, _ := json.Marshal(d.State().Attributes)
	for _, secret := range []string{"aws-secret-fixture", "aws-session-fixture", "must-not-persist-secret", "must-not-persist-token"} {
		if strings.Contains(string(stateBytes), secret) {
			t.Fatalf("write-only AWS secret %q persisted in state: %s", secret, stateBytes)
		}
	}
}

func TestMCPServerAWSSigV4AndAllowedToolsUpdateSemantics(t *testing.T) {
	cases := []string{
		"unrelated_description",
		"update_allowed_tools",
		"omit_allowed_tools_preserves_remote",
		"clear_allowed_tools",
		"change_aws_region_name",
		"clear_aws_role_name",
		"rotate_aws_secret_access_key",
		"clear_aws_wo_secrets",
		"switch_to_aws_sigv4",
		"switch_away_from_aws_sigv4",
	}

	for _, tc := range cases {
		t.Run(tc, func(t *testing.T) {
			res := resourceLiteLLMMCPServer()
			priorConfig := map[string]interface{}{
				"server_name":                      "agentcore-gw",
				"url":                              "https://gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp",
				"transport":                        "http",
				"auth_type":                        "aws_sigv4",
				"description":                      "initial",
				"allowed_tools":                    []interface{}{"ws___WebSearch"},
				"aws_access_key_id":                "aws-key-id-fixture",
				"aws_region_name":                  "us-east-1",
				"aws_service_name":                 "bedrock-agentcore",
				"aws_role_name":                    "arn:aws:iam::123456789012:role/agentcore",
				"aws_session_name":                 "litellm-session",
				"aws_secret_access_key_wo_version": 1,
				"aws_session_token_wo_version":     1,
			}
			if tc == "switch_to_aws_sigv4" {
				priorConfig["auth_type"] = "none"
			}
			prior := schema.TestResourceDataRaw(t, res.Schema, priorConfig)
			prior.SetId("srv-aws-1")

			nextConfig := map[string]interface{}{}
			for k, v := range priorConfig {
				nextConfig[k] = v
			}
			secretVal := "aws-secret-fixture"
			tokenVal := "aws-session-fixture"
			switch tc {
			case "unrelated_description":
				nextConfig["description"] = "updated"
			case "update_allowed_tools":
				nextConfig["allowed_tools"] = []interface{}{"ws___WebSearch", "ws___Fetch"}
			case "omit_allowed_tools_preserves_remote":
				delete(nextConfig, "allowed_tools")
				nextConfig["description"] = "upgrade-safe update"
			case "clear_allowed_tools":
				nextConfig["allowed_tools"] = []interface{}{}
			case "change_aws_region_name":
				nextConfig["aws_region_name"] = "us-west-2"
			case "clear_aws_role_name":
				delete(nextConfig, "aws_role_name")
			case "rotate_aws_secret_access_key":
				nextConfig["aws_secret_access_key_wo_version"] = 2
				secretVal = "aws-secret-rotated-fixture"
			case "clear_aws_wo_secrets":
				delete(nextConfig, "aws_secret_access_key_wo_version")
				delete(nextConfig, "aws_session_token_wo_version")
				secretVal = ""
				tokenVal = ""
			case "switch_to_aws_sigv4":
				nextConfig["auth_type"] = "aws_sigv4"
			case "switch_away_from_aws_sigv4":
				nextConfig["auth_type"] = "none"
				delete(nextConfig, "aws_access_key_id")
				delete(nextConfig, "aws_region_name")
				delete(nextConfig, "aws_service_name")
				delete(nextConfig, "aws_role_name")
				delete(nextConfig, "aws_session_name")
				delete(nextConfig, "aws_secret_access_key_wo_version")
				delete(nextConfig, "aws_session_token_wo_version")
				secretVal = ""
				tokenVal = ""
			}

			diff, err := res.Diff(context.Background(), prior.State(), terraform.NewResourceConfigRaw(nextConfig), nil)
			if err != nil {
				t.Fatal(err)
			}
			rawConfig := map[string]cty.Value{}
			if secretVal != "" {
				rawConfig["aws_secret_access_key_wo"] = cty.StringVal(secretVal)
			}
			if tokenVal != "" {
				rawConfig["aws_session_token_wo"] = cty.StringVal(tokenVal)
			}
			for field, value := range nextConfig {
				if s, ok := value.(string); ok {
					rawConfig[field] = cty.StringVal(s)
				}
			}
			diff.RawConfig = cty.ObjectVal(rawConfig)

			d, err := schema.InternalMap(res.Schema).Data(prior.State(), diff)
			if err != nil {
				t.Fatal(err)
			}

			var updated map[string]interface{}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewDecoder(r.Body).Decode(&updated); err != nil {
					t.Error(err)
				}
				resp := map[string]interface{}{
					"server_id":   "srv-aws-1",
					"server_name": "agentcore-gw",
					"url":         "https://gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp",
					"transport":   "http",
					"auth_type":   nextConfig["auth_type"],
				}
				if tools, ok := updated["allowed_tools"]; ok {
					resp["allowed_tools"] = tools
				}
				_ = json.NewEncoder(w).Encode(resp)
			}))
			defer srv.Close()

			if err := resourceLiteLLMMCPServerUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("update failed: %v", err)
			}

			creds, hasCreds := updated["credentials"].(map[string]interface{})
			switch tc {
			case "unrelated_description":
				if _, present := updated["allowed_tools"]; present {
					t.Errorf("unrelated update must omit allowed_tools, got %v", updated["allowed_tools"])
				}
				if hasCreds {
					t.Errorf("unrelated update must omit credentials, got %v", creds)
				}
			case "update_allowed_tools":
				want := []interface{}{"ws___WebSearch", "ws___Fetch"}
				if !reflect.DeepEqual(updated["allowed_tools"], want) {
					t.Errorf("allowed_tools = %v, want %v", updated["allowed_tools"], want)
				}
				if hasCreds {
					t.Errorf("allowed_tools-only update must omit credentials, got %v", creds)
				}
			case "omit_allowed_tools_preserves_remote":
				if _, present := updated["allowed_tools"]; present {
					t.Errorf("omitting allowed_tools must preserve remote allowlist, got %v", updated["allowed_tools"])
				}
				if hasCreds {
					t.Errorf("omitting allowed_tools must omit credentials, got %v", creds)
				}
			case "clear_allowed_tools":
				gotTools, present := updated["allowed_tools"]
				if !present {
					t.Fatal("clearing allowed_tools with [] must send explicit empty list, not omit")
				}
				if list, ok := gotTools.([]interface{}); !ok || len(list) != 0 {
					t.Errorf("clearing allowed_tools sent %v, want []", gotTools)
				}
			case "change_aws_region_name":
				if !hasCreds || len(creds) != 1 || creds["aws_region_name"] != "us-west-2" {
					t.Errorf("region update must send only aws_region_name, got %v", creds)
				}
			case "clear_aws_role_name":
				if val, present := creds["aws_role_name"]; !present || val != nil {
					t.Errorf("clearing aws_role_name must send explicit null, got %v", creds)
				}
				if len(creds) != 1 {
					t.Errorf("clearing aws_role_name must not replay other credentials, got %v", creds)
				}
			case "rotate_aws_secret_access_key":
				if !hasCreds || len(creds) != 1 || creds["aws_secret_access_key"] != "aws-secret-rotated-fixture" {
					t.Errorf("secret rotation must send only aws_secret_access_key, got %v", creds)
				}
			case "clear_aws_wo_secrets":
				for _, f := range []string{"aws_secret_access_key", "aws_session_token"} {
					if val, present := creds[f]; !present || val != nil {
						t.Errorf("clearing %s must send explicit null, got %v", f, creds)
					}
				}
			case "switch_to_aws_sigv4":
				for k, want := range map[string]string{
					"aws_access_key_id":     "aws-key-id-fixture",
					"aws_region_name":       "us-east-1",
					"aws_service_name":      "bedrock-agentcore",
					"aws_role_name":         "arn:aws:iam::123456789012:role/agentcore",
					"aws_session_name":      "litellm-session",
					"aws_secret_access_key": "aws-secret-fixture",
					"aws_session_token":     "aws-session-fixture",
				} {
					if creds[k] != want {
						t.Errorf("auth_type switch to aws_sigv4 lost %s: got %v want %v", k, creds[k], want)
					}
				}
			case "switch_away_from_aws_sigv4":
				if hasCreds {
					t.Errorf("switching auth_type away from aws_sigv4 must not send stale aws nulls, got %v", creds)
				}
			}
		})
	}
}

func TestMCPServerExtraHeadersAndAllowAllKeysCreateAndReadBack(t *testing.T) {
	cases := []struct {
		name              string
		config            map[string]interface{}
		rawConfig         map[string]cty.Value
		wantExtraHeaders  interface{}
		wantHasHeaders    bool
		wantAllowAllKeys  interface{}
		wantHasAllowAll   bool
		respExtraHeaders  []string
		respAllowAllKeys  bool
		wantStateHeaders  []interface{}
		wantStateAllowAll bool
	}{
		{
			name:              "omitted_defaults",
			config:            map[string]interface{}{"server_name": "tools", "url": "https://mcp.example.com/mcp", "transport": "http"},
			rawConfig:         map[string]cty.Value{"server_name": cty.StringVal("tools"), "url": cty.StringVal("https://mcp.example.com/mcp"), "transport": cty.StringVal("http")},
			wantHasHeaders:    false,
			wantHasAllowAll:   false,
			respExtraHeaders:  []string{},
			respAllowAllKeys:  false,
			wantStateHeaders:  []interface{}{},
			wantStateAllowAll: false,
		},
		{
			name: "explicit_false_and_empty_headers",
			config: map[string]interface{}{
				"server_name":    "tools",
				"url":            "https://mcp.example.com/mcp",
				"transport":      "http",
				"allow_all_keys": false,
				"extra_headers":  []interface{}{},
			},
			rawConfig: map[string]cty.Value{
				"server_name":    cty.StringVal("tools"),
				"url":            cty.StringVal("https://mcp.example.com/mcp"),
				"transport":      cty.StringVal("http"),
				"allow_all_keys": cty.BoolVal(false),
				"extra_headers":  cty.ListValEmpty(cty.String),
			},
			wantHasHeaders:    false,
			wantHasAllowAll:   true,
			wantAllowAllKeys:  false,
			respExtraHeaders:  []string{},
			respAllowAllKeys:  false,
			wantStateHeaders:  []interface{}{},
			wantStateAllowAll: false,
		},
		{
			name: "explicit_true_and_headers",
			config: map[string]interface{}{
				"server_name":    "tools",
				"url":            "https://mcp.example.com/mcp",
				"transport":      "http",
				"allow_all_keys": true,
				"extra_headers":  []interface{}{"x-tenant-id", "x-request-id"},
			},
			rawConfig: map[string]cty.Value{
				"server_name":    cty.StringVal("tools"),
				"url":            cty.StringVal("https://mcp.example.com/mcp"),
				"transport":      cty.StringVal("http"),
				"allow_all_keys": cty.BoolVal(true),
				"extra_headers":  cty.ListVal([]cty.Value{cty.StringVal("x-tenant-id"), cty.StringVal("x-request-id")}),
			},
			wantHasHeaders:    true,
			wantExtraHeaders:  []interface{}{"x-tenant-id", "x-request-id"},
			wantHasAllowAll:   true,
			wantAllowAllKeys:  true,
			respExtraHeaders:  []string{"x-tenant-id", "x-request-id"},
			respAllowAllKeys:  true,
			wantStateHeaders:  []interface{}{"x-tenant-id", "x-request-id"},
			wantStateAllowAll: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := resourceLiteLLMMCPServer()
			diff, err := res.Diff(context.Background(), nil, terraform.NewResourceConfigRaw(tc.config), nil)
			if err != nil {
				t.Fatal(err)
			}
			diff.RawConfig = cty.ObjectVal(tc.rawConfig)
			d, err := schema.InternalMap(res.Schema).Data(nil, diff)
			if err != nil {
				t.Fatal(err)
			}

			var posted map[string]interface{}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == http.MethodPost {
					if err := json.NewDecoder(r.Body).Decode(&posted); err != nil {
						t.Error(err)
					}
				}
				_ = json.NewEncoder(w).Encode(map[string]interface{}{
					"server_id":      "srv-eh-1",
					"server_name":    "tools",
					"url":            "https://mcp.example.com/mcp",
					"transport":      "http",
					"auth_type":      "none",
					"extra_headers":  tc.respExtraHeaders,
					"allow_all_keys": tc.respAllowAllKeys,
				})
			}))
			defer srv.Close()

			client := NewClient(srv.URL, "test-key", true)
			if err := resourceLiteLLMMCPServerCreate(d, client); err != nil {
				t.Fatalf("create failed: %v", err)
			}

			gotHeaders, hasHeaders := posted["extra_headers"]
			if hasHeaders != tc.wantHasHeaders {
				t.Fatalf("POST extra_headers present = %v (%v), want %v", hasHeaders, gotHeaders, tc.wantHasHeaders)
			}
			if tc.wantHasHeaders && !reflect.DeepEqual(gotHeaders, tc.wantExtraHeaders) {
				t.Fatalf("POST extra_headers = %v, want %v", gotHeaders, tc.wantExtraHeaders)
			}

			gotAllowAll, hasAllowAll := posted["allow_all_keys"]
			if hasAllowAll != tc.wantHasAllowAll {
				t.Fatalf("POST allow_all_keys present = %v (%v), want %v", hasAllowAll, gotAllowAll, tc.wantHasAllowAll)
			}
			if tc.wantHasAllowAll && gotAllowAll != tc.wantAllowAllKeys {
				t.Fatalf("POST allow_all_keys = %v, want %v", gotAllowAll, tc.wantAllowAllKeys)
			}

			if !reflect.DeepEqual(d.Get("extra_headers"), tc.wantStateHeaders) {
				t.Fatalf("state extra_headers = %v, want %v", d.Get("extra_headers"), tc.wantStateHeaders)
			}
			if d.Get("allow_all_keys") != tc.wantStateAllowAll {
				t.Fatalf("state allow_all_keys = %v, want %v", d.Get("allow_all_keys"), tc.wantStateAllowAll)
			}

			if err := resourceLiteLLMMCPServerRead(d, client); err != nil {
				t.Fatalf("read failed: %v", err)
			}
			if !reflect.DeepEqual(d.Get("extra_headers"), tc.wantStateHeaders) {
				t.Fatalf("read state extra_headers = %v, want %v", d.Get("extra_headers"), tc.wantStateHeaders)
			}
			if d.Get("allow_all_keys") != tc.wantStateAllowAll {
				t.Fatalf("read state allow_all_keys = %v, want %v", d.Get("allow_all_keys"), tc.wantStateAllowAll)
			}
		})
	}
}

func TestMCPServerExtraHeadersAndAllowAllKeysUpdateSemantics(t *testing.T) {
	cases := []string{
		"unrelated_description",
		"omit_both_preserves_remote",
		"toggle_allow_all_keys_false",
		"toggle_allow_all_keys_true",
		"update_extra_headers",
		"clear_extra_headers",
	}

	for _, tc := range cases {
		t.Run(tc, func(t *testing.T) {
			res := resourceLiteLLMMCPServer()
			priorConfig := map[string]interface{}{
				"server_name":    "tools",
				"url":            "https://mcp.example.com/mcp",
				"transport":      "http",
				"description":    "initial",
				"extra_headers":  []interface{}{"x-tenant-id"},
				"allow_all_keys": true,
			}
			if tc == "toggle_allow_all_keys_true" {
				priorConfig["allow_all_keys"] = false
			}
			prior := schema.TestResourceDataRaw(t, res.Schema, priorConfig)
			prior.SetId("srv-eh-1")

			nextConfig := map[string]interface{}{
				"server_name":    "tools",
				"url":            "https://mcp.example.com/mcp",
				"transport":      "http",
				"description":    "initial",
				"extra_headers":  []interface{}{"x-tenant-id"},
				"allow_all_keys": priorConfig["allow_all_keys"],
			}
			switch tc {
			case "unrelated_description":
				nextConfig["description"] = "updated"
			case "omit_both_preserves_remote":
				delete(nextConfig, "extra_headers")
				delete(nextConfig, "allow_all_keys")
				nextConfig["description"] = "upgrade-safe update"
			case "toggle_allow_all_keys_false":
				nextConfig["allow_all_keys"] = false
			case "toggle_allow_all_keys_true":
				nextConfig["allow_all_keys"] = true
			case "update_extra_headers":
				nextConfig["extra_headers"] = []interface{}{"x-tenant-id", "x-user-id"}
			case "clear_extra_headers":
				nextConfig["extra_headers"] = []interface{}{}
			}

			diff, err := res.Diff(context.Background(), prior.State(), terraform.NewResourceConfigRaw(nextConfig), nil)
			if err != nil {
				t.Fatal(err)
			}
			d, err := schema.InternalMap(res.Schema).Data(prior.State(), diff)
			if err != nil {
				t.Fatal(err)
			}

			var updated map[string]interface{}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewDecoder(r.Body).Decode(&updated); err != nil {
					t.Error(err)
				}
				resp := map[string]interface{}{
					"server_id":      "srv-eh-1",
					"server_name":    "tools",
					"url":            "https://mcp.example.com/mcp",
					"transport":      "http",
					"auth_type":      "none",
					"extra_headers":  priorConfig["extra_headers"],
					"allow_all_keys": priorConfig["allow_all_keys"],
				}
				if h, ok := updated["extra_headers"]; ok {
					resp["extra_headers"] = h
				}
				if a, ok := updated["allow_all_keys"]; ok {
					resp["allow_all_keys"] = a
				}
				_ = json.NewEncoder(w).Encode(resp)
			}))
			defer srv.Close()

			if err := resourceLiteLLMMCPServerUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("update failed: %v", err)
			}

			switch tc {
			case "unrelated_description", "omit_both_preserves_remote":
				if _, present := updated["extra_headers"]; present {
					t.Errorf("%s must omit extra_headers, got %v", tc, updated["extra_headers"])
				}
				if _, present := updated["allow_all_keys"]; present {
					t.Errorf("%s must omit allow_all_keys, got %v", tc, updated["allow_all_keys"])
				}
				if d.Get("allow_all_keys") != true {
					t.Errorf("%s must preserve remote allow_all_keys=true in state", tc)
				}
			case "toggle_allow_all_keys_false":
				val, present := updated["allow_all_keys"]
				if !present || val != false {
					t.Errorf("allow_all_keys toggle to false must send explicit false, got present=%v val=%v", present, val)
				}
				if _, present := updated["extra_headers"]; present {
					t.Errorf("allow_all_keys-only update must omit extra_headers, got %v", updated["extra_headers"])
				}
			case "toggle_allow_all_keys_true":
				val, present := updated["allow_all_keys"]
				if !present || val != true {
					t.Errorf("allow_all_keys toggle to true must send explicit true, got present=%v val=%v", present, val)
				}
			case "update_extra_headers":
				want := []interface{}{"x-tenant-id", "x-user-id"}
				if !reflect.DeepEqual(updated["extra_headers"], want) {
					t.Errorf("extra_headers = %v, want %v", updated["extra_headers"], want)
				}
				if _, present := updated["allow_all_keys"]; present {
					t.Errorf("extra_headers-only update must omit allow_all_keys, got %v", updated["allow_all_keys"])
				}
			case "clear_extra_headers":
				got, present := updated["extra_headers"]
				if !present {
					t.Fatal("clearing extra_headers with [] must send explicit empty list, not omit")
				}
				if list, ok := got.([]interface{}); !ok || len(list) != 0 {
					t.Errorf("clearing extra_headers sent %v (%T), want []", got, got)
				}
			}
		})
	}
}

func TestMCPServerAdditionalAuthWO(t *testing.T) {
	accountsJSON := `[{"id":"readonly","auth_type":"bearer_token","authentication_token":"readonly-token-fixture"},{"id":"oauth-svc","auth_type":"oauth2","oauth2_flow":"client_credentials","token_url":"https://id.example.com/token","client_id":"svc-client","client_secret":"svc-secret-fixture"}]`

	t.Run("create_sends_additional_auth_and_keeps_it_out_of_state", func(t *testing.T) {
		var sent map[string]interface{}
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if err := json.NewDecoder(r.Body).Decode(&sent); err != nil {
				t.Error(err)
			}
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"server_id":   "srv-acct-1",
				"server_name": "crm",
				"url":         "https://mcp.example.com/mcp",
				"transport":   "http",
			})
		}))
		defer srv.Close()

		res := resourceLiteLLMMCPServer()
		cfg := map[string]interface{}{
			"server_name":                "crm",
			"url":                        "https://mcp.example.com/mcp",
			"transport":                  "http",
			"additional_auth_wo_version": 1,
		}
		diff, err := res.Diff(context.Background(), nil, terraform.NewResourceConfigRaw(cfg), nil)
		if err != nil {
			t.Fatal(err)
		}
		diff.RawConfig = cty.ObjectVal(map[string]cty.Value{
			"additional_auth_wo": cty.StringVal(accountsJSON),
		})
		d, err := schema.InternalMap(res.Schema).Data(nil, diff)
		if err != nil {
			t.Fatal(err)
		}

		if err := resourceLiteLLMMCPServerCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
			t.Fatalf("create failed: %v", err)
		}
		if _, legacy := sent["additional_auth"]; legacy {
			t.Errorf("create must send auth_profiles, not legacy additional_auth: %#v", sent["additional_auth"])
		}
		got, ok := sent["auth_profiles"].([]interface{})
		if !ok || len(got) != 2 {
			t.Fatalf("create auth_profiles = %#v, want 2-element array", sent["auth_profiles"])
		}
		first, _ := got[0].(map[string]interface{})
		if first["id"] != "readonly" || first["authentication_token"] != "readonly-token-fixture" {
			t.Errorf("first account = %#v", first)
		}
		if d.Get("additional_auth_wo").(string) != "" {
			t.Errorf("additional_auth_wo must never be stored in state, got %q", d.Get("additional_auth_wo").(string))
		}
	})

	t.Run("create_without_additional_auth_omits_field", func(t *testing.T) {
		var sent map[string]interface{}
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewDecoder(r.Body).Decode(&sent)
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"server_id":   "srv-acct-2",
				"server_name": "crm",
				"url":         "https://mcp.example.com/mcp",
				"transport":   "http",
			})
		}))
		defer srv.Close()

		res := resourceLiteLLMMCPServer()
		d := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
			"server_name": "crm",
			"url":         "https://mcp.example.com/mcp",
			"transport":   "http",
		})
		if err := resourceLiteLLMMCPServerCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
			t.Fatalf("create failed: %v", err)
		}
		if _, present := sent["auth_profiles"]; present {
			t.Errorf("create without additional_auth_wo must omit auth_profiles, got %#v", sent["auth_profiles"])
		}
	})

	t.Run("update_omits_when_version_unchanged_and_sends_on_bump_or_removal", func(t *testing.T) {
		cases := []struct {
			name        string
			nextVersion *int
			rawWO       string
			wantPresent bool
			wantNil     bool
			wantLen     int
		}{
			{
				name:        "version_unchanged_omits_additional_auth",
				nextVersion: intPtr(1),
				rawWO:       accountsJSON,
				wantPresent: false,
			},
			{
				name:        "version_bumped_sends_new_accounts",
				nextVersion: intPtr(2),
				rawWO:       `[{"id":"writer","auth_type":"api_key","authentication_token":"writer-token-fixture"}]`,
				wantPresent: true,
				wantLen:     1,
			},
			{
				name:        "version_bumped_empty_array_clears_accounts",
				nextVersion: intPtr(2),
				rawWO:       `[]`,
				wantPresent: true,
				wantLen:     0,
			},
			{
				name:        "removed_attributes_send_null_to_clear",
				nextVersion: nil,
				rawWO:       "",
				wantPresent: true,
				wantNil:     true,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				res := resourceLiteLLMMCPServer()
				initial := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
					"server_name":                "crm",
					"url":                        "https://mcp.example.com/mcp",
					"transport":                  "http",
					"description":                "before",
					"additional_auth_wo_version": 1,
				})
				initial.SetId("srv-acct-3")
				prior := initial.State()

				cfg := map[string]interface{}{
					"server_name": "crm",
					"url":         "https://mcp.example.com/mcp",
					"transport":   "http",
					"description": "after",
				}
				if tc.nextVersion != nil {
					cfg["additional_auth_wo_version"] = *tc.nextVersion
				}
				diff, err := res.Diff(context.Background(), prior, terraform.NewResourceConfigRaw(cfg), nil)
				if err != nil {
					t.Fatal(err)
				}
				if tc.rawWO != "" {
					diff.RawConfig = cty.ObjectVal(map[string]cty.Value{
						"additional_auth_wo": cty.StringVal(tc.rawWO),
					})
				}
				d, err := schema.InternalMap(res.Schema).Data(prior, diff)
				if err != nil {
					t.Fatal(err)
				}
				d.SetId("srv-acct-3")

				var sent map[string]interface{}
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					_ = json.NewDecoder(r.Body).Decode(&sent)
					_ = json.NewEncoder(w).Encode(map[string]interface{}{
						"server_id":   "srv-acct-3",
						"server_name": "crm",
						"url":         "https://mcp.example.com/mcp",
						"transport":   "http",
						"description": "after",
					})
				}))
				defer srv.Close()

				if err := resourceLiteLLMMCPServerUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
					t.Fatalf("update failed: %v", err)
				}

				if _, legacy := sent["additional_auth"]; legacy {
					t.Errorf("update must send auth_profiles, not legacy additional_auth: %#v", sent["additional_auth"])
				}
				val, present := sent["auth_profiles"]
				if present != tc.wantPresent {
					t.Fatalf("auth_profiles present = %v (val=%#v), want %v", present, val, tc.wantPresent)
				}
				if !tc.wantPresent {
					return
				}
				if tc.wantNil {
					if val != nil {
						t.Errorf("auth_profiles = %#v, want nil", val)
					}
					return
				}
				list, ok := val.([]interface{})
				if !ok || len(list) != tc.wantLen {
					t.Errorf("auth_profiles = %#v, want array of len %d", val, tc.wantLen)
				}
			})
		}
	})

	t.Run("rejects_non_array_json", func(t *testing.T) {
		for _, bad := range []string{`{}`, `"not-an-array"`, `null`, `{bad`} {
			_, errs := validateMCPAdditionalAuthJSON(bad, "additional_auth_wo")
			if len(errs) == 0 {
				t.Errorf("validateMCPAdditionalAuthJSON(%q) returned no error, want error", bad)
			}
		}
		if _, errs := validateMCPAdditionalAuthJSON(accountsJSON, "additional_auth_wo"); len(errs) != 0 {
			t.Errorf("validateMCPAdditionalAuthJSON(valid) returned errors: %v", errs)
		}
	})

	t.Run("requires_positive_version", func(t *testing.T) {
		res := resourceLiteLLMMCPServer()
		for _, bad := range []int{0, -1} {
			diags := res.Validate(terraform.NewResourceConfigRaw(map[string]interface{}{
				"server_name":                "crm",
				"url":                        "https://mcp.example.com/mcp",
				"transport":                  "http",
				"additional_auth_wo":         accountsJSON,
				"additional_auth_wo_version": bad,
			}))
			if !diags.HasError() {
				t.Errorf("additional_auth_wo_version = %d validated, want error", bad)
			}
		}
		diags := res.Validate(terraform.NewResourceConfigRaw(map[string]interface{}{
			"server_name":                "crm",
			"url":                        "https://mcp.example.com/mcp",
			"transport":                  "http",
			"additional_auth_wo":         accountsJSON,
			"additional_auth_wo_version": 1,
		}))
		if diags.HasError() {
			t.Errorf("additional_auth_wo_version = 1 failed validation: %v", diags)
		}
	})
	t.Run("reads_auth_profiles_and_handles_unreadable", func(t *testing.T) {
		for _, tc := range []struct {
			name    string
			payload string
			wantLen int
		}{
			{
				name:    "profiles_list",
				payload: `{"server_id":"srv-1","server_name":"crm","url":"https://mcp.example.com/mcp","transport":"http","auth_profiles":[{"id":"bot-a","auth_type":"bearer_token"},{"id":"bot-b","auth_type":"oauth2","oauth2_flow":"client_credentials","token_url":"https://idp.example.com/token","scopes":["read"],"token_endpoint_auth_method":"client_secret_basic"}]}`,
				wantLen: 2,
			},
			{
				name:    "unreadable_sentinel",
				payload: `{"server_id":"srv-1","server_name":"crm","url":"https://mcp.example.com/mcp","transport":"http","auth_profiles":"unreadable"}`,
				wantLen: 0,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(tc.payload))
				}))
				defer srv.Close()

				d := schema.TestResourceDataRaw(t, resourceLiteLLMMCPServer().Schema, map[string]interface{}{
					"server_name": "crm",
					"url":         "https://mcp.example.com/mcp",
					"transport":   "http",
				})
				d.SetId("srv-1")
				if err := resourceLiteLLMMCPServerRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
					t.Fatalf("read failed: %v", err)
				}
				profiles := d.Get("auth_profiles").([]interface{})
				if len(profiles) != tc.wantLen {
					t.Fatalf("auth_profiles len = %d, want %d (%v)", len(profiles), tc.wantLen, profiles)
				}
				if tc.wantLen == 2 {
					p1 := profiles[1].(map[string]interface{})
					if p1["id"] != "bot-b" || p1["oauth2_flow"] != "client_credentials" || p1["token_url"] != "https://idp.example.com/token" {
						t.Errorf("unexpected second auth_profile: %v", p1)
					}
				}
			})
		}
	})
}

func intPtr(v int) *int {
	return &v
}
