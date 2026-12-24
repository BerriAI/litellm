package litellm

import (
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strconv"
	"testing"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

func modelInfoBody(displayName string) string {
	modelInfo := map[string]interface{}{
		"id":         "model-123",
		"db_model":   true,
		"base_model": "claude-sonnet-4-5",
		"tier":       "free",
		"mode":       "chat",
	}
	if displayName != "" {
		modelInfo["display_name"] = displayName
	}
	body, _ := json.Marshal(map[string]interface{}{
		"model_name":     "sonnet-4-5-anthropic",
		"litellm_params": map[string]interface{}{"model": "anthropic/claude-sonnet-4-5", "custom_llm_provider": "anthropic"},
		"model_info":     modelInfo,
	})
	return string(body)
}

func modelInfoDataEnvelope(displayName string) string {
	return `{"data": [` + modelInfoBody(displayName) + `]}`
}

func TestResourceLiteLLMModelCreateSendsDisplayName(t *testing.T) {
	var createPayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/model/new":
			if err := json.NewDecoder(r.Body).Decode(&createPayload); err != nil {
				t.Errorf("failed to decode create payload: %v", err)
			}
			w.Write([]byte(modelInfoBody("Claude Sonnet 4.5")))
		case "/model/info":
			w.Write([]byte(modelInfoBody("Claude Sonnet 4.5")))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMModel().Schema, map[string]interface{}{
		"model_name":          "sonnet-4-5-anthropic",
		"custom_llm_provider": "anthropic",
		"base_model":          "claude-sonnet-4-5",
		"model_api_key":       "sk-ant-test",
		"mode":                "chat",
		"display_name":        "Claude Sonnet 4.5",
	})

	if err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	modelInfo, ok := createPayload["model_info"].(map[string]interface{})
	if !ok {
		t.Fatalf("expected model_info object in create payload, got %v", createPayload["model_info"])
	}
	if modelInfo["display_name"] != "Claude Sonnet 4.5" {
		t.Errorf("expected model_info.display_name 'Claude Sonnet 4.5', got %v", modelInfo["display_name"])
	}
	if got := d.Get("display_name").(string); got != "Claude Sonnet 4.5" {
		t.Errorf("expected state display_name 'Claude Sonnet 4.5', got %q", got)
	}
}

func TestResourceLiteLLMModelCreateOmitsUnsetDisplayName(t *testing.T) {
	var createPayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/model/new":
			if err := json.NewDecoder(r.Body).Decode(&createPayload); err != nil {
				t.Errorf("failed to decode create payload: %v", err)
			}
			w.Write([]byte(modelInfoBody("")))
		case "/model/info":
			w.Write([]byte(modelInfoBody("")))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMModel().Schema, map[string]interface{}{
		"model_name":          "sonnet-4-5-anthropic",
		"custom_llm_provider": "anthropic",
		"base_model":          "claude-sonnet-4-5",
		"model_api_key":       "sk-ant-test",
	})

	if err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	modelInfo := createPayload["model_info"].(map[string]interface{})
	if _, present := modelInfo["display_name"]; present {
		t.Errorf("expected display_name to be omitted from model_info when unset, got %v", modelInfo["display_name"])
	}
	if got := d.Get("display_name").(string); got != "" {
		t.Errorf("expected empty state display_name, got %q", got)
	}
}

func TestResourceLiteLLMModelCreateSendsAdditionalLiteLLMParams(t *testing.T) {
	var createPayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/model/new":
			if err := json.NewDecoder(r.Body).Decode(&createPayload); err != nil {
				t.Errorf("failed to decode create payload: %v", err)
			}
			w.Write([]byte(modelInfoBody("")))
		case "/model/info":
			w.Write([]byte(modelInfoBody("")))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMModel().Schema, map[string]interface{}{
		"model_name":          "vertex-claude-haiku",
		"custom_llm_provider": "vertex_ai",
		"base_model":          "claude-haiku-4-5",
		"vertex_project":      "test-project",
		"vertex_location":     "eu",
		"additional_litellm_params": map[string]interface{}{
			"additional_drop_params":             `["store", "vertex_location"]`,
			"tags":                               ` ["prod", "eu"]`,
			"headers":                            `{"x-team": "search"}`,
			"use_in_pass_through":                "true",
			"merge_reasoning_content_in_choices": "false",
			"max_parallel_requests":              "8",
			"input_cost_per_token":               "0.5",
			"description":                        "[draft] haiku",
		},
	})

	if err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	litellmParams, ok := createPayload["litellm_params"].(map[string]interface{})
	if !ok {
		t.Fatalf("expected litellm_params object in create payload, got %v", createPayload["litellm_params"])
	}
	want := map[string]interface{}{
		"additional_drop_params":             []interface{}{"store", "vertex_location"},
		"vertex_project":                     "test-project",
		"vertex_location":                    "eu",
		"tags":                               []interface{}{"prod", "eu"},
		"headers":                            map[string]interface{}{"x-team": "search"},
		"use_in_pass_through":                true,
		"merge_reasoning_content_in_choices": false,
		"max_parallel_requests":              float64(8),
		"input_cost_per_token":               0.5,
		"description":                        "[draft] haiku",
	}
	for key, wantValue := range want {
		if got := litellmParams[key]; !reflect.DeepEqual(got, wantValue) {
			t.Errorf("litellm_params[%q] = %#v, want %#v", key, got, wantValue)
		}
	}
}

const terraformUnknownValue = "74D93920-ED26-11E3-AC10-0800200C9A66"

func TestResourceLiteLLMModelChecksAdditionalDropParams(t *testing.T) {
	cases := map[string]struct {
		dropParams string
		want       []interface{}
		wantErr    bool
	}{
		"null entry from an unset variable is skipped": {dropParams: `["store", null]`, want: []interface{}{"store"}},
		"number entry is rejected":                     {dropParams: `["store", 1]`, wantErr: true},
		"object entry is rejected":                     {dropParams: `["store", {"name": "temperature"}]`, wantErr: true},
		"object is rejected":                           {dropParams: `{"store": true}`, wantErr: true},
		"bare name is rejected":                        {dropParams: "store", wantErr: true},
		"empty value is rejected":                      {dropParams: "", wantErr: true},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			var createPayload map[string]interface{}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/model/new":
					if err := json.NewDecoder(r.Body).Decode(&createPayload); err != nil {
						t.Errorf("failed to decode create payload: %v", err)
					}
					w.Write([]byte(modelInfoBody("")))
				case "/model/info":
					w.Write([]byte(modelInfoBody("")))
				default:
					t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer srv.Close()

			res := resourceLiteLLMModel()
			config := map[string]interface{}{
				"model_name":                "vertex-claude-haiku",
				"custom_llm_provider":       "vertex_ai",
				"base_model":                "claude-haiku-4-5",
				"additional_litellm_params": map[string]interface{}{"additional_drop_params": tc.dropParams},
			}
			if _, err := res.Diff(context.Background(), nil, terraform.NewResourceConfigRaw(config), nil); (err != nil) != tc.wantErr {
				t.Errorf("plan error = %v, want error %v", err, tc.wantErr)
			}

			d := schema.TestResourceDataRaw(t, res.Schema, config)
			err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "test-key", true))
			if tc.wantErr {
				if err == nil {
					t.Fatal("expected create to fail")
				}
				if createPayload != nil {
					t.Errorf("expected no /model/new request, got %v", createPayload)
				}
				return
			}
			if err != nil {
				t.Fatalf("create failed: %v", err)
			}
			litellmParams := createPayload["litellm_params"].(map[string]interface{})
			if got := litellmParams["additional_drop_params"]; !reflect.DeepEqual(got, tc.want) {
				t.Errorf("additional_drop_params = %#v, want %#v", got, tc.want)
			}
		})
	}
}

func TestResourceLiteLLMModelPlanAcceptsDropParamsUnknownUntilApply(t *testing.T) {
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"model_name":                "vertex-claude-haiku",
		"custom_llm_provider":       "vertex_ai",
		"additional_litellm_params": map[string]interface{}{"additional_drop_params": terraformUnknownValue},
	})
	if _, err := resourceLiteLLMModel().Diff(context.Background(), nil, config, nil); err != nil {
		t.Errorf("plan failed on a drop list not known until apply: %v", err)
	}
}

func TestResourceLiteLLMModelPlanComparesAdditionalDropParamsWithProxy(t *testing.T) {
	const (
		listKey     = "additional_litellm_params.additional_drop_params"
		parallelKey = "additional_litellm_params.max_parallel_requests"
	)
	cases := map[string]struct {
		configured     string
		configLocation string
		stored         interface{}
		storedLocation string
		extraConfig    map[string]interface{}
		wantChanged    []string
	}{
		"list never sent by an older provider": {configured: `["store"]`, configLocation: "eu", storedLocation: "eu", wantChanged: []string{listKey}},
		"listed keys an older provider deleted": {
			configured:     `["store", "vertex_location", "tpm", "max_parallel_requests"]`,
			configLocation: "eu",
			wantChanged:    []string{listKey, "vertex_location", "tpm", parallelKey},
		},
		"listed flag an older provider deleted": {
			configured:     `["merge_reasoning_content_in_choices"]`,
			configLocation: "eu",
			storedLocation: "eu",
			extraConfig:    map[string]interface{}{"merge_reasoning_content_in_choices": true},
			wantChanged:    []string{listKey, "merge_reasoning_content_in_choices"},
		},
		"listed key an older provider still sent": {
			configured:     `["litellm_credential_name"]`,
			configLocation: "eu",
			storedLocation: "eu",
			extraConfig:    map[string]interface{}{"litellm_credential_name": "vertex-cred"},
			wantChanged:    []string{listKey},
		},
		"list changed in the Admin UI":         {configured: `["store"]`, configLocation: "eu", stored: []string{"temperature"}, storedLocation: "eu", wantChanged: []string{listKey}},
		"list set outside Terraform":           {configLocation: "eu", stored: []string{"store"}, storedLocation: "eu"},
		"same list written with spaces":        {configured: `["store", "vertex_location"]`, configLocation: "eu", stored: []string{"store", "vertex_location"}, storedLocation: "eu"},
		"null entry the proxy never received":  {configured: `["store", null]`, configLocation: "eu", stored: []string{"store"}, storedLocation: "eu"},
		"listed key left out of the config":    {configured: `["vertex_location"]`, stored: []string{"vertex_location"}, storedLocation: "us-east5"},
		"no list on the model or in the proxy": {configLocation: "eu", storedLocation: "eu"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			litellmParams := map[string]interface{}{"model": "vertex_ai/claude-haiku-4-5", "custom_llm_provider": "vertex_ai"}
			if tc.stored != nil {
				litellmParams["additional_drop_params"] = tc.stored
			}
			if tc.storedLocation != "" {
				litellmParams["vertex_location"] = tc.storedLocation
			}
			body, _ := json.Marshal(map[string]interface{}{
				"model_name":     "vertex-claude-haiku",
				"litellm_params": litellmParams,
				"model_info":     map[string]interface{}{"id": "model-123", "db_model": true, "base_model": "claude-haiku-4-5"},
			})
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Write(body)
			}))
			defer srv.Close()

			res := resourceLiteLLMModel()
			additionalParams := map[string]interface{}{"max_parallel_requests": "8"}
			if tc.configured != "" {
				additionalParams["additional_drop_params"] = tc.configured
			}
			config := map[string]interface{}{
				"model_name":                "vertex-claude-haiku",
				"custom_llm_provider":       "vertex_ai",
				"base_model":                "claude-haiku-4-5",
				"tpm":                       1000,
				"additional_litellm_params": additionalParams,
			}
			if tc.configLocation != "" {
				config["vertex_location"] = tc.configLocation
			}
			maps.Copy(config, tc.extraConfig)
			d := schema.TestResourceDataRaw(t, res.Schema, config)
			d.SetId("model-123")
			if err := resourceLiteLLMModelRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("read failed: %v", err)
			}

			diff, err := res.Diff(context.Background(), d.State(), terraform.NewResourceConfigRaw(config), nil)
			if err != nil {
				t.Fatalf("diff failed: %v", err)
			}
			for _, key := range []string{listKey, "vertex_location", "tpm", parallelKey, "merge_reasoning_content_in_choices", "litellm_credential_name"} {
				attr := (*terraform.ResourceAttrDiff)(nil)
				if diff != nil {
					attr = diff.Attributes[key]
				}
				got := attr != nil && attr.Old != attr.New
				if want := slices.Contains(tc.wantChanged, key); got != want {
					t.Errorf("plan shows %s change = %v, want %v", key, got, want)
				}
			}
		})
	}
}

func TestResourceLiteLLMModelReadDisplayName(t *testing.T) {
	cases := map[string]struct {
		serverBody string
		want       string
	}{
		"server value wins inside data envelope": {serverBody: modelInfoDataEnvelope("Renamed In Admin UI"), want: "Renamed In Admin UI"},
		"server value wins unwrapped":            {serverBody: modelInfoBody("Renamed In Admin UI"), want: "Renamed In Admin UI"},
		"external removal clears state":          {serverBody: modelInfoDataEnvelope(""), want: ""},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/model/info" {
					t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
				}
				w.Write([]byte(tc.serverBody))
			}))
			defer srv.Close()

			d := schema.TestResourceDataRaw(t, resourceLiteLLMModel().Schema, map[string]interface{}{
				"model_name":          "sonnet-4-5-anthropic",
				"custom_llm_provider": "anthropic",
				"base_model":          "claude-sonnet-4-5",
				"display_name":        "Claude Sonnet 4.5",
			})
			d.SetId("model-123")

			if err := resourceLiteLLMModelRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("read failed: %v", err)
			}
			if got := d.Get("display_name").(string); got != tc.want {
				t.Errorf("expected display_name %q, got %q", tc.want, got)
			}
		})
	}
}

func TestResourceLiteLLMModelReadRoutingBaseModel(t *testing.T) {
	cases := []struct {
		name       string
		params     map[string]string
		pricing    string
		wantModel  string
		wantVendor string
	}{
		{
			name:       "import without pricing metadata",
			params:     map[string]string{"model": "azure_ai/gpt-6-astra", "custom_llm_provider": "azure_ai"},
			wantModel:  "gpt-6-astra",
			wantVendor: "azure_ai",
		},
		{
			name:       "import with independent pricing metadata and nested model name",
			params:     map[string]string{"model": "openrouter/anthropic/sonnet"},
			pricing:    "anthropic/claude-sonnet",
			wantModel:  "anthropic/sonnet",
			wantVendor: "openrouter",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			info := map[string]string{"id": "model-123"}
			if tc.pricing != "" {
				info["base_model"] = tc.pricing
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodGet || r.URL.Path != "/model/info" || r.URL.Query().Get("litellm_model_id") != "model-123" {
					t.Errorf("unexpected request: %s %s", r.Method, r.URL)
				}
				err := json.NewEncoder(w).Encode(map[string]any{
					"data": []map[string]any{{"model_name": "imported-model", "litellm_params": tc.params, "model_info": info}},
				})
				if err != nil {
					t.Errorf("write model response: %v", err)
				}
			}))
			defer srv.Close()

			d := schema.TestResourceDataRaw(t, resourceLiteLLMModel().Schema, nil)
			d.SetId("model-123")
			if err := resourceLiteLLMModelRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("read imported model: %v", err)
			}
			if got := d.Get("base_model"); got != tc.wantModel {
				t.Errorf("base_model = %q, want %q", got, tc.wantModel)
			}
			if got := d.Get("custom_llm_provider"); got != tc.wantVendor {
				t.Errorf("custom_llm_provider = %q, want %q", got, tc.wantVendor)
			}
		})
	}
}

func TestResourceLiteLLMModelCreateRejectsEmptyRoutingSuffix(t *testing.T) {
	for _, baseModel := range []string{"", " "} {
		d := schema.TestResourceDataRaw(t, resourceLiteLLMModel().Schema, map[string]any{
			"model_name": "invalid-model", "custom_llm_provider": "anthropic", "base_model": baseModel,
		})
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Errorf("unexpected request for base_model %q: %s %s", baseModel, r.Method, r.URL.Path)
			w.WriteHeader(http.StatusBadRequest)
		}))
		err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "test-key", true))
		srv.Close()
		if err == nil {
			t.Errorf("expected an error for base_model %q", baseModel)
		}
	}
}

func TestResourceLiteLLMModelUpdateWritesRoutingOnlyWhenItChanges(t *testing.T) {
	for _, tc := range []struct {
		name      string
		baseModel string
		wantRoute string
		wantPrice string
	}{
		{name: "rate limit change preserves external routing and pricing", baseModel: "claude-sonnet-4-5"},
		{name: "deployment change writes the new routing and default pricing", baseModel: "new-deployment", wantRoute: "anthropic/new-deployment", wantPrice: "new-deployment"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var update struct {
				Params map[string]json.RawMessage `json:"litellm_params"`
				Info   map[string]json.RawMessage `json:"model_info"`
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == http.MethodPost && r.URL.Path == "/model/update":
					if err := json.NewDecoder(r.Body).Decode(&update); err != nil {
						t.Errorf("decode model update: %v", err)
					}
				case r.Method == http.MethodGet && r.URL.Path == "/model/info":
				default:
					t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
					w.WriteHeader(http.StatusNotFound)
					return
				}
				_, _ = w.Write([]byte(modelInfoBody("")))
			}))
			defer srv.Close()

			res := resourceLiteLLMModel()
			config := map[string]any{
				"model_name": "sonnet-4-5-anthropic", "custom_llm_provider": "anthropic", "base_model": tc.baseModel, "rpm": 7,
			}
			d := schema.TestResourceDataRaw(t, res.Schema, nil)
			d.SetId("model-123")
			client := NewClient(srv.URL, "test-key", true)
			if err := resourceLiteLLMModelRead(d, client); err != nil {
				t.Fatalf("read imported model: %v", err)
			}
			state := d.State()
			diff, err := res.Diff(context.Background(), state, terraform.NewResourceConfigRaw(config), nil)
			if err != nil {
				t.Fatalf("plan model update: %v", err)
			}
			d, err = schema.InternalMap(res.Schema).Data(state, diff)
			if err != nil {
				t.Fatalf("prepare model update: %v", err)
			}
			if err := resourceLiteLLMModelUpdate(d, client); err != nil {
				t.Fatalf("update model: %v", err)
			}
			if got := string(update.Params["rpm"]); got != "7" {
				t.Errorf("litellm_params.rpm = %s, want 7", got)
			}
			for _, field := range []struct {
				key  string
				got  json.RawMessage
				want string
			}{
				{"litellm_params.model", update.Params["model"], tc.wantRoute},
				{"model_info.base_model", update.Info["base_model"], tc.wantPrice},
			} {
				if field.want == "" {
					if field.got != nil {
						t.Errorf("expected %s to be omitted, got %s", field.key, field.got)
					}
				} else if encoded, _ := json.Marshal(field.want); string(field.got) != string(encoded) {
					t.Errorf("%s = %s, want %s", field.key, field.got, encoded)
				}
			}
		})
	}
}

func TestResourceLiteLLMModelUpdateSendsNullForRemovedParams(t *testing.T) {
	var update struct {
		Params map[string]json.RawMessage `json:"litellm_params"`
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/model/update" {
			if err := json.NewDecoder(r.Body).Decode(&update); err != nil {
				t.Errorf("decode model update: %v", err)
			}
		}
		_, _ = w.Write([]byte(modelInfoBody("")))
	}))
	defer srv.Close()

	res := resourceLiteLLMModel()
	base := map[string]any{"model_name": "sonnet-4-5-anthropic", "custom_llm_provider": "anthropic", "base_model": "claude-sonnet-4-5"}
	applied := maps.Clone(base)
	applied["thinking_enabled"] = true
	applied["reasoning_effort"] = "high"
	applied["additional_litellm_params"] = map[string]any{"guardrails": `["pii-mask"]`, "request_timeout": "600"}
	planned := maps.Clone(base)
	planned["additional_litellm_params"] = map[string]any{"request_timeout": "600"}

	created, err := res.Diff(context.Background(), nil, terraform.NewResourceConfigRaw(applied), nil)
	if err != nil {
		t.Fatalf("plan model create: %v", err)
	}
	d, err := schema.InternalMap(res.Schema).Data(nil, created)
	if err != nil {
		t.Fatalf("prepare model create: %v", err)
	}
	d.SetId("model-123")
	state := d.State()
	diff, err := res.Diff(context.Background(), state, terraform.NewResourceConfigRaw(planned), nil)
	if err != nil {
		t.Fatalf("plan model update: %v", err)
	}
	d, err = schema.InternalMap(res.Schema).Data(state, diff)
	if err != nil {
		t.Fatalf("prepare model update: %v", err)
	}
	if err := resourceLiteLLMModelUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update model: %v", err)
	}

	got := map[string]string{}
	for _, key := range []string{"thinking", "reasoning_effort", "guardrails", "request_timeout"} {
		got[key] = string(update.Params[key])
	}
	want := map[string]string{"thinking": "null", "reasoning_effort": "null", "guardrails": "null", "request_timeout": "600"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("litellm_params = %v, want %v", got, want)
	}
}

func TestResourceLiteLLMModelRefreshAndUpdateWithRoutingOverride(t *testing.T) {
	for _, tc := range []struct {
		name     string
		override map[string]any
		route    string
	}{
		{"keep the routing override", map[string]any{"model": "openai/deployment"}, "openai/deployment"},
		{"remove the routing override", map[string]any{}, "openai/gpt-4"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			params := map[string]any{"model": "openai/deployment", "custom_llm_provider": "openai", "rpm": 5}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == http.MethodPost && r.URL.Path == "/model/update":
					var update ModelRequest
					if err := json.NewDecoder(r.Body).Decode(&update); err != nil {
						t.Errorf("decode model update: %v", err)
						w.WriteHeader(http.StatusBadRequest)
						return
					}
					if got := update.LiteLLMParams["model"]; got != tc.route {
						t.Errorf("updated route = %q, want %q", got, tc.route)
					}
					maps.Copy(params, update.LiteLLMParams)
				case r.Method == http.MethodGet && r.URL.Path == "/model/info":
				default:
					t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
					w.WriteHeader(http.StatusNotFound)
					return
				}
				if err := json.NewEncoder(w).Encode(map[string]any{
					"data": []map[string]any{{"model_name": "example", "litellm_params": params, "model_info": map[string]string{"id": "model-123"}}},
				}); err != nil {
					t.Errorf("write model response: %v", err)
				}
			}))
			defer srv.Close()

			res := resourceLiteLLMModel()
			config := map[string]any{
				"model_name": "example", "custom_llm_provider": "openai", "base_model": "gpt-4", "rpm": 5,
				"additional_litellm_params": map[string]any{"model": "openai/deployment"},
			}
			d := schema.TestResourceDataRaw(t, res.Schema, config)
			d.SetId("model-123")
			client := NewClient(srv.URL, "test-key", true)
			if err := resourceLiteLLMModelRead(d, client); err != nil {
				t.Fatalf("refresh model: %v", err)
			}
			state := d.State()
			config["rpm"] = 7
			config["additional_litellm_params"] = tc.override
			diff, err := res.Diff(context.Background(), state, terraform.NewResourceConfigRaw(config), nil)
			if err != nil {
				t.Fatalf("plan model update: %v", err)
			}
			if change, ok := diff.Attributes["base_model"]; ok {
				t.Errorf("unexpected base_model change: %+v", change)
			}
			d, err = schema.InternalMap(res.Schema).Data(state, diff)
			if err != nil {
				t.Fatalf("prepare model update: %v", err)
			}
			if err := resourceLiteLLMModelUpdate(d, client); err != nil {
				t.Fatalf("update model: %v", err)
			}
			if got := d.Get("base_model"); got != "gpt-4" {
				t.Errorf("base_model after update = %q, want gpt-4", got)
			}
		})
	}
}

func TestResourceLiteLLMModelCreateOmitsEmptyTier(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/model/new" {
			var payload struct {
				ModelInfo map[string]json.RawMessage `json:"model_info"`
			}
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
				t.Errorf("decode model request: %v", err)
			}
			if tier, exists := payload.ModelInfo["tier"]; exists {
				t.Errorf("expected tier to be omitted, got %s", tier)
			}
		}
		_, _ = w.Write([]byte(modelInfoBody("")))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMModel().Schema, map[string]any{
		"model_name": "sonnet-4-5-anthropic", "custom_llm_provider": "anthropic", "base_model": "claude-sonnet-4-5", "tier": "",
	})
	if err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create without tier: %v", err)
	}
}

func TestResourceLiteLLMModelPlanKeepsStoredModeWhenUnset(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(modelInfoDataEnvelope("")))
	}))
	defer srv.Close()

	res := resourceLiteLLMModel()
	config := map[string]any{
		"model_name": "sonnet-4-5-anthropic", "custom_llm_provider": "anthropic", "base_model": "claude-sonnet-4-5",
	}
	d := schema.TestResourceDataRaw(t, res.Schema, config)
	d.SetId("model-123")
	if err := resourceLiteLLMModelRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read model: %v", err)
	}
	diff, err := res.Diff(context.Background(), d.State(), terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatalf("plan model: %v", err)
	}
	if diff != nil && diff.Attributes["mode"] != nil {
		t.Errorf("unexpected mode change: %+v", diff.Attributes["mode"])
	}
}

func TestResourceLiteLLMModelReadEmptyBodyKeepsState(t *testing.T) {
	cases := []struct {
		name       string
		serverBody string
	}{
		{name: "empty body"},
		{name: "null body", serverBody: "null"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodGet || r.URL.Path != "/model/info" {
					t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
				}
				_, _ = w.Write([]byte(tc.serverBody))
			}))
			defer srv.Close()

			d := schema.TestResourceDataRaw(t, resourceLiteLLMModel().Schema, map[string]interface{}{
				"model_name":          "sonnet-4-5-anthropic",
				"custom_llm_provider": "anthropic",
				"base_model":          "claude-sonnet-4-5",
				"display_name":        "Saved Name",
			})
			d.SetId("model-123")

			if err := resourceLiteLLMModelRead(d, NewClient(srv.URL, "test-key", true)); err == nil {
				t.Fatal("expected read error for empty response body")
			}
			if got := d.Get("display_name").(string); got != "Saved Name" {
				t.Errorf("expected display_name to remain %q, got %q", "Saved Name", got)
			}
		})
	}
}

func updateResourceData(t *testing.T, oldDisplayName, newDisplayName string) *schema.ResourceData {
	t.Helper()
	res := resourceLiteLLMModel()
	attrs := map[string]string{
		"model_name":          "sonnet-4-5-anthropic",
		"custom_llm_provider": "anthropic",
		"base_model":          "claude-sonnet-4-5",
	}
	if oldDisplayName != "" {
		attrs["display_name"] = oldDisplayName
	}
	state := &terraform.InstanceState{ID: "model-123", Attributes: attrs}
	diff, err := res.Diff(context.Background(), state, &terraform.ResourceConfig{Config: map[string]interface{}{
		"model_name":          "sonnet-4-5-anthropic",
		"custom_llm_provider": "anthropic",
		"base_model":          "claude-sonnet-4-5",
		"display_name":        newDisplayName,
	}}, nil)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	d, err := schema.InternalMap(res.Schema).Data(state, diff)
	if err != nil {
		t.Fatalf("data failed: %v", err)
	}
	return d
}

func TestResourceLiteLLMModelUpdatePatchesDisplayName(t *testing.T) {
	cases := map[string]struct {
		newName string
	}{
		"changed name is patched": {newName: "Claude Sonnet 4.5 v2"},
		"cleared name is patched": {newName: ""},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			var patchPayload map[string]interface{}
			var patchPath string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == http.MethodPost && r.URL.Path == "/model/update":
					w.Write([]byte(modelInfoBody("Claude Sonnet 4.5")))
				case r.Method == http.MethodPatch:
					patchPath = r.URL.Path
					if err := json.NewDecoder(r.Body).Decode(&patchPayload); err != nil {
						t.Errorf("failed to decode patch payload: %v", err)
					}
					w.Write([]byte(modelInfoBody(tc.newName)))
				case r.URL.Path == "/model/info":
					w.Write([]byte(modelInfoDataEnvelope(tc.newName)))
				default:
					t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer srv.Close()

			d := updateResourceData(t, "Claude Sonnet 4.5", tc.newName)
			if err := resourceLiteLLMModelUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("update failed: %v", err)
			}
			if patchPath != "/model/model-123/update" {
				t.Fatalf("expected PATCH /model/model-123/update, got %q", patchPath)
			}
			modelInfo := patchPayload["model_info"].(map[string]interface{})
			if modelInfo["display_name"] != tc.newName {
				t.Errorf("expected patched display_name %q, got %v", tc.newName, modelInfo["display_name"])
			}
			if got := d.Get("display_name").(string); got != tc.newName {
				t.Errorf("expected state display_name %q, got %q", tc.newName, got)
			}
		})
	}
}

func TestResourceLiteLLMModelUpdateSkipsPatchWhenDisplayNameUnchanged(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPatch {
			t.Errorf("unexpected PATCH %s", r.URL.Path)
		}
		w.Write([]byte(modelInfoDataEnvelope("Claude Sonnet 4.5")))
	}))
	defer srv.Close()

	d := updateResourceData(t, "Claude Sonnet 4.5", "Claude Sonnet 4.5")
	if err := resourceLiteLLMModelUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}
}

func TestModelBatchTokenLimitRoundTrip(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			var request map[string]interface{}
			if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
				t.Errorf("decode model request: %v", err)
			}
			info, ok := request["model_info"].(map[string]interface{})
			if !ok || info["batch_enqueued_token_limit"] != float64(1000) {
				t.Errorf("request model_info = %#v", request["model_info"])
			}
		}
		w.Write([]byte(`{"data":[{"model_name":"example","litellm_params":{"model":"openai/example"},"model_info":{"batch_enqueued_token_limit":2000}}]}`))
	}))
	defer srv.Close()
	res := resourceLiteLLMModel()
	d := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"model_name": "example", "custom_llm_provider": "openai", "base_model": "example",
		"batch_enqueued_token_limit": 1000,
	})
	if err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatal(err)
	}
	if got := d.Get("batch_enqueued_token_limit"); got != 2000 {
		t.Fatalf("batch_enqueued_token_limit in state = %v", got)
	}
}

func TestResourceLiteLLMModel_ModeValidation(t *testing.T) {
	validateMode := resourceLiteLLMModel().Schema["mode"].ValidateFunc

	valid := []string{
		"completion", "embedding", "image_generation", "chat", "moderation",
		"audio_transcription", "audio_speech", "rerank",
		"responses", "realtime", "image_edit", "ocr", "search", "video_generation",
		"decisions", "extraction",
	}
	for _, mode := range valid {
		if _, errs := validateMode(mode, "mode"); len(errs) != 0 {
			t.Errorf("mode %q: expected no validation error, got %v", mode, errs)
		}
	}

	if _, errs := validateMode("not_a_real_mode", "mode"); len(errs) == 0 {
		t.Error(`mode "not_a_real_mode": expected a validation error, got none`)
	}
}

func TestResourceLiteLLMModelCreateSendsWriteOnlySecrets(t *testing.T) {
	var createPayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/model/new":
			if err := json.NewDecoder(r.Body).Decode(&createPayload); err != nil {
				t.Errorf("failed to decode create payload: %v", err)
			}
			w.Write([]byte(modelInfoBody("")))
		case "/model/info":
			w.Write([]byte(modelInfoBody("")))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := resourceLiteLLMModel().Data(&terraform.InstanceState{
		Attributes: map[string]string{
			"model_name":                       "sonnet-4-5-anthropic",
			"custom_llm_provider":              "anthropic",
			"base_model":                       "claude-sonnet-4-5",
			"model_api_key_wo_version":         "1",
			"aws_secret_access_key_wo_version": "1",
			"vertex_credentials_wo_version":    "1",
		},
		RawConfig: cty.ObjectVal(map[string]cty.Value{
			"model_api_key_wo":         cty.StringVal("sk-ant-only-in-config"),
			"aws_secret_access_key_wo": cty.StringVal("aws-secret-only-in-config"),
			"vertex_credentials_wo":    cty.StringVal(`{"type":"service_account"}`),
		}),
	})

	if err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	params, ok := createPayload["litellm_params"].(map[string]interface{})
	if !ok {
		t.Fatalf("expected litellm_params object in create payload, got %v", createPayload["litellm_params"])
	}
	want := map[string]string{
		"api_key":               "sk-ant-only-in-config",
		"aws_secret_access_key": "aws-secret-only-in-config",
		"vertex_credentials":    `{"type":"service_account"}`,
	}
	for key, value := range want {
		if params[key] != value {
			t.Errorf("litellm_params.%s = %v, want %q", key, params[key], value)
		}
	}
	for _, attr := range []string{"model_api_key", "aws_secret_access_key", "vertex_credentials"} {
		if got := d.Get(attr).(string); got != "" {
			t.Errorf("in-state %s should stay empty when the _wo variant is used, got %q", attr, got)
		}
	}
}

func TestResourceLiteLLMModelSchemaRejectsSecretInStateAndWriteOnly(t *testing.T) {
	base := map[string]interface{}{
		"model_name":          "m",
		"custom_llm_provider": "openai",
		"base_model":          "gpt-4.1",
	}
	cases := map[string]struct {
		extra   map[string]interface{}
		wantErr bool
	}{
		"write-only with version": {
			extra:   map[string]interface{}{"model_api_key_wo": "sk", "model_api_key_wo_version": 1},
			wantErr: false,
		},
		"write-only without version": {
			extra:   map[string]interface{}{"model_api_key_wo": "sk"},
			wantErr: true,
		},
		"both in-state and write-only": {
			extra:   map[string]interface{}{"model_api_key": "sk", "model_api_key_wo": "sk", "model_api_key_wo_version": 1},
			wantErr: true,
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
			diags := resourceLiteLLMModel().Validate(terraform.NewResourceConfigRaw(raw))
			if diags.HasError() != tc.wantErr {
				t.Fatalf("wantErr=%v, got diags %v", tc.wantErr, diags)
			}
		})
	}
}

func TestResourceLiteLLMModelCreateSendsTokenCosts(t *testing.T) {
	var createdParams map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/model/new":
			var req struct {
				LiteLLMParams map[string]interface{} `json:"litellm_params"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Errorf("decode create payload: %v", err)
			}
			createdParams = req.LiteLLMParams
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model_name":     "cache-model",
				"litellm_params": createdParams,
				"model_info":     map[string]any{"id": "model-123"},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/model/info":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{{
					"model_name":     "cache-model",
					"litellm_params": createdParams,
					"model_info":     map[string]any{"id": "model-123"},
				}},
			})
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := resourceLiteLLMModel().Data(&terraform.InstanceState{
		Attributes: map[string]string{
			"model_name":                                   "cache-model",
			"custom_llm_provider":                          "anthropic",
			"base_model":                                   "claude-sonnet-4-5",
			"input_cost_per_million_tokens":                "3",
			"output_cost_per_million_tokens":               "15",
			"cache_read_input_cost_per_million_tokens":     "0.29",
			"cache_creation_input_cost_per_million_tokens": "3.75",
		},
		RawConfig: cty.ObjectVal(map[string]cty.Value{
			"input_cost_per_million_tokens":                cty.NumberFloatVal(3),
			"output_cost_per_million_tokens":               cty.NumberFloatVal(15),
			"cache_read_input_cost_per_million_tokens":     cty.NumberFloatVal(0.29),
			"cache_creation_input_cost_per_million_tokens": cty.NumberFloatVal(3.75),
		}),
	})

	if err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create model: %v", err)
	}

	wantSent := map[string]float64{
		"input_cost_per_token":            3.0 / 1e6,
		"output_cost_per_token":           15.0 / 1e6,
		"cache_read_input_token_cost":     0.29 / 1e6,
		"cache_creation_input_token_cost": 3.75 / 1e6,
	}
	for k, want := range wantSent {
		got, ok := createdParams[k].(float64)
		if !ok || got != want {
			t.Errorf("litellm_params[%q] = %v, want %v", k, createdParams[k], want)
		}
	}

	wantState := map[string]float64{
		"input_cost_per_million_tokens":                3,
		"output_cost_per_million_tokens":               15,
		"cache_read_input_cost_per_million_tokens":     0.29,
		"cache_creation_input_cost_per_million_tokens": 3.75,
	}
	for attr, want := range wantState {
		if got := d.Get(attr).(float64); got != want {
			t.Errorf("state[%q] = %.17g, want %.17g", attr, got, want)
		}
	}
}

func TestResourceLiteLLMModelCreateSendsExplicitZeroTokenCosts(t *testing.T) {
	var createdParams map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/model/new":
			var req struct {
				LiteLLMParams map[string]interface{} `json:"litellm_params"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Errorf("decode create payload: %v", err)
			}
			createdParams = req.LiteLLMParams
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model_name":     "zero-cost-model",
				"litellm_params": createdParams,
				"model_info":     map[string]any{"id": "model-123"},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/model/info":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{{
					"model_name":     "zero-cost-model",
					"litellm_params": createdParams,
					"model_info":     map[string]any{"id": "model-123"},
				}},
			})
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := resourceLiteLLMModel().Data(&terraform.InstanceState{
		Attributes: map[string]string{
			"model_name":                               "zero-cost-model",
			"custom_llm_provider":                      "anthropic",
			"base_model":                               "claude-sonnet-4-5",
			"input_cost_per_million_tokens":            "0",
			"cache_read_input_cost_per_million_tokens": "0",
		},
		RawConfig: cty.ObjectVal(map[string]cty.Value{
			"input_cost_per_million_tokens":                cty.NumberFloatVal(0),
			"output_cost_per_million_tokens":               cty.NullVal(cty.Number),
			"cache_read_input_cost_per_million_tokens":     cty.NumberFloatVal(0),
			"cache_creation_input_cost_per_million_tokens": cty.NullVal(cty.Number),
		}),
	})

	if err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create model: %v", err)
	}

	for _, key := range []string{"input_cost_per_token", "cache_read_input_token_cost"} {
		val, exists := createdParams[key]
		if !exists {
			t.Errorf("expected explicit zero %q to be sent", key)
		} else if got, ok := val.(float64); !ok || got != 0 {
			t.Errorf("litellm_params[%q] = %v, want 0", key, val)
		}
	}
	for _, key := range []string{"output_cost_per_token", "cache_creation_input_token_cost"} {
		if val, exists := createdParams[key]; exists {
			t.Errorf("expected unset %q to be omitted, got %v", key, val)
		}
	}
}

func TestResourceLiteLLMModelReadDetectsTokenCostDrift(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"data": []map[string]any{{
				"model_name": "drift-model",
				"litellm_params": map[string]any{
					"model":                       "anthropic/claude-sonnet-4-5",
					"custom_llm_provider":         "anthropic",
					"input_cost_per_token":        9e-6,
					"output_cost_per_token":       0.0,
					"cache_read_input_token_cost": 0.45 / 1e6,
				},
				"model_info": map[string]any{"id": "model-123"},
			}},
		})
	}))
	defer srv.Close()

	config := map[string]any{
		"model_name":                                   "drift-model",
		"custom_llm_provider":                          "anthropic",
		"base_model":                                   "claude-sonnet-4-5",
		"input_cost_per_million_tokens":                3.0,
		"output_cost_per_million_tokens":               15.0,
		"cache_read_input_cost_per_million_tokens":     0.3,
		"cache_creation_input_cost_per_million_tokens": 3.75,
	}
	res := resourceLiteLLMModel()
	d := schema.TestResourceDataRaw(t, res.Schema, config)
	d.SetId("model-123")

	if err := resourceLiteLLMModelRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read model: %v", err)
	}

	if got := d.Get("input_cost_per_million_tokens").(float64); got != 9.0 {
		t.Errorf("input_cost_per_million_tokens = %v, want 9", got)
	}
	if got := d.Get("output_cost_per_million_tokens").(float64); got != 0.0 {
		t.Errorf("output_cost_per_million_tokens = %v, want 0", got)
	}
	if got := d.Get("cache_read_input_cost_per_million_tokens").(float64); got != 0.45 {
		t.Errorf("cache_read_input_cost_per_million_tokens = %v, want 0.45", got)
	}
	if got := d.Get("cache_creation_input_cost_per_million_tokens").(float64); got != 0.0 {
		t.Errorf("removed cache_creation_input_cost_per_million_tokens = %v, want cleared (0)", got)
	}

	diff, err := res.Diff(context.Background(), d.State(), terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatalf("plan drift diff: %v", err)
	}
	for _, attr := range []string{
		"input_cost_per_million_tokens",
		"output_cost_per_million_tokens",
		"cache_read_input_cost_per_million_tokens",
		"cache_creation_input_cost_per_million_tokens",
	} {
		if diff == nil || diff.Attributes[attr] == nil {
			t.Errorf("expected drift diff for %s", attr)
		}
	}
}

func TestResourceLiteLLMModelReadSkipsOverriddenTokenCost(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"data": []map[string]any{{
				"model_name": "override-model",
				"litellm_params": map[string]any{
					"model":                       "anthropic/claude-sonnet-4-5",
					"custom_llm_provider":         "anthropic",
					"cache_read_input_token_cost": 3e-7,
				},
				"model_info": map[string]any{"id": "model-123"},
			}},
		})
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMModel().Schema, map[string]any{
		"model_name":                "override-model",
		"custom_llm_provider":       "anthropic",
		"base_model":                "claude-sonnet-4-5",
		"additional_litellm_params": map[string]any{"cache_read_input_token_cost": "0.0000003"},
	})
	d.SetId("model-123")

	if err := resourceLiteLLMModelRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read model: %v", err)
	}
	if got := d.Get("cache_read_input_cost_per_million_tokens").(float64); got != 0 {
		t.Errorf("expected dedicated cache_read_input_cost_per_million_tokens to stay unset when overridden via additional_litellm_params, got %v", got)
	}
}

func TestResourceLiteLLMModelUpdateClearsRemovedTokenCostsViaPatch(t *testing.T) {
	storedParams := map[string]any{
		"model":                           "anthropic/claude-sonnet-4-5",
		"custom_llm_provider":             "anthropic",
		"input_cost_per_token":            0.0,
		"cache_read_input_token_cost":     0.3 / 1e6,
		"cache_creation_input_token_cost": 3.75 / 1e6,
	}
	var patchPayloads []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/model/update":
			var req struct {
				LiteLLMParams map[string]any `json:"litellm_params"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Errorf("decode update payload: %v", err)
			}
			for k, v := range req.LiteLLMParams {
				if v != nil {
					storedParams[k] = v
				}
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"status": "updated"})
		case r.Method == http.MethodPatch && r.URL.Path == "/model/model-123/update":
			var req map[string]any
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Errorf("decode patch payload: %v", err)
			}
			patchPayloads = append(patchPayloads, req)
			if lp, ok := req["litellm_params"].(map[string]any); ok {
				for k, v := range lp {
					if v == nil {
						delete(storedParams, k)
					} else {
						storedParams[k] = v
					}
				}
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"status": "patched"})
		case r.Method == http.MethodGet && r.URL.Path == "/model/info":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{{
					"model_name":     "cache-model",
					"litellm_params": storedParams,
					"model_info":     map[string]any{"id": "model-123"},
				}},
			})
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	state := &terraform.InstanceState{
		ID: "model-123",
		Attributes: map[string]string{
			"id":                            "model-123",
			"model_name":                    "cache-model",
			"custom_llm_provider":           "anthropic",
			"base_model":                    "claude-sonnet-4-5",
			"input_cost_per_million_tokens": "0",
			"cache_read_input_cost_per_million_tokens":     "0.3",
			"cache_creation_input_cost_per_million_tokens": "3.75",
		},
		RawState: cty.ObjectVal(map[string]cty.Value{
			"input_cost_per_million_tokens":                cty.NumberFloatVal(0),
			"cache_read_input_cost_per_million_tokens":     cty.NumberFloatVal(0.3),
			"cache_creation_input_cost_per_million_tokens": cty.NumberFloatVal(3.75),
		}),
		RawConfig: cty.ObjectVal(map[string]cty.Value{
			"input_cost_per_million_tokens":                cty.NullVal(cty.Number),
			"cache_read_input_cost_per_million_tokens":     cty.NullVal(cty.Number),
			"cache_creation_input_cost_per_million_tokens": cty.NumberFloatVal(5.0),
		}),
	}
	diff := &terraform.InstanceDiff{
		Attributes: map[string]*terraform.ResourceAttrDiff{
			"input_cost_per_million_tokens":                {Old: "0", New: "", NewRemoved: true},
			"cache_read_input_cost_per_million_tokens":     {Old: "0.3", New: "", NewRemoved: true},
			"cache_creation_input_cost_per_million_tokens": {Old: "3.75", New: "5"},
		},
	}

	d, err := schema.InternalMap(resourceLiteLLMModel().Schema).Data(state, diff)
	if err != nil {
		t.Fatalf("prepare update data: %v", err)
	}
	if err := resourceLiteLLMModelUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update model: %v", err)
	}

	if len(patchPayloads) != 1 {
		t.Fatalf("expected 1 PATCH call for removed token costs, got %d", len(patchPayloads))
	}
	patchedParams, ok := patchPayloads[0]["litellm_params"].(map[string]any)
	if !ok {
		t.Fatalf("expected litellm_params in PATCH body, got %v", patchPayloads[0])
	}
	for _, key := range []string{"input_cost_per_token", "cache_read_input_token_cost"} {
		if val, exists := patchedParams[key]; !exists || val != nil {
			t.Errorf("PATCH litellm_params[%q] = %v (exists=%v), want explicit nil", key, val, exists)
		}
	}
	if _, exists := patchedParams["cache_creation_input_token_cost"]; exists {
		t.Errorf("kept cache_creation_input_token_cost should not be cleared in PATCH")
	}
	if got := d.Get("cache_creation_input_cost_per_million_tokens").(float64); got != 5.0 {
		t.Errorf("cache_creation_input_cost_per_million_tokens = %v, want 5", got)
	}
	if _, exists := storedParams["cache_read_input_token_cost"]; exists {
		t.Errorf("expected cache_read_input_token_cost to be removed from server params")
	}
	if _, exists := storedParams["input_cost_per_token"]; exists {
		t.Errorf("expected input_cost_per_token (previously 0) to be removed from server params")
	}
}

func TestResourceLiteLLMModelSchemaRejectsNegativeTokenCosts(t *testing.T) {
	for _, attr := range []string{
		"input_cost_per_million_tokens",
		"output_cost_per_million_tokens",
		"cache_read_input_cost_per_million_tokens",
		"cache_creation_input_cost_per_million_tokens",
	} {
		t.Run(attr, func(t *testing.T) {
			negDiags := resourceLiteLLMModel().Validate(terraform.NewResourceConfigRaw(map[string]any{
				"model_name":          "m",
				"custom_llm_provider": "anthropic",
				"base_model":          "claude-sonnet-4-5",
				attr:                  -0.01,
			}))
			if !negDiags.HasError() {
				t.Errorf("expected validation error for negative %s", attr)
			}
			zeroDiags := resourceLiteLLMModel().Validate(terraform.NewResourceConfigRaw(map[string]any{
				"model_name":          "m",
				"custom_llm_provider": "anthropic",
				"base_model":          "claude-sonnet-4-5",
				attr:                  0.0,
			}))
			if zeroDiags.HasError() {
				t.Errorf("expected 0 to be valid for %s, got %v", attr, zeroDiags)
			}
		})
	}
}

func TestResourceLiteLLMModelUpdateClearsRemovedAdditionalTokenCostViaPatch(t *testing.T) {
	storedParams := map[string]any{
		"model":                       "anthropic/claude-sonnet-4-5",
		"cache_read_input_token_cost": 0.29 / 1e6,
	}
	var patchPayloads []map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/model/update":
			var payload map[string]any
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
				t.Errorf("decode update: %v", err)
			}
			_, _ = w.Write([]byte(`{"status":"success"}`))
		case r.Method == http.MethodPatch && r.URL.Path == "/model/model-123/update":
			var payload map[string]any
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
				t.Errorf("decode patch: %v", err)
			}
			patchPayloads = append(patchPayloads, payload)
			if params, ok := payload["litellm_params"].(map[string]any); ok {
				for k, v := range params {
					if v == nil {
						delete(storedParams, k)
					} else {
						storedParams[k] = v
					}
				}
			}
			_, _ = w.Write([]byte(`{"status":"success"}`))
		case r.Method == http.MethodGet && r.URL.Path == "/model/info":
			resp := map[string]any{
				"data": []map[string]any{
					{
						"model_name":     "cache-model",
						"litellm_params": storedParams,
						"model_info": map[string]any{
							"id":         "model-123",
							"base_model": "claude-sonnet-4-5",
							"tier":       "free",
						},
					},
				},
			}
			_ = json.NewEncoder(w).Encode(resp)
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	state := &terraform.InstanceState{
		ID: "model-123",
		Attributes: map[string]string{
			"id":                          "model-123",
			"model_name":                  "cache-model",
			"custom_llm_provider":         "anthropic",
			"base_model":                  "claude-sonnet-4-5",
			"additional_litellm_params.%": "1",
			"additional_litellm_params.cache_read_input_token_cost": "0.00000029",
		},
	}
	diff := &terraform.InstanceDiff{
		Attributes: map[string]*terraform.ResourceAttrDiff{
			"additional_litellm_params.%":                           {Old: "1", New: "0"},
			"additional_litellm_params.cache_read_input_token_cost": {Old: "0.00000029", New: "", NewRemoved: true},
		},
	}

	d, err := schema.InternalMap(resourceLiteLLMModel().Schema).Data(state, diff)
	if err != nil {
		t.Fatalf("prepare update data: %v", err)
	}
	if err := resourceLiteLLMModelUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update model: %v", err)
	}

	if len(patchPayloads) != 1 {
		t.Fatalf("expected 1 PATCH call for removed additional token cost, got %d", len(patchPayloads))
	}
	patchedParams, ok := patchPayloads[0]["litellm_params"].(map[string]any)
	if !ok {
		t.Fatalf("expected litellm_params in PATCH body, got %v", patchPayloads[0])
	}
	if val, exists := patchedParams["cache_read_input_token_cost"]; !exists || val != nil {
		t.Errorf("PATCH litellm_params[cache_read_input_token_cost] = %v (exists=%v), want explicit nil", val, exists)
	}
	if _, exists := storedParams["cache_read_input_token_cost"]; exists {
		t.Errorf("expected cache_read_input_token_cost to be removed from server params")
	}
}

func TestResourceLiteLLMModelHighPrecisionTokenCostNoSpuriousDiff(t *testing.T) {
	highPrecision := 0.3333333333333333
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := map[string]any{
			"data": []map[string]any{
				{
					"model_name": "precision-model",
					"litellm_params": map[string]any{
						"model":                       "anthropic/claude-sonnet-4-5",
						"input_cost_per_token":        0.29 / 1e6,
						"cache_read_input_token_cost": highPrecision / 1e6,
					},
					"model_info": map[string]any{
						"id":         "model-123",
						"base_model": "claude-sonnet-4-5",
						"tier":       "free",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer srv.Close()

	res := resourceLiteLLMModel()
	config := map[string]any{
		"model_name":                               "precision-model",
		"custom_llm_provider":                      "anthropic",
		"base_model":                               "claude-sonnet-4-5",
		"input_cost_per_million_tokens":            0.29,
		"cache_read_input_cost_per_million_tokens": highPrecision,
	}
	d := schema.TestResourceDataRaw(t, res.Schema, config)
	d.SetId("model-123")
	if err := resourceLiteLLMModelRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read model: %v", err)
	}
	if got := d.Get("input_cost_per_million_tokens").(float64); got != 0.29 {
		t.Errorf("input_cost_per_million_tokens = %.17g, want 0.29", got)
	}
	if got := d.Get("cache_read_input_cost_per_million_tokens").(float64); got != highPrecision {
		t.Errorf("cache_read_input_cost_per_million_tokens = %.17g, want %.17g", got, highPrecision)
	}

	diff, err := res.Diff(context.Background(), d.State(), terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatalf("plan model: %v", err)
	}
	for _, attr := range []string{"input_cost_per_million_tokens", "cache_read_input_cost_per_million_tokens"} {
		if diff != nil && diff.Attributes[attr] != nil {
			t.Errorf("unexpected diff on %s: %+v", attr, diff.Attributes[attr])
		}
	}

	if tokenCostDiffSuppress("", "", "0", nil) {
		t.Errorf("expected empty vs 0 not to be suppressed")
	}
	if tokenCostDiffSuppress("", "0", "", nil) {
		t.Errorf("expected 0 vs empty not to be suppressed")
	}
	if tokenCostDiffSuppress("", "0.29", "0.9", nil) {
		t.Errorf("expected real price drift 0.29 vs 0.9 not to be suppressed")
	}
}

func modelInfoBodyWithGroups(groups interface{}) string {
	var body map[string]interface{}
	_ = json.Unmarshal([]byte(modelInfoBody("")), &body)
	body["model_info"].(map[string]interface{})["access_groups"] = groups
	b, _ := json.Marshal(body)
	return string(b)
}

func TestResourceLiteLLMModelCreateAccessGroups(t *testing.T) {
	cases := map[string]struct {
		config  map[string]interface{}
		want    []interface{}
		present bool
	}{
		"configured groups are sent": {config: map[string]interface{}{"access_groups": []interface{}{"team-a", "team-b"}}, want: []interface{}{"team-a", "team-b"}, present: true},
		"unset sends nothing":        {config: map[string]interface{}{}},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			var createPayload map[string]interface{}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/model/new":
					_ = json.NewDecoder(r.Body).Decode(&createPayload)
					w.Write([]byte(modelInfoBody("")))
				case "/model/info":
					w.Write([]byte(modelInfoBodyWithGroups([]string{"team-b", "team-a"})))
				default:
					t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
				}
			}))
			defer srv.Close()

			cfg := map[string]interface{}{
				"model_name":          "sonnet-4-5-anthropic",
				"custom_llm_provider": "anthropic",
				"base_model":          "claude-sonnet-4-5",
				"model_api_key":       "<API_KEY>",
			}
			maps.Copy(cfg, tc.config)
			d := schema.TestResourceDataRaw(t, resourceLiteLLMModel().Schema, cfg)
			if err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("create failed: %v", err)
			}
			modelInfo := createPayload["model_info"].(map[string]interface{})
			got, present := modelInfo["access_groups"]
			if present != tc.present {
				t.Fatalf("access_groups present=%v, want %v (%v)", present, tc.present, got)
			}
			if present {
				sent := got.([]interface{})
				slices.SortFunc(sent, func(a, b interface{}) int { return compareStrings(a.(string), b.(string)) })
				if !reflect.DeepEqual(sent, tc.want) {
					t.Errorf("sent %v, want %v", sent, tc.want)
				}
			}
			if n := d.Get("access_groups").(*schema.Set).Len(); n != 2 {
				t.Errorf("expected 2 groups read back into state regardless of order, got %d", n)
			}
		})
	}
}

func compareStrings(a, b string) int {
	if a < b {
		return -1
	}
	if a > b {
		return 1
	}
	return 0
}

func updateResourceDataWithGroups(t *testing.T, oldGroups, newGroups []interface{}) *schema.ResourceData {
	t.Helper()
	res := resourceLiteLLMModel()
	attrs := map[string]string{
		"model_name":          "sonnet-4-5-anthropic",
		"custom_llm_provider": "anthropic",
		"base_model":          "claude-sonnet-4-5",
		"access_groups.#":     "0",
	}
	for _, g := range oldGroups {
		attrs["access_groups.#"] = "1"
		attrs["access_groups."+strconv.Itoa(schema.HashSchema(&schema.Schema{Type: schema.TypeString})(g))] = g.(string)
	}
	state := &terraform.InstanceState{ID: "model-123", Attributes: attrs}
	cfg := map[string]interface{}{
		"model_name":          "sonnet-4-5-anthropic",
		"custom_llm_provider": "anthropic",
		"base_model":          "claude-sonnet-4-5",
	}
	if newGroups != nil {
		cfg["access_groups"] = newGroups
	}
	diff, err := res.Diff(context.Background(), state, &terraform.ResourceConfig{Config: cfg}, nil)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	d, err := schema.InternalMap(res.Schema).Data(state, diff)
	if err != nil {
		t.Fatalf("data failed: %v", err)
	}
	return d
}

func TestResourceLiteLLMModelUpdateAccessGroups(t *testing.T) {
	var patches []map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPatch:
			var p map[string]interface{}
			_ = json.NewDecoder(r.Body).Decode(&p)
			patches = append(patches, p)
			w.Write([]byte(modelInfoBody("")))
		case r.URL.Path == "/model/update":
			w.Write([]byte(modelInfoBody("")))
		case r.URL.Path == "/model/info":
			w.Write([]byte(modelInfoDataEnvelope("")))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
	}))
	defer srv.Close()
	client := NewClient(srv.URL, "test-key", true)

	d := updateResourceDataWithGroups(t, []interface{}{"old"}, []interface{}{"new"})
	if err := resourceLiteLLMModelUpdate(d, client); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	if len(patches) != 1 {
		t.Fatalf("expected 1 PATCH, got %d", len(patches))
	}
	mi := patches[0]["model_info"].(map[string]interface{})
	if !reflect.DeepEqual(mi["access_groups"], []interface{}{"new"}) {
		t.Errorf("patched access_groups %v, want [new]", mi["access_groups"])
	}
	if _, has := mi["display_name"]; has {
		t.Errorf("access_groups patch must not carry display_name, got %v", mi["display_name"])
	}

	patches = nil
	d = updateResourceDataWithGroups(t, []interface{}{"old"}, []interface{}{})
	if err := resourceLiteLLMModelUpdate(d, client); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	mi = patches[0]["model_info"].(map[string]interface{})
	if !reflect.DeepEqual(mi["access_groups"], []interface{}{}) {
		t.Errorf("expected explicit [] to clear groups, got %v", mi["access_groups"])
	}
}

func TestResourceLiteLLMModelUpdateOmittedAccessGroupsNoPatchNoDiff(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPatch {
			t.Errorf("unexpected PATCH %s", r.URL.Path)
		}
		if r.URL.Path == "/model/update" {
			var p map[string]interface{}
			_ = json.NewDecoder(r.Body).Decode(&p)
			if _, has := p["model_info"].(map[string]interface{})["access_groups"]; has {
				t.Errorf("access_groups must not be sent when omitted from config")
			}
			w.Write([]byte(modelInfoBody("")))
			return
		}
		w.Write([]byte(`{"data": [` + modelInfoBodyWithGroups([]string{"from-access-group-resource"}) + `]}`))
	}))
	defer srv.Close()

	d := updateResourceDataWithGroups(t, []interface{}{"from-access-group-resource"}, nil)
	if d.HasChange("access_groups") {
		t.Fatalf("omitted access_groups must not plan a change when the server reports groups")
	}
	if err := resourceLiteLLMModelUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	if got := d.Get("access_groups").(*schema.Set).List(); !reflect.DeepEqual(got, []interface{}{"from-access-group-resource"}) {
		t.Errorf("state groups %v", got)
	}
}

func TestResourceLiteLLMModelReadToleratesNonListAccessGroups(t *testing.T) {
	cases := map[string]struct {
		stored interface{}
		want   []interface{}
	}{
		"text":            {stored: "ab", want: []interface{}{"a", "b"}},
		"empty text":      {stored: "", want: []interface{}{}},
		"object":          {stored: map[string]interface{}{"team-a": true}, want: []interface{}{}},
		"number":          {stored: 5, want: []interface{}{}},
		"non-string item": {stored: []interface{}{"team-a", 1, 1.5}, want: []interface{}{"team-a", "1", "1.5"}},
		"constant items":  {stored: []interface{}{true, false, nil}, want: []interface{}{"True", "False", "None"}},
		"nested items":    {stored: []interface{}{[]string{"n"}, map[string]int{"k": 1}}, want: []interface{}{`["n"]`, `{"k":1}`}},
		"null":            {stored: nil, want: []interface{}{}},
		"list":            {stored: []interface{}{"team-a"}, want: []interface{}{"team-a"}},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Write([]byte(`{"data": [` + modelInfoBodyWithGroups(tc.stored) + `]}`))
			}))
			defer srv.Close()

			d := schema.TestResourceDataRaw(t, resourceLiteLLMModel().Schema, map[string]interface{}{})
			d.SetId("model-123")
			if err := resourceLiteLLMModelRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("read failed: %v", err)
			}
			if got := d.Get("access_groups").(*schema.Set); !got.Equal(schema.NewSet(got.F, tc.want)) {
				t.Errorf("access_groups in state %v, want %v", got.List(), tc.want)
			}
			if got := d.Get("mode").(string); got != "chat" {
				t.Errorf("mode in state %q, want the rest of the model to be read", got)
			}
		})
	}
}

func TestResourceLiteLLMModelRecreateSendsOnlyConfiguredAccessGroups(t *testing.T) {
	cases := map[string]struct {
		config cty.Value
		want   interface{}
	}{
		"omitted":    {config: cty.NullVal(cty.Set(cty.String)), want: nil},
		"configured": {config: cty.SetVal([]cty.Value{cty.StringVal("stored")}), want: []interface{}{"stored"}},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			var created map[string]interface{}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/model/update":
					w.WriteHeader(http.StatusBadRequest)
					w.Write([]byte(`{"error": {"message": "model not found"}}`))
				case "/model/new":
					_ = json.NewDecoder(r.Body).Decode(&created)
					w.Write([]byte(modelInfoBody("")))
				default:
					w.Write([]byte(modelInfoDataEnvelope("")))
				}
			}))
			defer srv.Close()

			res := resourceLiteLLMModel()
			state := &terraform.InstanceState{ID: "model-123", Attributes: map[string]string{
				"model_name":          "sonnet-4-5-anthropic",
				"custom_llm_provider": "anthropic",
				"base_model":          "claude-sonnet-4-5",
				"access_groups.#":     "1",
				"access_groups." + strconv.Itoa(schema.HashSchema(&schema.Schema{Type: schema.TypeString})("stored")): "stored",
			}}
			diff := &terraform.InstanceDiff{RawConfig: cty.ObjectVal(map[string]cty.Value{"access_groups": tc.config})}
			d, err := schema.InternalMap(res.Schema).Data(state, diff)
			if err != nil {
				t.Fatalf("data failed: %v", err)
			}
			if err := resourceLiteLLMModelUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("update failed: %v", err)
			}
			if created == nil {
				t.Fatal("expected the missing model to be recreated")
			}
			if got := created["model_info"].(map[string]interface{})["access_groups"]; !reflect.DeepEqual(got, tc.want) {
				t.Errorf("recreate sent access_groups %v, want %v", got, tc.want)
			}
		})
	}
}

func TestResourceLiteLLMModelCodexPriority(t *testing.T) {
	cases := []struct {
		name     string
		config   cty.Value
		wantSent bool
		wantVal  float64
	}{
		{name: "explicit zero", config: cty.NumberIntVal(0), wantSent: true, wantVal: 0},
		{name: "positive", config: cty.NumberIntVal(10), wantSent: true, wantVal: 10},
		{name: "negative", config: cty.NumberIntVal(-5), wantSent: true, wantVal: -5},
		{name: "omitted", config: cty.NullVal(cty.Number), wantSent: false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var createPayload map[string]interface{}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				modelInfo := map[string]interface{}{
					"id":         "model-123",
					"db_model":   true,
					"base_model": "gpt-5",
					"tier":       "free",
					"mode":       "chat",
				}
				if tc.wantSent {
					modelInfo["codex_priority"] = int(tc.wantVal)
				}
				respBody, _ := json.Marshal(map[string]interface{}{
					"model_name":     "codex-model",
					"litellm_params": map[string]interface{}{"model": "openai/gpt-5", "custom_llm_provider": "openai"},
					"model_info":     modelInfo,
				})
				switch r.URL.Path {
				case "/model/new":
					if err := json.NewDecoder(r.Body).Decode(&createPayload); err != nil {
						t.Errorf("failed to decode create payload: %v", err)
					}
					w.Write(respBody)
				case "/model/info":
					w.Write([]byte(`{"data":[` + string(respBody) + `]}`))
				default:
					t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer srv.Close()

			res := resourceLiteLLMModel()
			attrs := map[string]string{
				"model_name":          "codex-model",
				"custom_llm_provider": "openai",
				"base_model":          "gpt-5",
				"mode":                "chat",
			}
			diffAttrs := map[string]*terraform.ResourceAttrDiff{}
			if tc.wantSent {
				valStr := strconv.Itoa(int(tc.wantVal))
				attrs["codex_priority"] = valStr
				diffAttrs["codex_priority"] = &terraform.ResourceAttrDiff{New: valStr}
			}
			diff := &terraform.InstanceDiff{
				Attributes: diffAttrs,
				RawConfig:  cty.ObjectVal(map[string]cty.Value{"codex_priority": tc.config}),
			}
			d, err := schema.InternalMap(res.Schema).Data(&terraform.InstanceState{Attributes: attrs}, diff)
			if err != nil {
				t.Fatalf("data failed: %v", err)
			}

			if err := resourceLiteLLMModelCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("create failed: %v", err)
			}

			info := createPayload["model_info"].(map[string]interface{})
			gotVal, sent := info["codex_priority"]
			if sent != tc.wantSent {
				t.Fatalf("codex_priority sent = %v (val=%v), want %v", sent, gotVal, tc.wantSent)
			}
			if tc.wantSent && gotVal != tc.wantVal {
				t.Errorf("codex_priority = %v, want %v", gotVal, tc.wantVal)
			}
			if tc.wantSent && d.Get("codex_priority").(int) != int(tc.wantVal) {
				t.Errorf("state codex_priority = %v, want %v", d.Get("codex_priority"), int(tc.wantVal))
			}
		})
	}
}

func TestResourceLiteLLMModelCodexPriorityUpdateAndOmissionConvergence(t *testing.T) {
	var updatePayloads []map[string]interface{}
	storedPriority := 10
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/model/update":
			var payload map[string]interface{}
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
				t.Errorf("failed to decode update payload: %v", err)
			}
			updatePayloads = append(updatePayloads, payload)
			if info, ok := payload["model_info"].(map[string]interface{}); ok {
				if v, ok := info["codex_priority"].(float64); ok {
					storedPriority = int(v)
				}
			}
		case "/model/info":
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			return
		}
		respBody, _ := json.Marshal(map[string]interface{}{
			"model_name":     "codex-model",
			"litellm_params": map[string]interface{}{"model": "openai/gpt-5", "custom_llm_provider": "openai"},
			"model_info": map[string]interface{}{
				"id":             "model-123",
				"db_model":       true,
				"base_model":     "gpt-5",
				"tier":           "free",
				"mode":           "chat",
				"codex_priority": storedPriority,
			},
		})
		if r.URL.Path == "/model/info" {
			w.Write([]byte(`{"data":[` + string(respBody) + `]}`))
			return
		}
		w.Write(respBody)
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "<API_KEY>", true)
	res := resourceLiteLLMModel()
	state := &terraform.InstanceState{
		ID: "model-123",
		Attributes: map[string]string{
			"model_name":          "codex-model",
			"custom_llm_provider": "openai",
			"base_model":          "gpt-5",
			"tier":                "free",
			"mode":                "chat",
			"codex_priority":      "10",
		},
	}

	omittedCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"model_name":          "codex-model",
		"custom_llm_provider": "openai",
		"base_model":          "gpt-5",
		"tier":                "free",
		"mode":                "chat",
	})
	omittedDiff, err := res.Diff(context.Background(), state, omittedCfg, client)
	if err != nil {
		t.Fatalf("diff with omitted codex_priority failed: %v", err)
	}
	if omittedDiff != nil && !omittedDiff.Empty() {
		if _, hasPriorityDiff := omittedDiff.Attributes["codex_priority"]; hasPriorityDiff {
			t.Fatalf("omitting codex_priority should not plan a diff, got %+v", omittedDiff.Attributes["codex_priority"])
		}
	}

	zeroCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"model_name":          "codex-model",
		"custom_llm_provider": "openai",
		"base_model":          "gpt-5",
		"tier":                "free",
		"mode":                "chat",
		"codex_priority":      0,
	})
	zeroDiff, err := res.Diff(context.Background(), state, zeroCfg, client)
	if err != nil {
		t.Fatalf("diff with explicit zero codex_priority failed: %v", err)
	}
	if zeroDiff == nil || zeroDiff.Attributes["codex_priority"] == nil {
		t.Fatalf("explicit codex_priority = 0 should plan a diff from 10 to 0, got %+v", zeroDiff)
	}
	zeroDiff.RawConfig = cty.ObjectVal(map[string]cty.Value{
		"codex_priority": cty.NumberIntVal(0),
	})
	dZero, err := schema.InternalMap(res.Schema).Data(state, zeroDiff)
	if err != nil {
		t.Fatalf("data for explicit zero update failed: %v", err)
	}
	if err := resourceLiteLLMModelUpdate(dZero, client); err != nil {
		t.Fatalf("update with explicit zero codex_priority failed: %v", err)
	}
	if len(updatePayloads) != 1 {
		t.Fatalf("expected 1 /model/update call, got %d", len(updatePayloads))
	}
	info := updatePayloads[0]["model_info"].(map[string]interface{})
	if got, ok := info["codex_priority"]; !ok || got != float64(0) {
		t.Fatalf("expected codex_priority=0 in /model/update payload, got present=%v val=%v", ok, got)
	}
	if dZero.Get("codex_priority").(int) != 0 {
		t.Fatalf("expected state codex_priority=0, got %v", dZero.Get("codex_priority"))
	}
}

func TestResourceLiteLLMModelReasoningEffortValidation(t *testing.T) {
	validate := resourceLiteLLMModel().Schema["reasoning_effort"].ValidateFunc
	for _, valid := range []string{"none", "minimal", "low", "medium", "high", "xhigh", "max", "default"} {
		if _, errs := validate(valid, "reasoning_effort"); len(errs) != 0 {
			t.Errorf("expected reasoning_effort %q to be valid, got %v", valid, errs)
		}
	}
	if _, errs := validate("ultra", "reasoning_effort"); len(errs) == 0 {
		t.Error("expected invalid reasoning_effort to fail validation")
	}
}
