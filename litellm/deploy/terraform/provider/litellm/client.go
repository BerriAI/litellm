package litellm

import (
	"bytes"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strings"

	"golang.org/x/net/idna"
)

const keyStatusDeleted = "deleted"

type Client struct {
	APIBase            string
	APIKey             string
	Headers            map[string]string
	httpClient         *http.Client
	InsecureSkipVerify bool
}

type apiError struct {
	StatusCode int
	Body       string
}

func (e *apiError) Error() string {
	return fmt.Sprintf("API request failed with status code %d: %s", e.StatusCode, e.Body)
}

func isNotFound(err error) bool {
	var apiErr *apiError
	return errors.As(err, &apiErr) && apiErr.StatusCode == http.StatusNotFound
}

func NewClient(apiBase, apiKey string, insecureSkipVerify bool) *Client {
	tr := &http.Transport{
		TLSClientConfig: &tls.Config{InsecureSkipVerify: insecureSkipVerify},
	}

	return &Client{
		APIBase:            apiBase,
		APIKey:             apiKey,
		httpClient:         &http.Client{Transport: tr, CheckRedirect: refuseCrossOriginRedirect},
		InsecureSkipVerify: insecureSkipVerify,
	}
}

// Go's default policy sends x-api-key and the provider's headers to any host a redirect names.
func refuseCrossOriginRedirect(req *http.Request, via []*http.Request) error {
	if len(via) >= 10 {
		return errors.New("stopped after 10 redirects")
	}
	first := via[0].URL
	firstHost, firstErr := comparableHost(first)
	nextHost, nextErr := comparableHost(req.URL)
	if firstErr != nil || nextErr != nil || nextHost != firstHost {
		return fmt.Errorf("refusing to follow a redirect from %s to another host, %s", first.Host, req.URL.Host)
	}
	if previous := via[len(via)-1].URL; previous.Scheme == "https" && req.URL.Scheme != "https" {
		return fmt.Errorf("refusing to follow a redirect from https to %s on %s", req.URL.Scheme, req.URL.Host)
	}
	return nil
}

func comparableHost(u *url.URL) (string, error) {
	host, err := idna.Lookup.ToASCII(u.Hostname())
	if err != nil {
		return "", err
	}
	port := u.Port()
	if port == "" || (u.Scheme == "https" && port == "443") || (u.Scheme == "http" && port == "80") {
		return host, nil
	}
	return net.JoinHostPort(host, port), nil
}

func (c *Client) do(req *http.Request) (*http.Response, error) {
	resp, err := c.httpClient.Do(req)
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		requested := *req.URL
		requested.RawQuery = ""
		urlErr.URL = requested.Redacted()
	}
	return resp, err
}

// Organization member methods
func (c *Client) AddOrganizationMember(data map[string]interface{}) (map[string]interface{}, error) {
	return c.sendRequest("POST", "/organization/member_add", data)
}

func (c *Client) UpdateOrganizationMember(data map[string]interface{}) (map[string]interface{}, error) {
	return c.sendRequest("PATCH", "/organization/member_update", data)
}

func (c *Client) DeleteOrganizationMember(data map[string]interface{}) (map[string]interface{}, error) {
	return c.sendRequest("DELETE", "/organization/member_delete", data)
}

// Key-related methods
func (c *Client) CreateKey(key *Key) (*Key, error) {
	resp, err := c.sendRequest("POST", "/key/generate", key)
	if err != nil {
		return nil, err
	}

	return c.parseKeyResponse(resp)
}

func (c *Client) GetKey(keyID string) (*Key, error) {
	resp, err := c.sendRequest("GET", fmt.Sprintf("/key/info?key=%s", keyID), nil)
	if isNotFound(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}

	// /key/info nests the key's fields under "info"; only "key" itself is
	// top-level. Without unwrapping, reads map nothing back into state.
	if info, ok := resp["info"].(map[string]interface{}); ok {
		if status, _ := info["status"].(string); status == keyStatusDeleted {
			return nil, nil
		}
		if _, present := info["key"]; !present {
			if k, ok := resp["key"].(string); ok {
				info["key"] = k
			}
		}
		hoistKeyFieldsStoredInMetadata(info)
		return c.parseKeyResponse(info)
	}

	return c.parseKeyResponse(resp)
}

var keyFieldsStoredInMetadata = []string{
	"model_rpm_limit",
	"model_tpm_limit",
	"guardrails",
	"tags",
	"enforced_params",
	"allowed_passthrough_routes",
	"rpm_limit_type",
	"tpm_limit_type",
	"prompts",
}

func hoistKeyFieldsStoredInMetadata(info map[string]interface{}) {
	metadata, ok := info["metadata"].(map[string]interface{})
	if !ok {
		return
	}
	for _, field := range keyFieldsStoredInMetadata {
		if existing, present := info[field]; present && existing != nil {
			continue
		}
		if v, present := metadata[field]; present {
			info[field] = v
		}
	}
}

// RestoreKeyRoutes re-applies a declared allowed_routes to a freshly
// generated key, whose key_type preset replaced the declared list.
// /key/update validates permissions and model_max_budget as non-null and
// keeps the stored value for every field absent from the body, so this
// carries exactly the routes plus those two required objects. Their values
// must be the ones just stored for the key: sending empty objects would
// clear configured or server-defaulted restrictions, and sending the whole
// create payload would rewrite fields the config never declared (such as
// team-inherited model rate limits).
func (c *Client) RestoreKeyRoutes(keyID string, routes []string, permissions, modelMaxBudget map[string]interface{}) (*Key, error) {
	if permissions == nil {
		permissions = map[string]interface{}{}
	}
	if modelMaxBudget == nil {
		modelMaxBudget = map[string]interface{}{}
	}
	updateData := map[string]interface{}{
		"key":              keyID,
		"allowed_routes":   routes,
		"permissions":      permissions,
		"model_max_budget": modelMaxBudget,
	}
	resp, err := c.sendRequest("POST", "/key/update", updateData)
	if err != nil {
		return nil, err
	}
	return c.parseKeyResponse(resp)
}

func (c *Client) UpdateKey(key *Key) (*Key, error) {
	// Create a new map with only the fields that can be updated
	updateData := map[string]interface{}{
		"key":              key.Key,
		"team_id":          key.TeamID,
		"key_alias":        key.KeyAlias,
		"aliases":          key.Aliases,
		"permissions":      key.Permissions,
		"model_max_budget": key.ModelMaxBudget,
		"blocked":          key.Blocked,
	}

	// The proxy keeps the stored metadata only when the field is absent, so nil means omit.
	if key.Metadata != nil {
		updateData["metadata"] = key.Metadata
	}
	if key.ModelRPMLimit != nil {
		updateData["model_rpm_limit"] = key.ModelRPMLimit
	}
	if key.ModelTPMLimit != nil {
		updateData["model_tpm_limit"] = key.ModelTPMLimit
	}

	// The proxy rejects an empty-string budget_duration with a 400, so only
	// send it when set.
	if key.BudgetDuration != "" {
		updateData["budget_duration"] = key.BudgetDuration
	}
	if key.Duration != "" {
		updateData["duration"] = key.Duration
	}

	// Only add pointer fields if they are explicitly set
	if key.MaxBudget != nil {
		updateData["max_budget"] = *key.MaxBudget
	}
	if key.SoftBudget != nil {
		updateData["soft_budget"] = *key.SoftBudget
	}
	if key.MaxParallelRequests != nil {
		updateData["max_parallel_requests"] = *key.MaxParallelRequests
	}
	if key.TPMLimit != nil {
		updateData["tpm_limit"] = *key.TPMLimit
	}
	if key.RPMLimit != nil {
		updateData["rpm_limit"] = *key.RPMLimit
	}

	// Only add array fields if they are non-empty
	if len(key.Models) > 0 {
		updateData["models"] = key.Models
	}
	if len(key.Guardrails) > 0 {
		updateData["guardrails"] = key.Guardrails
	}
	if len(key.Tags) > 0 {
		updateData["tags"] = key.Tags
	}
	if key.BudgetID != "" {
		updateData["budget_id"] = key.BudgetID
	}
	if len(key.EnforcedParams) > 0 {
		updateData["enforced_params"] = key.EnforcedParams
	}
	if len(key.AllowedRoutes) > 0 {
		updateData["allowed_routes"] = key.AllowedRoutes
	}
	if len(key.AllowedPassthroughRoutes) > 0 {
		updateData["allowed_passthrough_routes"] = key.AllowedPassthroughRoutes
	}
	if key.RPMLimitType != "" {
		updateData["rpm_limit_type"] = key.RPMLimitType
	}
	if key.TPMLimitType != "" {
		updateData["tpm_limit_type"] = key.TPMLimitType
	}
	if len(key.Prompts) > 0 {
		updateData["prompts"] = key.Prompts
	}
	if key.OrganizationID != "" {
		updateData["organization_id"] = key.OrganizationID
	}

	resp, err := c.sendRequest("POST", "/key/update", updateData)
	if err != nil {
		return nil, err
	}

	return c.parseKeyResponse(resp)
}

func (c *Client) DeleteKey(keyID string) error {
	payload := map[string]interface{}{
		"keys": []string{keyID},
	}
	_, err := c.sendRequest("POST", "/key/delete", payload)
	return err
}

func (c *Client) parseKeyResponse(resp map[string]interface{}) (*Key, error) {
	if resp == nil {
		return nil, fmt.Errorf("received nil response")
	}

	createdKey := &Key{}

	for k, v := range resp {
		if v == nil {
			continue
		}

		switch k {
		case "key":
			if s, ok := v.(string); ok {
				createdKey.Key = s
			}
		case "token_id":
			if s, ok := v.(string); ok {
				createdKey.TokenID = s
			}
		case "key_type":
			if s, ok := v.(string); ok {
				createdKey.KeyType = s
			}
		case "models":
			if models, ok := v.([]interface{}); ok {
				createdKey.Models = make([]string, len(models))
				for i, model := range models {
					if s, ok := model.(string); ok {
						createdKey.Models[i] = s
					}
				}
			}
		case "spend":
			if f, ok := v.(float64); ok {
				createdKey.Spend = f
			}
		case "max_budget":
			if f, ok := v.(float64); ok {
				createdKey.MaxBudget = &f
			}
		case "user_id":
			if s, ok := v.(string); ok {
				createdKey.UserID = s
			}
		case "team_id":
			if s, ok := v.(string); ok {
				createdKey.TeamID = s
			}
		case "max_parallel_requests":
			if i, ok := v.(float64); ok {
				val := int(i)
				createdKey.MaxParallelRequests = &val
			}
		case "metadata":
			if m, ok := v.(map[string]interface{}); ok {
				createdKey.Metadata = m
			}
		case "tpm_limit":
			if i, ok := v.(float64); ok {
				val := int(i)
				createdKey.TPMLimit = &val
			}
		case "rpm_limit":
			if i, ok := v.(float64); ok {
				val := int(i)
				createdKey.RPMLimit = &val
			}
		case "budget_duration":
			if s, ok := v.(string); ok {
				createdKey.BudgetDuration = s
			}
		case "soft_budget":
			if f, ok := v.(float64); ok {
				createdKey.SoftBudget = &f
			}
		case "key_alias":
			if s, ok := v.(string); ok {
				createdKey.KeyAlias = s
			}
		case "duration":
			if s, ok := v.(string); ok {
				createdKey.Duration = s
			}
		case "aliases":
			if m, ok := v.(map[string]interface{}); ok {
				createdKey.Aliases = m
			}
		case "config":
			if m, ok := v.(map[string]interface{}); ok {
				createdKey.Config = m
			}
		case "permissions":
			if m, ok := v.(map[string]interface{}); ok {
				createdKey.Permissions = m
			}
		case "model_max_budget":
			if m, ok := v.(map[string]interface{}); ok {
				createdKey.ModelMaxBudget = m
			}
		case "model_rpm_limit":
			if m, ok := v.(map[string]interface{}); ok {
				createdKey.ModelRPMLimit = m
			}
		case "model_tpm_limit":
			if m, ok := v.(map[string]interface{}); ok {
				createdKey.ModelTPMLimit = m
			}
		case "guardrails":
			if guardrails, ok := v.([]interface{}); ok {
				createdKey.Guardrails = make([]string, len(guardrails))
				for i, guardrail := range guardrails {
					if s, ok := guardrail.(string); ok {
						createdKey.Guardrails[i] = s
					}
				}
			}
		case "blocked":
			if b, ok := v.(bool); ok {
				createdKey.Blocked = b
			}
		case "tags":
			if tags, ok := v.([]interface{}); ok {
				createdKey.Tags = make([]string, len(tags))
				for i, tag := range tags {
					if s, ok := tag.(string); ok {
						createdKey.Tags[i] = s
					}
				}
			}
		case "budget_id":
			if s, ok := v.(string); ok {
				createdKey.BudgetID = s
			}
		case "enforced_params":
			createdKey.EnforcedParams = toStringSlice(v)
		case "allowed_routes":
			createdKey.AllowedRoutes = toStringSlice(v)
		case "allowed_passthrough_routes":
			createdKey.AllowedPassthroughRoutes = toStringSlice(v)
		case "rpm_limit_type":
			if s, ok := v.(string); ok {
				createdKey.RPMLimitType = s
			}
		case "tpm_limit_type":
			if s, ok := v.(string); ok {
				createdKey.TPMLimitType = s
			}
		case "prompts":
			createdKey.Prompts = toStringSlice(v)
		case "organization_id":
			if s, ok := v.(string); ok {
				createdKey.OrganizationID = s
			}
		case "project_id":
			if s, ok := v.(string); ok {
				createdKey.ProjectID = s
			}
		}
	}

	return createdKey, nil
}

func (c *Client) sendRequest(method, path string, body interface{}) (map[string]interface{}, error) {
	url := c.APIBase + path

	var req *http.Request
	var err error

	if body != nil {
		jsonBody, err := json.Marshal(body)
		if err != nil {
			return nil, fmt.Errorf("error marshaling request body: %v", err)
		}
		log.Printf("Making %s request to %s with body:\n%s", method, url, c.redactSensitiveData(string(jsonBody)))
		req, err = http.NewRequest(method, url, bytes.NewBuffer(jsonBody))
	} else {
		log.Printf("Making %s request to %s", method, url)
		req, err = http.NewRequest(method, url, nil)
	}

	if err != nil {
		return nil, fmt.Errorf("error creating request: %v", err)
	}

	for name, value := range c.Headers {
		req.Header.Set(name, value)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", c.APIKey)
	req.Header.Set("accept", "application/json")

	resp, err := c.do(req)
	if err != nil {
		return nil, fmt.Errorf("error making request: %v", err)
	}
	defer resp.Body.Close()

	bodyBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("error reading response body: %v", err)
	}

	log.Printf("Response status: %d", resp.StatusCode)
	safeBody := redactResponseBody(bodyBytes)
	log.Printf("Response body: %s", safeBody)

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, &apiError{StatusCode: resp.StatusCode, Body: safeBody}
	}

	var result map[string]interface{}
	if err := json.Unmarshal(bodyBytes, &result); err != nil {
		if (method == "POST" || method == "PATCH" || method == "PUT" || method == "DELETE") &&
			(len(bodyBytes) == 0 || string(bodyBytes) == "null") {
			return make(map[string]interface{}), nil
		}
		return nil, fmt.Errorf("error parsing response JSON: %v\nResponse body: %s", err, safeBody)
	}

	return result, nil
}

var sensitiveLogFields = map[string]bool{
	"api_key":                       true,
	"key":                           true,
	"token":                         true,
	"password":                      true,
	"secret":                        true,
	"credential":                    true,
	"auth":                          true,
	"model_api_key":                 true,
	"aws_access_key_id":             true,
	"aws_secret_access_key":         true,
	"vertex_credentials":            true,
	"x-api-key":                     true,
	"credential_values":             true,
	"client_private_key":            true,
	"client_secret":                 true,
	"id_jag_resource_client_secret": true,
	"callback_vars":                 true,
}

func isSensitiveLogField(key string, value interface{}) bool {
	key = strings.ToLower(key)
	if sensitiveLogFields[key] || strings.HasSuffix(key, "_secret_key") ||
		strings.HasSuffix(key, "_secret") || strings.HasSuffix(key, "_api_key") {
		return true
	}
	_, isString := value.(string)
	return isString && (key == "logging" || key == "callback_settings")
}

func redactJSONValue(value interface{}) interface{} {
	switch typed := value.(type) {
	case map[string]interface{}:
		redacted := make(map[string]interface{}, len(typed))
		for k, v := range typed {
			if isSensitiveLogField(k, v) {
				redacted[k] = "[REDACTED]"
			} else {
				redacted[k] = redactJSONValue(v)
			}
		}
		return redacted
	case []interface{}:
		redacted := make([]interface{}, len(typed))
		for i, v := range typed {
			redacted[i] = redactJSONValue(v)
		}
		return redacted
	default:
		return value
	}
}

var sensitiveLogPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)"(api_key|key|token|password|secret|credential|auth|aws_access_key_id|aws_secret_access_key|vertex_credentials|x-api-key|credential_values|client_private_key|callback_vars|logging|callback_settings|[^"\\]*(?:_secret_key|_secret|_api_key))"\s*:\s*"(?:\\.|[^"\\])*"`),
}

func redactWithPatterns(data string) string {
	result := data
	for _, re := range sensitiveLogPatterns {
		result = re.ReplaceAllStringFunc(result, func(match string) string {
			parts := strings.SplitN(match, ":", 2)
			if len(parts) == 2 {
				return parts[0] + `: "[REDACTED]"`
			}
			return "[REDACTED]"
		})
	}
	return result
}

// redactSensitiveData masks sensitive information in logs
func (c *Client) redactSensitiveData(data string) string {
	var parsed interface{}
	if err := json.Unmarshal([]byte(data), &parsed); err != nil {
		return redactWithPatterns(data)
	}
	redactedBytes, err := json.Marshal(redactJSONValue(parsed))
	if err != nil {
		return redactWithPatterns(data)
	}
	return string(redactedBytes)
}

func redactResponseBody(body []byte) string {
	var parsed interface{}
	if err := json.Unmarshal(body, &parsed); err == nil {
		switch parsed.(type) {
		case map[string]interface{}, []interface{}, nil:
			if safe, err := json.Marshal(redactJSONValue(parsed)); err == nil {
				return string(safe)
			}
		}
	}
	return "[REDACTED]"
}
