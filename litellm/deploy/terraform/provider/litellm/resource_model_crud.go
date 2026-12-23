package litellm

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"maps"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
)

// retryModelRead attempts to read a model with exponential backoff.
// It handles the case where resourceLiteLLMModelRead returns nil but clears the ID
// (eventual consistency: model created but not yet visible on read-back).
func retryModelRead(d *schema.ResourceData, m interface{}, maxRetries int) error {
	delay := 1 * time.Second
	maxDelay := 10 * time.Second
	modelID := d.Id()

	for i := 0; i < maxRetries; i++ {
		log.Printf("[INFO] Attempting to read model (attempt %d/%d)", i+1, maxRetries)

		err := resourceLiteLLMModelRead(d, m)
		if err == nil {
			if d.Id() != "" {
				log.Printf("[INFO] Successfully read model after %d attempts", i+1)
				return nil
			}
			// Read returned nil but cleared the ID — model not yet visible (eventual consistency).
			// Restore the ID so we can retry.
			d.SetId(modelID)
			log.Printf("[INFO] Model not found yet (eventual consistency), retrying in %v...", delay)
		} else {
			log.Printf("[INFO] Read error, retrying in %v: %v", delay, err)
		}

		if i < maxRetries-1 {
			time.Sleep(delay)
			delay *= 2
			if delay > maxDelay {
				delay = maxDelay
			}
		}
	}

	log.Printf("[WARN] Failed to read model after %d attempts", maxRetries)
	return fmt.Errorf("model %s not found after %d read attempts post-create; the model may have been created successfully — re-running apply should resolve this", modelID, maxRetries)
}

const (
	endpointModelNew    = "/model/new"
	endpointModelUpdate = "/model/update"
	endpointModelPatch  = "/model/%s/update"
	endpointModelInfo   = "/model/info"
	endpointModelDelete = "/model/delete"
)

// secretFromResource reads a secret that can be configured either in state
// (attr) or write-only (attr + "_wo"); the schema forbids setting both.
func secretFromResource(d *schema.ResourceData, attr string) string {
	if v := writeOnlyString(d, attr+"_wo"); v != "" {
		return v
	}
	return d.Get(attr).(string)
}

const additionalDropParamsKey = "additional_drop_params"

func parseAdditionalDropParams(raw string) ([]string, error) {
	var items []interface{}
	if err := json.Unmarshal([]byte(raw), &items); err != nil {
		return nil, fmt.Errorf("additional_litellm_params.%s must be a JSON list of parameter names, such as jsonencode([\"store\"]): %w", additionalDropParamsKey, err)
	}
	names := []string{}
	for _, item := range items {
		if item == nil {
			continue
		}
		name, ok := item.(string)
		if !ok {
			return nil, fmt.Errorf("additional_litellm_params.%s entries must be parameter names, got %v", additionalDropParamsKey, item)
		}
		names = append(names, name)
	}
	return names, nil
}

func customizeLiteLLMModelDiff(ctx context.Context, d *schema.ResourceDiff, m interface{}) error {
	if err := validateAdditionalDropParams(ctx, d, m); err != nil {
		return err
	}
	return skipAccessGroupsOnlyUpdate(d)
}

// State written before access_groups existed has no value for it, so under -refresh=false that alone would plan an update of every model.
func skipAccessGroupsOnlyUpdate(d *schema.ResourceDiff) error {
	state, config := d.GetRawState(), d.GetRawConfig()
	if d.Id() == "" || state.IsNull() || config.IsNull() || !state.GetAttr("access_groups").IsNull() || !config.GetAttr("access_groups").IsNull() {
		return nil
	}
	attrs := resourceLiteLLMModel().Schema
	for _, key := range d.GetChangedKeysPrefix("") {
		// The SDK drops write-only values from the plan after CustomizeDiff, so they are not a planned change.
		if attr := attrs[key]; attr != nil && attr.WriteOnly {
			continue
		}
		if !strings.HasPrefix(key, "access_groups.") {
			return nil
		}
	}
	return d.Clear("access_groups")
}

func validateAdditionalDropParams(_ context.Context, d *schema.ResourceDiff, _ interface{}) error {
	params, _ := d.Get("additional_litellm_params").(map[string]interface{})
	raw, set := params[additionalDropParamsKey].(string)
	if !set {
		return nil
	}
	_, err := parseAdditionalDropParams(raw)
	return err
}

func suppressEquivalentDropParams(key, oldValue, newValue string, _ *schema.ResourceData) bool {
	if key != "additional_litellm_params."+additionalDropParamsKey {
		return false
	}
	oldNames, oldErr := parseAdditionalDropParams(oldValue)
	newNames, newErr := parseAdditionalDropParams(newValue)
	return oldErr == nil && newErr == nil && slices.Equal(oldNames, newNames)
}

var attributeSentAsLiteLLMParam = map[string]string{
	"custom_llm_provider":                "custom_llm_provider",
	"tpm":                                "tpm",
	"rpm":                                "rpm",
	"input_cost_per_token":               "input_cost_per_million_tokens",
	"output_cost_per_token":              "output_cost_per_million_tokens",
	"cache_read_input_token_cost":        "cache_read_input_cost_per_million_tokens",
	"cache_creation_input_token_cost":    "cache_creation_input_cost_per_million_tokens",
	"api_key":                            "model_api_key",
	"api_base":                           "model_api_base",
	"api_version":                        "api_version",
	"input_cost_per_pixel":               "input_cost_per_pixel",
	"output_cost_per_pixel":              "output_cost_per_pixel",
	"input_cost_per_second":              "input_cost_per_second",
	"output_cost_per_second":             "output_cost_per_second",
	"aws_access_key_id":                  "aws_access_key_id",
	"aws_secret_access_key":              "aws_secret_access_key",
	"aws_region_name":                    "aws_region_name",
	"aws_session_name":                   "aws_session_name",
	"aws_role_name":                      "aws_role_name",
	"vertex_project":                     "vertex_project",
	"vertex_location":                    "vertex_location",
	"vertex_credentials":                 "vertex_credentials",
	"reasoning_effort":                   "reasoning_effort",
	"thinking":                           "thinking_enabled",
	"merge_reasoning_content_in_choices": "merge_reasoning_content_in_choices",
}

func refreshAdditionalDropParams(d *schema.ResourceData, stored interface{}) {
	params, _ := d.Get("additional_litellm_params").(map[string]interface{})
	raw, managed := params[additionalDropParamsKey].(string)
	if !managed {
		return
	}
	refreshed := maps.Clone(params)
	if stored != nil {
		encoded, _ := json.Marshal(stored)
		refreshed[additionalDropParamsKey] = string(encoded)
		d.Set("additional_litellm_params", refreshed)
		return
	}
	delete(refreshed, additionalDropParamsKey)
	listed, _ := parseAdditionalDropParams(raw)
	for _, key := range listed {
		delete(refreshed, key)
		if attribute, ok := attributeSentAsLiteLLMParam[key]; ok {
			d.Set(attribute, nil)
		}
	}
	d.Set("additional_litellm_params", refreshed)
}

func coerceAdditionalParamValue(strValue string) interface{} {
	trimmedValue := strings.TrimSpace(strValue)
	if strings.HasPrefix(trimmedValue, "[") || strings.HasPrefix(trimmedValue, "{") {
		var parsedValue interface{}
		if err := json.Unmarshal([]byte(strValue), &parsedValue); err == nil {
			return parsedValue
		}
	}
	switch strValue {
	case "true":
		return true
	case "false":
		return false
	}
	if intValue, err := strconv.Atoi(strValue); err == nil {
		return intValue
	}
	if floatValue, err := strconv.ParseFloat(strValue, 64); err == nil {
		return floatValue
	}
	return strValue
}

type tokenCostField struct {
	schemaAttr string
	paramKey   string
	readValue  func(LiteLLMParams) *float64
}

var tokenCostFields = []tokenCostField{
	{
		schemaAttr: "input_cost_per_million_tokens",
		paramKey:   "input_cost_per_token",
		readValue:  func(p LiteLLMParams) *float64 { return p.InputCostPerToken },
	},
	{
		schemaAttr: "output_cost_per_million_tokens",
		paramKey:   "output_cost_per_token",
		readValue:  func(p LiteLLMParams) *float64 { return p.OutputCostPerToken },
	},
	{
		schemaAttr: "cache_read_input_cost_per_million_tokens",
		paramKey:   "cache_read_input_token_cost",
		readValue:  func(p LiteLLMParams) *float64 { return p.CacheReadInputTokenCost },
	},
	{
		schemaAttr: "cache_creation_input_cost_per_million_tokens",
		paramKey:   "cache_creation_input_token_cost",
		readValue:  func(p LiteLLMParams) *float64 { return p.CacheCreationInputTokenCost },
	},
}

func modelConfigAttrSet(d *schema.ResourceData, key string) bool {
	rawCfg := d.GetRawConfig()
	if !rawCfg.IsNull() && rawCfg.IsKnown() && rawCfg.Type().IsObjectType() && rawCfg.Type().HasAttribute(key) {
		val := rawCfg.GetAttr(key)
		return !val.IsNull() && val.IsKnown()
	}
	_, ok := d.GetOkExists(key)
	return ok
}

func modelStateAttrSet(d *schema.ResourceData, key string) bool {
	rawState := d.GetRawState()
	if !rawState.IsNull() && rawState.IsKnown() && rawState.Type().IsObjectType() && rawState.Type().HasAttribute(key) {
		val := rawState.GetAttr(key)
		return !val.IsNull() && val.IsKnown()
	}
	oldVal, _ := d.GetChange(key)
	if f, ok := oldVal.(float64); ok && f > 0 {
		return true
	}
	return false
}

func perTokenToPerMillion(perToken float64) float64 {
	if perToken == 0 {
		return 0
	}
	formatted := strconv.FormatFloat(perToken, 'e', -1, 64)
	mantissa, expStr, ok := strings.Cut(formatted, "e")
	if !ok {
		return perToken * 1e6
	}
	exp, err := strconv.Atoi(expStr)
	if err != nil {
		return perToken * 1e6
	}
	v, err := strconv.ParseFloat(fmt.Sprintf("%se%d", mantissa, exp+6), 64)
	if err != nil {
		return perToken * 1e6
	}
	return v
}

func tokenCostDiffSuppress(_, oldVal, newVal string, _ *schema.ResourceData) bool {
	if oldVal == "" || newVal == "" {
		return false
	}
	oldFloat, err1 := strconv.ParseFloat(oldVal, 64)
	newFloat, err2 := strconv.ParseFloat(newVal, 64)
	if err1 != nil || err2 != nil {
		return false
	}
	return oldFloat/1e6 == newFloat/1e6
}

func removedLiteLLMParams(d *schema.ResourceData) []string {
	removed := []string{}
	if !d.Get("thinking_enabled").(bool) {
		removed = append(removed, "thinking")
	}
	if d.Get("reasoning_effort").(string) == "" {
		removed = append(removed, "reasoning_effort")
	}
	previous, current := d.GetChange("additional_litellm_params")
	for key := range previous.(map[string]interface{}) {
		if _, kept := current.(map[string]interface{})[key]; !kept {
			removed = append(removed, key)
		}
	}
	return removed
}

func createOrUpdateModel(d *schema.ResourceData, m interface{}, isUpdate bool) error {
	client, ok := m.(*Client)
	if !ok {
		return fmt.Errorf("invalid type assertion for client")
	}

	customLLMProvider := d.Get("custom_llm_provider").(string)
	baseModel := d.Get("base_model").(string)

	pricingBaseModel := d.Get("pricing_base_model").(string)
	if pricingBaseModel == "" && (!isUpdate || d.HasChanges("base_model", "pricing_base_model")) {
		pricingBaseModel = baseModel
	}

	// Generate a UUID for new models
	modelID := d.Id()
	if !isUpdate {
		modelID = uuid.New().String()
	}

	// Create thinking configuration if enabled
	var thinking map[string]interface{}
	if d.Get("thinking_enabled").(bool) {
		thinking = map[string]interface{}{
			"type":          "enabled",
			"budget_tokens": d.Get("thinking_budget_tokens").(int),
		}
	}

	// Build the base litellm_params as a map to allow for additional parameters
	litellmParams := map[string]interface{}{
		"custom_llm_provider":                customLLMProvider,
		"merge_reasoning_content_in_choices": d.Get("merge_reasoning_content_in_choices").(bool),
	}
	if !isUpdate || d.HasChanges("custom_llm_provider", "base_model", "additional_litellm_params.model") {
		litellmParams["model"] = customLLMProvider + "/" + baseModel
	}

	// Add optional parameters only if they have values
	if tpm := d.Get("tpm").(int); tpm > 0 {
		litellmParams["tpm"] = tpm
	}
	if rpm := d.Get("rpm").(int); rpm > 0 {
		litellmParams["rpm"] = rpm
	}
	for _, f := range tokenCostFields {
		if modelConfigAttrSet(d, f.schemaAttr) {
			litellmParams[f.paramKey] = d.Get(f.schemaAttr).(float64) / 1000000.0
		}
	}
	if apiKey := secretFromResource(d, "model_api_key"); apiKey != "" {
		litellmParams["api_key"] = apiKey
	}
	if apiBase := d.Get("model_api_base").(string); apiBase != "" {
		litellmParams["api_base"] = apiBase
	}
	if apiVersion := d.Get("api_version").(string); apiVersion != "" {
		litellmParams["api_version"] = apiVersion
	}
	if inputCostPerPixel := d.Get("input_cost_per_pixel").(float64); inputCostPerPixel > 0 {
		litellmParams["input_cost_per_pixel"] = inputCostPerPixel
	}
	if outputCostPerPixel := d.Get("output_cost_per_pixel").(float64); outputCostPerPixel > 0 {
		litellmParams["output_cost_per_pixel"] = outputCostPerPixel
	}
	if inputCostPerSecond := d.Get("input_cost_per_second").(float64); inputCostPerSecond > 0 {
		litellmParams["input_cost_per_second"] = inputCostPerSecond
	}
	if outputCostPerSecond := d.Get("output_cost_per_second").(float64); outputCostPerSecond > 0 {
		litellmParams["output_cost_per_second"] = outputCostPerSecond
	}
	if awsAccessKeyID := d.Get("aws_access_key_id").(string); awsAccessKeyID != "" {
		litellmParams["aws_access_key_id"] = awsAccessKeyID
	}
	if awsSecretAccessKey := secretFromResource(d, "aws_secret_access_key"); awsSecretAccessKey != "" {
		litellmParams["aws_secret_access_key"] = awsSecretAccessKey
	}
	if awsRegionName := d.Get("aws_region_name").(string); awsRegionName != "" {
		litellmParams["aws_region_name"] = awsRegionName
	}
	if awsSessionName := d.Get("aws_session_name").(string); awsSessionName != "" {
		litellmParams["aws_session_name"] = awsSessionName
	}
	if awsRoleName := d.Get("aws_role_name").(string); awsRoleName != "" {
		litellmParams["aws_role_name"] = awsRoleName
	}
	if vertexProject := d.Get("vertex_project").(string); vertexProject != "" {
		litellmParams["vertex_project"] = vertexProject
	}
	if vertexLocation := d.Get("vertex_location").(string); vertexLocation != "" {
		litellmParams["vertex_location"] = vertexLocation
	}
	if vertexCredentials := secretFromResource(d, "vertex_credentials"); vertexCredentials != "" {
		litellmParams["vertex_credentials"] = vertexCredentials
	}
	if reasoningEffort := d.Get("reasoning_effort").(string); reasoningEffort != "" {
		litellmParams["reasoning_effort"] = reasoningEffort
	}
	if thinking != nil {
		litellmParams["thinking"] = thinking
	}

	if additionalParams, ok := d.GetOk("additional_litellm_params"); ok {
		for key, value := range additionalParams.(map[string]interface{}) {
			if key != additionalDropParamsKey {
				litellmParams[key] = coerceAdditionalParamValue(value.(string))
				continue
			}
			dropParams, err := parseAdditionalDropParams(value.(string))
			if err != nil {
				return err
			}
			litellmParams[key] = dropParams
		}
	}
	var clearedTokenCostParams []string
	if isUpdate {
		removedAdditional := make(map[string]bool)
		previous, current := d.GetChange("additional_litellm_params")
		for key := range previous.(map[string]interface{}) {
			if _, kept := current.(map[string]interface{})[key]; !kept {
				removedAdditional[key] = true
			}
		}
		for _, f := range tokenCostFields {
			if _, sent := litellmParams[f.paramKey]; sent {
				continue
			}
			if modelStateAttrSet(d, f.schemaAttr) || removedAdditional[f.paramKey] {
				clearedTokenCostParams = append(clearedTokenCostParams, f.paramKey)
			}
		}
		for _, key := range removedLiteLLMParams(d) {
			if _, sent := litellmParams[key]; !sent {
				litellmParams[key] = nil
			}
		}
	}
	if model, supplied := litellmParams["model"]; supplied {
		name, ok := model.(string)
		_, suffix, prefixed := strings.Cut(name, "/")
		if !ok || strings.TrimSpace(name) == "" || (prefixed && strings.TrimSpace(suffix) == "") {
			return fmt.Errorf("litellm_params.model must have a non-empty model name")
		}
	}

	// Add litellm_credential_name to litellmParams if provided
	if credentialName := d.Get("litellm_credential_name").(string); credentialName != "" {
		litellmParams["litellm_credential_name"] = credentialName
	}

	modelReq := ModelRequest{
		ModelName:     d.Get("model_name").(string),
		LiteLLMParams: litellmParams,
		ModelInfo: ModelInfo{
			ID:          modelID,
			DBModel:     true,
			BaseModel:   pricingBaseModel,
			Tier:        d.Get("tier").(string),
			Mode:        d.Get("mode").(string),
			TeamID:      d.Get("team_id").(string),
			DisplayName: d.Get("display_name").(string),
		},
		Additional: make(map[string]interface{}),
	}
	// On update, access_groups goes only through the PATCH below so an omitted attribute never resends stale state.
	if !isUpdate && modelConfigAttrSet(d, "access_groups") {
		modelReq.ModelInfo.AccessGroups = expandStringList(d.Get("access_groups").(*schema.Set).List())
	}

	endpoint := endpointModelNew
	if isUpdate {
		endpoint = endpointModelUpdate
	}

	resp, err := MakeRequest(client, "POST", endpoint, modelReq)
	if err != nil {
		return fmt.Errorf("failed to %s model: %w", map[bool]string{true: "update", false: "create"}[isUpdate], err)
	}
	defer resp.Body.Close()

	_, err = handleAPIResponse(resp, modelReq, client)
	if err != nil {
		if isUpdate && err.Error() == "model_not_found" {
			return createOrUpdateModel(d, m, false)
		}
		return fmt.Errorf("failed to %s model: %w", map[bool]string{true: "update", false: "create"}[isUpdate], err)
	}

	if isUpdate && len(clearedTokenCostParams) > 0 {
		if err := patchModelClearedLiteLLMParams(client, modelID, clearedTokenCostParams); err != nil {
			return fmt.Errorf("failed to clear removed model pricing params: %w", err)
		}
	}

	if isUpdate && d.HasChange("display_name") {
		if err := patchModelDisplayName(client, modelID, d.Get("display_name").(string)); err != nil {
			return fmt.Errorf("failed to update model display_name: %w", err)
		}
	}

	if isUpdate && d.HasChange("access_groups") {
		if err := patchModelAccessGroups(client, modelID, expandStringList(d.Get("access_groups").(*schema.Set).List())); err != nil {
			return fmt.Errorf("failed to update model access_groups: %w", err)
		}
	}

	d.SetId(modelID)

	log.Printf("[INFO] Model created with ID %s. Starting retry mechanism to read the model...", modelID)
	// Read back the resource with retries to ensure the state is consistent
	return retryModelRead(d, m, 5)
}

func patchModelClearedLiteLLMParams(client *Client, modelID string, keys []string) error {
	cleared := make(map[string]interface{}, len(keys))
	for _, k := range keys {
		cleared[k] = nil
	}
	resp, err := MakeRequest(client, "PATCH", fmt.Sprintf(endpointModelPatch, url.PathEscape(modelID)), map[string]interface{}{
		"litellm_params": cleared,
	})
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	_, err = handleAPIResponse(resp, nil, client)
	return err
}

// Older proxies drop the model_info sent to /model/update, so display_name also goes through the PATCH endpoint.
func patchModelDisplayName(client *Client, modelID, displayName string) error {
	resp, err := MakeRequest(client, "PATCH", fmt.Sprintf(endpointModelPatch, url.PathEscape(modelID)), ModelInfoPatch{
		ModelInfo: ModelInfoPatchFields{ID: modelID, DisplayName: displayName},
	})
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	_, err = handleAPIResponse(resp, nil, client)
	return err
}

func patchModelAccessGroups(client *Client, modelID string, groups []string) error {
	if groups == nil {
		groups = []string{}
	}
	resp, err := MakeRequest(client, "PATCH", fmt.Sprintf(endpointModelPatch, url.PathEscape(modelID)), ModelAccessGroupsPatch{
		ModelInfo: ModelAccessGroupsPatchFields{ID: modelID, AccessGroups: groups},
	})
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	_, err = handleAPIResponse(resp, nil, client)
	return err
}

func resourceLiteLLMModelCreate(d *schema.ResourceData, m interface{}) error {
	return createOrUpdateModel(d, m, false)
}

func resourceLiteLLMModelRead(d *schema.ResourceData, m interface{}) error {
	client, ok := m.(*Client)
	if !ok {
		return fmt.Errorf("invalid type assertion for client")
	}

	resp, err := MakeRequest(client, "GET", fmt.Sprintf("%s?litellm_model_id=%s", endpointModelInfo, d.Id()), nil)
	if err != nil {
		return fmt.Errorf("failed to read model: %w", err)
	}
	defer resp.Body.Close()

	modelResp, err := handleAPIResponse(resp, nil, client)
	if err != nil {
		if err.Error() == "model_not_found" {
			d.SetId("")
			return nil
		}
		return fmt.Errorf("failed to read model: %w", err)
	}
	if modelResp == nil {
		return fmt.Errorf("failed to read model: empty response body")
	}

	// Update the state with values from the response or fall back to the data passed in during creation
	d.Set("model_name", GetStringValue(modelResp.ModelName, d.Get("model_name").(string)))
	provider := GetStringValue(modelResp.LiteLLMParams.CustomLLMProvider, d.Get("custom_llm_provider").(string))
	additionalParams := d.Get("additional_litellm_params").(map[string]interface{})
	_, hasModelOverride := additionalParams["model"]
	if model := modelResp.LiteLLMParams.Model; model != "" {
		if prefix, _, found := strings.Cut(model, "/"); provider == "" && found {
			provider = prefix
		}
		if !hasModelOverride {
			d.Set("base_model", strings.TrimPrefix(model, provider+"/"))
		}
	}
	d.Set("custom_llm_provider", provider)
	d.Set("tpm", GetIntValue(modelResp.LiteLLMParams.TPM, d.Get("tpm").(int)))
	d.Set("rpm", GetIntValue(modelResp.LiteLLMParams.RPM, d.Get("rpm").(int)))
	d.Set("model_api_base", GetStringValue(modelResp.LiteLLMParams.APIBase, d.Get("model_api_base").(string)))
	d.Set("api_version", GetStringValue(modelResp.LiteLLMParams.APIVersion, d.Get("api_version").(string)))
	if pbm, ok := d.GetOk("pricing_base_model"); ok && pbm.(string) != "" {
		d.Set("pricing_base_model", GetStringValue(modelResp.ModelInfo.BaseModel, pbm.(string)))
	}
	d.Set("tier", GetStringValue(modelResp.ModelInfo.Tier, d.Get("tier").(string)))
	d.Set("mode", GetStringValue(modelResp.ModelInfo.Mode, d.Get("mode").(string)))
	d.Set("team_id", GetStringValue(modelResp.ModelInfo.TeamID, d.Get("team_id").(string)))
	d.Set("display_name", modelResp.ModelInfo.DisplayName)
	d.Set("access_groups", []string(modelResp.ModelInfo.AccessGroups))

	// Preserve credential name from state since it might not be returned by API
	d.Set("litellm_credential_name", d.Get("litellm_credential_name").(string))

	// Store sensitive information
	d.Set("model_api_key", d.Get("model_api_key"))
	d.Set("aws_access_key_id", d.Get("aws_access_key_id"))
	d.Set("aws_secret_access_key", d.Get("aws_secret_access_key"))
	d.Set("aws_region_name", GetStringValue(modelResp.LiteLLMParams.AWSRegionName, d.Get("aws_region_name").(string)))
	d.Set("aws_session_name", d.Get("aws_session_name"))
	d.Set("aws_role_name", d.Get("aws_role_name"))

	for _, f := range tokenCostFields {
		if _, overridden := additionalParams[f.paramKey]; overridden {
			continue
		}
		if v := f.readValue(modelResp.LiteLLMParams); v != nil {
			d.Set(f.schemaAttr, perTokenToPerMillion(*v))
		} else {
			d.Set(f.schemaAttr, nil)
		}
	}

	// Handle thinking configuration
	if _, ok := d.GetOk("thinking_enabled"); ok {
		// Keep the existing value from state
		thinkingEnabled := d.Get("thinking_enabled").(bool)
		d.Set("thinking_enabled", thinkingEnabled)

		// Only set thinking_budget_tokens if thinking is enabled and we have a value in state
		if thinkingEnabled {
			if _, ok := d.GetOk("thinking_budget_tokens"); ok {
				d.Set("thinking_budget_tokens", d.Get("thinking_budget_tokens").(int))
			}
		}
	} else {
		// Fall back to API response if no state value exists
		if modelResp.LiteLLMParams.Thinking != nil {
			if thinkingType, ok := modelResp.LiteLLMParams.Thinking["type"].(string); ok && thinkingType == "enabled" {
				d.Set("thinking_enabled", true)
				if budgetTokens, ok := modelResp.LiteLLMParams.Thinking["budget_tokens"].(float64); ok {
					d.Set("thinking_budget_tokens", int(budgetTokens))
				}
			} else {
				d.Set("thinking_enabled", false)
			}
		} else {
			d.Set("thinking_enabled", false)
		}
	}

	// Handle merge_reasoning_content_in_choices - preserve state value if not returned by API
	if _, ok := d.GetOk("merge_reasoning_content_in_choices"); ok {
		// Keep the existing value from state
		d.Set("merge_reasoning_content_in_choices", d.Get("merge_reasoning_content_in_choices").(bool))
	} else {
		// Only set from API response if we don't have a value in state
		d.Set("merge_reasoning_content_in_choices", modelResp.LiteLLMParams.MergeReasoningContentInChoices)
	}

	// Preserve additional_litellm_params from state since API might not return all custom parameters
	if _, ok := d.GetOk("additional_litellm_params"); ok {
		d.Set("additional_litellm_params", d.Get("additional_litellm_params"))
	}
	refreshAdditionalDropParams(d, modelResp.LiteLLMParams.AdditionalDropParams)

	return nil
}

func resourceLiteLLMModelUpdate(d *schema.ResourceData, m interface{}) error {
	return createOrUpdateModel(d, m, true)
}

func resourceLiteLLMModelDelete(d *schema.ResourceData, m interface{}) error {
	client, ok := m.(*Client)
	if !ok {
		return fmt.Errorf("invalid type assertion for client")
	}

	deleteReq := struct {
		ID string `json:"id"`
	}{
		ID: d.Id(),
	}

	resp, err := MakeRequest(client, "POST", endpointModelDelete, deleteReq)
	if err != nil {
		return fmt.Errorf("failed to delete model: %w", err)
	}
	defer resp.Body.Close()

	_, err = handleAPIResponse(resp, deleteReq, client)
	if err != nil {
		if err.Error() == "model_not_found" {
			d.SetId("")
			return nil
		}
		return fmt.Errorf("failed to delete model: %w", err)
	}

	d.SetId("")
	return nil
}
