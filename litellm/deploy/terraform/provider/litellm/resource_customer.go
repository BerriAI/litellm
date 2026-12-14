package litellm

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

const (
	endpointCustomerNew    = "/customer/new"
	endpointCustomerInfo   = "/customer/info"
	endpointCustomerUpdate = "/customer/update"
	endpointCustomerDelete = "/customer/delete"
	endpointCustomerList   = "/customer/list"
)

var customerInlineBudgetFields = []string{
	"max_budget",
	"soft_budget",
	"max_parallel_requests",
	"tpm_limit",
	"rpm_limit",
	"tpd_limit",
	"budget_duration",
	"model_max_budget",
	"model_tpm_limit",
	"model_rpm_limit",
}

type customerBudgetResponse struct {
	BudgetID            string      `json:"budget_id"`
	MaxBudget           *float64    `json:"max_budget"`
	SoftBudget          *float64    `json:"soft_budget"`
	MaxParallelRequests *int        `json:"max_parallel_requests"`
	TPMLimit            *int        `json:"tpm_limit"`
	RPMLimit            *int        `json:"rpm_limit"`
	TPDLimit            *int        `json:"tpd_limit"`
	BudgetDuration      *string     `json:"budget_duration"`
	ModelMaxBudget      interface{} `json:"model_max_budget"`
	ModelTPMLimit       interface{} `json:"model_tpm_limit"`
	ModelRPMLimit       interface{} `json:"model_rpm_limit"`
	BudgetResetAt       *string     `json:"budget_reset_at"`
}

type customerAPIResponse struct {
	UserID             string                  `json:"user_id"`
	Alias              *string                 `json:"alias"`
	Blocked            bool                    `json:"blocked"`
	Spend              float64                 `json:"spend"`
	AllowedModelRegion *string                 `json:"allowed_model_region"`
	DefaultModel       *string                 `json:"default_model"`
	Models             []string                `json:"models"`
	BudgetID           *string                 `json:"budget_id"`
	LitellmBudgetTable *customerBudgetResponse `json:"litellm_budget_table"`
	ObjectPermissionID *string                 `json:"object_permission_id"`
	ObjectPermission   map[string]interface{}  `json:"object_permission"`
}

func resourceLiteLLMCustomer() *schema.Resource {
	return &schema.Resource{
		Create:        resourceLiteLLMCustomerCreate,
		Read:          resourceLiteLLMCustomerRead,
		Update:        resourceLiteLLMCustomerUpdate,
		Delete:        resourceLiteLLMCustomerDelete,
		CustomizeDiff: customizeLiteLLMCustomerDiff,

		Importer: &schema.ResourceImporter{
			StateContext: resourceLiteLLMCustomerImport,
		},

		Schema: map[string]*schema.Schema{
			"user_id": {
				Type:        schema.TypeString,
				Required:    true,
				ForceNew:    true,
				Description: "Unique identifier for the customer (end-user)",
			},
			"alias": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Human-friendly alias for the customer",
			},
			"blocked": {
				Type:        schema.TypeBool,
				Optional:    true,
				Default:     false,
				Description: "Whether to block requests for this customer",
			},
			"allowed_model_region": {
				Type:         schema.TypeString,
				Optional:     true,
				ValidateFunc: validation.StringInSlice([]string{"eu", "us"}, false),
				Description:  "Restrict requests to models in the specified region ('eu' or 'us')",
			},
			"default_model": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Default model to use if no equivalent model exists in the allowed region",
			},
			"models": {
				Type:        schema.TypeList,
				Optional:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "List of models this customer is allowed to call",
			},
			"object_permission": {
				Type:             schema.TypeString,
				Optional:         true,
				ValidateFunc:     validation.StringIsJSON,
				DiffSuppressFunc: budgetSuppressEquivalentJSON,
				Description:      "JSON object string of customer-specific object permissions (e.g. mcp_servers, vector_stores, agents)",
			},
			"object_permission_id": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Server-assigned identifier for the customer's object permissions",
			},
			"budget_id": {
				Type:          schema.TypeString,
				Optional:      true,
				ConflictsWith: customerInlineBudgetFields,
				Description:   "ID of an existing LiteLLM budget to attach to this customer",
			},
			"effective_budget_id": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Server-assigned or attached budget ID currently active on this customer",
			},
			"max_budget": {
				Type:          schema.TypeFloat,
				Optional:      true,
				ConflictsWith: []string{"budget_id"},
				Description:   "Maximum budget in USD for this customer",
			},
			"soft_budget": {
				Type:          schema.TypeFloat,
				Optional:      true,
				ForceNew:      true,
				ConflictsWith: []string{"budget_id"},
				Description:   "Soft budget in USD that triggers alerts without blocking requests",
			},
			"max_parallel_requests": {
				Type:          schema.TypeInt,
				Optional:      true,
				ForceNew:      true,
				ConflictsWith: []string{"budget_id"},
				Description:   "Maximum concurrent requests allowed for this customer",
			},
			"tpm_limit": {
				Type:          schema.TypeInt,
				Optional:      true,
				ForceNew:      true,
				ConflictsWith: []string{"budget_id"},
				Description:   "Maximum tokens per minute allowed for this customer",
			},
			"rpm_limit": {
				Type:          schema.TypeInt,
				Optional:      true,
				ForceNew:      true,
				ConflictsWith: []string{"budget_id"},
				Description:   "Maximum requests per minute allowed for this customer",
			},
			"tpd_limit": {
				Type:          schema.TypeInt,
				Optional:      true,
				ForceNew:      true,
				ConflictsWith: []string{"budget_id"},
				Description:   "Maximum tokens per day allowed for this customer",
			},
			"budget_duration": {
				Type:          schema.TypeString,
				Optional:      true,
				ForceNew:      true,
				ConflictsWith: []string{"budget_id"},
				Description:   "Budget reset period (e.g. '1h', '1d', '30d')",
			},
			"model_max_budget": {
				Type:             schema.TypeString,
				Optional:         true,
				ForceNew:         true,
				ValidateFunc:     validation.StringIsJSON,
				DiffSuppressFunc: budgetSuppressEquivalentJSON,
				ConflictsWith:    []string{"budget_id"},
				Description:      "JSON object string of per-model max budget configuration",
			},
			"model_tpm_limit": {
				Type:             schema.TypeString,
				Optional:         true,
				ForceNew:         true,
				ValidateFunc:     validation.StringIsJSON,
				DiffSuppressFunc: budgetSuppressEquivalentJSON,
				ConflictsWith:    []string{"budget_id"},
				Description:      "JSON object string of per-model TPM limits",
			},
			"model_rpm_limit": {
				Type:             schema.TypeString,
				Optional:         true,
				ForceNew:         true,
				ValidateFunc:     validation.StringIsJSON,
				DiffSuppressFunc: budgetSuppressEquivalentJSON,
				ConflictsWith:    []string{"budget_id"},
				Description:      "JSON object string of per-model RPM limits",
			},
			"budget_reset_at": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Datetime when the customer's budget resets",
			},
			"spend": {
				Type:        schema.TypeFloat,
				Computed:    true,
				Description: "Current spend in USD for this customer",
			},
		},
	}
}

func customerParseJSONObject(raw string, field string) (map[string]interface{}, error) {
	var parsed map[string]interface{}
	if err := json.Unmarshal([]byte(raw), &parsed); err != nil {
		return nil, fmt.Errorf("invalid %s JSON object: %w", field, err)
	}
	if parsed == nil {
		return nil, fmt.Errorf("%s must be a JSON object", field)
	}
	return parsed, nil
}

func customerJSONString(v interface{}) (string, bool) {
	switch typed := v.(type) {
	case string:
		return typed, typed != ""
	case map[string]interface{}:
		if len(typed) == 0 {
			return "", false
		}
		encoded, err := json.Marshal(typed)
		return string(encoded), err == nil
	}
	return "", false
}

func customerModelsSlice(raw interface{}) []string {
	items, ok := raw.([]interface{})
	if !ok {
		return []string{}
	}
	models := make([]string, 0, len(items))
	for _, item := range items {
		if s, ok := item.(string); ok {
			models = append(models, s)
		}
	}
	return models
}

func customizeLiteLLMCustomerDiff(_ context.Context, diff *schema.ResourceDiff, _ interface{}) error {
	if diff.Id() == "" {
		return nil
	}

	for _, key := range []string{"allowed_model_region", "budget_id"} {
		if diff.HasChange(key) {
			oldVal, newVal := diff.GetChange(key)
			if oldVal.(string) != "" && newVal.(string) == "" {
				if err := diff.ForceNew(key); err != nil {
					return err
				}
			}
		}
	}

	if diff.HasChange("object_permission") {
		oldVal, newVal := diff.GetChange("object_permission")
		if customerObjectPermissionRemovesKeys(oldVal.(string), newVal.(string)) {
			if err := diff.ForceNew("object_permission"); err != nil {
				return err
			}
		}
	}

	if diff.HasChange("max_budget") {
		oldVal, newVal := diff.GetChange("max_budget")
		if oldVal.(float64) > 0 && newVal.(float64) == 0 {
			if err := diff.ForceNew("max_budget"); err != nil {
				return err
			}
		}
	}

	return nil
}

func customerConfigAttrSet(d *schema.ResourceData, key string) bool {
	rawCfg := d.GetRawConfig()
	if !rawCfg.IsNull() && rawCfg.IsKnown() && rawCfg.Type().IsObjectType() && rawCfg.Type().HasAttribute(key) {
		return !rawCfg.GetAttr(key).IsNull()
	}
	_, ok := d.GetOkExists(key)
	return ok
}

func customerInlineBudgetFieldManaged(d *schema.ResourceData, key string) bool {
	if _, ok := d.GetOk(key); ok {
		return true
	}
	return customerConfigAttrSet(d, key)
}

func customerJSONObjectIsEmpty(raw string) bool {
	if raw == "" {
		return false
	}
	var parsed map[string]interface{}
	if err := json.Unmarshal([]byte(raw), &parsed); err != nil {
		return false
	}
	return parsed != nil && len(parsed) == 0
}

func customerNormalizeJSONMap(serverVal interface{}, configuredRaw string) string {
	if s, ok := customerJSONString(serverVal); ok {
		return s
	}
	if customerJSONObjectIsEmpty(configuredRaw) {
		return "{}"
	}
	return ""
}

func customerObjectPermissionEmpty(raw string) bool {
	return raw == "" || customerJSONObjectIsEmpty(raw)
}

func customerObjectPermissionRemovesKeys(oldRaw string, newRaw string) bool {
	if customerObjectPermissionEmpty(oldRaw) {
		return false
	}
	if customerObjectPermissionEmpty(newRaw) {
		return true
	}
	oldObj, err := customerParseJSONObject(oldRaw, "object_permission")
	if err != nil {
		return false
	}
	newObj, err := customerParseJSONObject(newRaw, "object_permission")
	if err != nil {
		return false
	}
	for k := range oldObj {
		if _, exists := newObj[k]; !exists {
			return true
		}
	}
	return false
}

func customerNormalizeObjectPermission(serverPerm map[string]interface{}, configuredRaw string) (string, error) {
	configuredKeys := map[string]bool{}
	configuredEmptyObj := false
	if configuredRaw != "" {
		var parsed map[string]interface{}
		if err := json.Unmarshal([]byte(configuredRaw), &parsed); err == nil && parsed != nil {
			if len(parsed) == 0 {
				configuredEmptyObj = true
			}
			for k := range parsed {
				configuredKeys[k] = true
			}
		}
	}

	if serverPerm == nil {
		if configuredEmptyObj {
			return "{}", nil
		}
		return "", nil
	}

	cleaned := make(map[string]interface{}, len(serverPerm))
	for k, v := range serverPerm {
		if k == "object_permission_id" || v == nil {
			continue
		}
		if s, ok := v.([]interface{}); ok && len(s) == 0 && !configuredKeys[k] {
			continue
		}
		if m, ok := v.(map[string]interface{}); ok && len(m) == 0 && !configuredKeys[k] {
			continue
		}
		cleaned[k] = v
	}

	if len(cleaned) == 0 {
		if configuredEmptyObj {
			return "{}", nil
		}
		return "", nil
	}

	encoded, err := json.Marshal(cleaned)
	if err != nil {
		return "", fmt.Errorf("error encoding object_permission: %w", err)
	}
	return string(encoded), nil
}

func buildCustomerCreateData(d *schema.ResourceData) (map[string]interface{}, error) {
	payload := map[string]interface{}{
		"user_id": d.Get("user_id").(string),
		"blocked": d.Get("blocked").(bool),
	}

	for _, key := range []string{
		"alias",
		"allowed_model_region",
		"default_model",
		"budget_id",
		"budget_duration",
	} {
		if v, ok := d.GetOk(key); ok {
			payload[key] = v
		}
	}

	for _, key := range []string{
		"max_budget",
		"soft_budget",
		"max_parallel_requests",
		"tpm_limit",
		"rpm_limit",
		"tpd_limit",
	} {
		if customerConfigAttrSet(d, key) {
			payload[key] = d.Get(key)
		}
	}

	if v, ok := d.GetOk("models"); ok {
		payload["models"] = customerModelsSlice(v)
	}

	for _, key := range []string{"object_permission", "model_max_budget", "model_tpm_limit", "model_rpm_limit"} {
		raw, ok := d.GetOk(key)
		if !ok || raw.(string) == "" {
			continue
		}
		obj, err := customerParseJSONObject(raw.(string), key)
		if err != nil {
			return nil, err
		}
		payload[key] = obj
	}

	return payload, nil
}

func buildCustomerUpdateData(d *schema.ResourceData) (map[string]interface{}, error) {
	payload := map[string]interface{}{
		"user_id": d.Id(),
		"blocked": d.Get("blocked").(bool),
	}

	if d.HasChange("alias") {
		payload["alias"] = d.Get("alias").(string)
	} else if v, ok := d.GetOk("alias"); ok {
		payload["alias"] = v
	}

	if d.HasChange("default_model") {
		payload["default_model"] = d.Get("default_model").(string)
	} else if v, ok := d.GetOk("default_model"); ok {
		payload["default_model"] = v
	}

	if d.HasChange("allowed_model_region") {
		if v := d.Get("allowed_model_region").(string); v != "" {
			payload["allowed_model_region"] = v
		} else {
			return nil, fmt.Errorf("allowed_model_region cannot be cleared in place via /customer/update")
		}
	} else if v, ok := d.GetOk("allowed_model_region"); ok {
		payload["allowed_model_region"] = v
	}

	if d.HasChange("models") {
		payload["models"] = customerModelsSlice(d.Get("models"))
	} else if v, ok := d.GetOk("models"); ok {
		payload["models"] = customerModelsSlice(v)
	}

	if d.HasChange("budget_id") {
		if v := d.Get("budget_id").(string); v != "" {
			payload["budget_id"] = v
		} else {
			return nil, fmt.Errorf("budget_id cannot be cleared in place via /customer/update")
		}
	}

	if d.HasChange("max_budget") {
		if v := d.Get("max_budget").(float64); v > 0 {
			payload["max_budget"] = v
		} else {
			return nil, fmt.Errorf("max_budget cannot be updated to 0 or removed in place via /customer/update")
		}
	}

	if d.HasChange("object_permission") {
		oldRaw, newRaw := d.GetChange("object_permission")
		oldStr, newStr := oldRaw.(string), newRaw.(string)
		if customerObjectPermissionRemovesKeys(oldStr, newStr) {
			return nil, fmt.Errorf("object_permission keys cannot be removed in place via /customer/update")
		}
		if !customerObjectPermissionEmpty(newStr) {
			obj, err := customerParseJSONObject(newStr, "object_permission")
			if err != nil {
				return nil, err
			}
			payload["object_permission"] = obj
		}
	}

	return payload, nil
}

func setCustomerState(d *schema.ResourceData, resp customerAPIResponse) error {
	if resp.UserID != "" {
		d.Set("user_id", resp.UserID)
	}
	if resp.Alias != nil {
		d.Set("alias", *resp.Alias)
	} else {
		d.Set("alias", "")
	}
	d.Set("blocked", resp.Blocked)
	d.Set("spend", resp.Spend)

	if resp.AllowedModelRegion != nil {
		d.Set("allowed_model_region", *resp.AllowedModelRegion)
	} else {
		d.Set("allowed_model_region", "")
	}
	if resp.DefaultModel != nil {
		d.Set("default_model", *resp.DefaultModel)
	} else {
		d.Set("default_model", "")
	}

	if resp.Models != nil {
		d.Set("models", resp.Models)
	} else {
		d.Set("models", []string{})
	}

	serverBudgetID := ""
	if resp.BudgetID != nil {
		serverBudgetID = *resp.BudgetID
	}
	d.Set("effective_budget_id", serverBudgetID)
	if d.Get("budget_id").(string) != "" {
		d.Set("budget_id", serverBudgetID)
	}

	if resp.ObjectPermissionID != nil {
		d.Set("object_permission_id", *resp.ObjectPermissionID)
	} else {
		d.Set("object_permission_id", "")
	}

	permJSON, err := customerNormalizeObjectPermission(resp.ObjectPermission, d.Get("object_permission").(string))
	if err != nil {
		return err
	}
	d.Set("object_permission", permJSON)

	bt := resp.LitellmBudgetTable
	if bt != nil && bt.BudgetResetAt != nil {
		d.Set("budget_reset_at", *bt.BudgetResetAt)
	} else {
		d.Set("budget_reset_at", "")
	}

	if customerInlineBudgetFieldManaged(d, "max_budget") {
		if bt != nil && bt.MaxBudget != nil {
			d.Set("max_budget", *bt.MaxBudget)
		} else {
			d.Set("max_budget", 0.0)
		}
	}
	if customerInlineBudgetFieldManaged(d, "soft_budget") {
		if bt != nil && bt.SoftBudget != nil {
			d.Set("soft_budget", *bt.SoftBudget)
		} else {
			d.Set("soft_budget", 0.0)
		}
	}
	if customerInlineBudgetFieldManaged(d, "max_parallel_requests") {
		if bt != nil && bt.MaxParallelRequests != nil {
			d.Set("max_parallel_requests", *bt.MaxParallelRequests)
		} else {
			d.Set("max_parallel_requests", 0)
		}
	}
	if customerInlineBudgetFieldManaged(d, "tpm_limit") {
		if bt != nil && bt.TPMLimit != nil {
			d.Set("tpm_limit", *bt.TPMLimit)
		} else {
			d.Set("tpm_limit", 0)
		}
	}
	if customerInlineBudgetFieldManaged(d, "rpm_limit") {
		if bt != nil && bt.RPMLimit != nil {
			d.Set("rpm_limit", *bt.RPMLimit)
		} else {
			d.Set("rpm_limit", 0)
		}
	}
	if customerInlineBudgetFieldManaged(d, "tpd_limit") {
		if bt != nil && bt.TPDLimit != nil {
			d.Set("tpd_limit", *bt.TPDLimit)
		} else {
			d.Set("tpd_limit", 0)
		}
	}
	if customerInlineBudgetFieldManaged(d, "budget_duration") {
		if bt != nil && bt.BudgetDuration != nil {
			d.Set("budget_duration", *bt.BudgetDuration)
		} else {
			d.Set("budget_duration", "")
		}
	}
	if customerInlineBudgetFieldManaged(d, "model_max_budget") {
		var serverVal interface{}
		if bt != nil {
			serverVal = bt.ModelMaxBudget
		}
		d.Set("model_max_budget", customerNormalizeJSONMap(serverVal, d.Get("model_max_budget").(string)))
	}
	if customerInlineBudgetFieldManaged(d, "model_tpm_limit") {
		var serverVal interface{}
		if bt != nil {
			serverVal = bt.ModelTPMLimit
		}
		d.Set("model_tpm_limit", customerNormalizeJSONMap(serverVal, d.Get("model_tpm_limit").(string)))
	}
	if customerInlineBudgetFieldManaged(d, "model_rpm_limit") {
		var serverVal interface{}
		if bt != nil {
			serverVal = bt.ModelRPMLimit
		}
		d.Set("model_rpm_limit", customerNormalizeJSONMap(serverVal, d.Get("model_rpm_limit").(string)))
	}

	return nil
}

func resourceLiteLLMCustomerImport(_ context.Context, d *schema.ResourceData, m interface{}) ([]*schema.ResourceData, error) {
	if err := resourceLiteLLMCustomerRead(d, m); err != nil {
		return nil, err
	}
	if d.Id() == "" {
		return nil, fmt.Errorf("customer not found")
	}
	if eff := d.Get("effective_budget_id").(string); eff != "" {
		d.Set("budget_id", eff)
	}
	return []*schema.ResourceData{d}, nil
}

func resourceLiteLLMCustomerCreate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	payload, err := buildCustomerCreateData(d)
	if err != nil {
		return err
	}

	log.Printf("[DEBUG] Create customer request for user_id: %s", d.Get("user_id").(string))

	resp, err := MakeRequest(client, "POST", endpointCustomerNew, payload)
	if err != nil {
		return fmt.Errorf("error creating customer: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Errorf("error reading create customer response: %w", err)
	}
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusCreated {
		return fmt.Errorf("error creating customer: %s - %s", resp.Status, string(body))
	}

	var customerResp customerAPIResponse
	if err := json.Unmarshal(body, &customerResp); err != nil {
		return fmt.Errorf("error decoding create customer response: %w", err)
	}

	id := customerResp.UserID
	if id == "" {
		id = d.Get("user_id").(string)
	}
	d.SetId(id)
	log.Printf("[INFO] Customer created with ID: %s", id)

	return resourceLiteLLMCustomerRead(d, m)
}

func resourceLiteLLMCustomerRead(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	log.Printf("[INFO] Reading customer with ID: %s", d.Id())

	endpoint := fmt.Sprintf("%s?end_user_id=%s", endpointCustomerInfo, url.QueryEscape(d.Id()))
	resp, err := MakeRequest(client, "GET", endpoint, nil)
	if err != nil {
		return fmt.Errorf("error reading customer: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		log.Printf("[WARN] Customer with ID %s not found, removing from state", d.Id())
		d.SetId("")
		return nil
	}

	if err := handleResponse(resp, "reading customer"); err != nil {
		return err
	}

	var customerResp customerAPIResponse
	if err := json.NewDecoder(resp.Body).Decode(&customerResp); err != nil {
		return fmt.Errorf("error decoding customer info response: %w", err)
	}

	if err := setCustomerState(d, customerResp); err != nil {
		return err
	}

	log.Printf("[INFO] Successfully read customer with ID: %s", d.Id())
	return nil
}

func resourceLiteLLMCustomerUpdate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	payload, err := buildCustomerUpdateData(d)
	if err != nil {
		return err
	}

	log.Printf("[DEBUG] Update customer request for user_id: %s", d.Id())

	resp, err := MakeRequest(client, "POST", endpointCustomerUpdate, payload)
	if err != nil {
		return fmt.Errorf("error updating customer: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "updating customer"); err != nil {
		return err
	}

	log.Printf("[INFO] Successfully updated customer with ID: %s", d.Id())
	return resourceLiteLLMCustomerRead(d, m)
}

func resourceLiteLLMCustomerDelete(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	log.Printf("[INFO] Deleting customer with ID: %s", d.Id())

	resp, err := MakeRequest(client, "POST", endpointCustomerDelete, map[string]interface{}{
		"user_ids": []string{d.Id()},
	})
	if err != nil {
		return fmt.Errorf("error deleting customer: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		log.Printf("[WARN] Customer with ID %s already deleted", d.Id())
		d.SetId("")
		return nil
	}

	if err := handleResponse(resp, "deleting customer"); err != nil {
		return err
	}

	log.Printf("[INFO] Successfully deleted customer with ID: %s", d.Id())
	d.SetId("")
	return nil
}
