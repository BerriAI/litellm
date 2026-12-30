package litellm

import (
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"strconv"
	"strings"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
)

const (
	endpointTagNew    = "/tag/new"
	endpointTagInfo   = "/tag/info"
	endpointTagUpdate = "/tag/update"
	endpointTagDelete = "/tag/delete"
)

type tagBudgetTable struct {
	BudgetID            string      `json:"budget_id"`
	MaxBudget           *float64    `json:"max_budget"`
	SoftBudget          *float64    `json:"soft_budget"`
	MaxParallelRequests *int        `json:"max_parallel_requests"`
	TPMLimit            *int        `json:"tpm_limit"`
	RPMLimit            *int        `json:"rpm_limit"`
	BudgetDuration      string      `json:"budget_duration"`
	ModelMaxBudget      interface{} `json:"model_max_budget"`
}

type tagInfoEntry struct {
	Name               string          `json:"name"`
	Description        string          `json:"description"`
	Models             []string        `json:"models"`
	CreatedAt          string          `json:"created_at"`
	UpdatedAt          string          `json:"updated_at"`
	CreatedBy          string          `json:"created_by"`
	LitellmBudgetTable *tagBudgetTable `json:"litellm_budget_table"`
}

func resourceLiteLLMTag() *schema.Resource {
	return &schema.Resource{
		Create: resourceLiteLLMTagCreate,
		Read:   resourceLiteLLMTagRead,
		Update: resourceLiteLLMTagUpdate,
		Delete: resourceLiteLLMTagDelete,

		Importer: &schema.ResourceImporter{StateContext: schema.ImportStatePassthroughContext},

		Schema: map[string]*schema.Schema{
			"name": {
				Type:        schema.TypeString,
				Required:    true,
				ForceNew:    true,
				Description: "Unique name of the tag. Also used as the resource ID.",
			},
			"description": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Description of the tag.",
			},
			"models": {
				Type:        schema.TypeList,
				Optional:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "List of model IDs this tag applies to.",
			},
			"budget_id": {
				Type:             schema.TypeString,
				Optional:         true,
				DiffSuppressFunc: tagSuppressProxyCreatedBudgetID,
				Description:      "Existing budget ID to associate with this tag. When unset, it holds the ID of the budget the proxy creates for the tag's inline budget fields.",
			},
			"max_budget": {
				Type:             schema.TypeFloat,
				Optional:         true,
				DiffSuppressFunc: tagSuppressLimitAbsentFromLinkedBudget,
				Description:      "Max budget in USD for this tag.",
			},
			"soft_budget": {
				Type:             schema.TypeFloat,
				Optional:         true,
				DiffSuppressFunc: tagSuppressLimitAbsentFromLinkedBudget,
				Description:      "Soft budget in USD for this tag.",
			},
			"max_parallel_requests": {
				Type:             schema.TypeInt,
				Optional:         true,
				DiffSuppressFunc: tagSuppressLimitAbsentFromLinkedBudget,
				Description:      "Max concurrent requests allowed for this tag.",
			},
			"tpm_limit": {
				Type:             schema.TypeInt,
				Optional:         true,
				DiffSuppressFunc: tagSuppressLimitAbsentFromLinkedBudget,
				Description:      "Max tokens per minute for this tag.",
			},
			"rpm_limit": {
				Type:             schema.TypeInt,
				Optional:         true,
				DiffSuppressFunc: tagSuppressLimitAbsentFromLinkedBudget,
				Description:      "Max requests per minute for this tag.",
			},
			"budget_duration": {
				Type:             schema.TypeString,
				Optional:         true,
				DiffSuppressFunc: tagSuppressLimitAbsentFromLinkedBudget,
				Description:      "Duration for budget reset (e.g. '1h', '1d', '30d').",
			},
			"model_max_budget": {
				Type:             schema.TypeString,
				Optional:         true,
				DiffSuppressFunc: tagSuppressEquivalentModelMaxBudget,
				Description:      "JSON object string with per-model budget configuration.",
			},
			"owns_budget": {
				Type:        schema.TypeBool,
				Computed:    true,
				Description: "Whether the proxy created this tag's budget from the tag's own limits. False when the tag links an existing budget through budget_id.",
			},
		},
	}
}

// budget_id and model_max_budget are not Computed, so they stay known at plan
// time and count or for_each can depend on them. Leaving either out of the
// config keeps what the proxy holds instead of planning its removal.
func tagSuppressProxyCreatedBudgetID(_, oldValue, newValue string, _ *schema.ResourceData) bool {
	return newValue == "" && oldValue != ""
}

func tagEmptyModelMaxBudget(value string) bool {
	return value == "" || value == "null" || value == "{}"
}

func tagSuppressEquivalentModelMaxBudget(k, oldValue, newValue string, d *schema.ResourceData) bool {
	if newValue == "" {
		return true
	}
	if tagEmptyModelMaxBudget(oldValue) {
		if tagEmptyModelMaxBudget(newValue) || tagLinksSharedBudget(d) {
			return true
		}
		oldValue = "{}"
	}
	if tagEmptyModelMaxBudget(newValue) {
		newValue = "{}"
	}
	return budgetSuppressEquivalentJSON(k, normalizeTagModelMaxBudget(oldValue), normalizeTagModelMaxBudget(newValue), d)
}

// A tag that links an existing budget through budget_id shares it with every
// other entity on that budget. A limit the tag declares that the linked budget
// does not hold is not planned, so the tag never writes into the shared budget.
// The SDK stores an unset number as 0, so a limit the linked budget holds as 0
// cannot be told apart from one it lacks and is not planned either.
// A budget the proxy created for this tag is the tag's own, so writing that
// budget's ID into budget_id does not make it shared.
func tagSuppressLimitAbsentFromLinkedBudget(_, oldValue, _ string, d *schema.ResourceData) bool {
	return (oldValue == "" || oldValue == "0") && tagLinksSharedBudget(d)
}

func tagLinksSharedBudget(d *schema.ResourceData) bool {
	if d == nil || d.Id() == "" || d.GetRawConfig().IsNull() {
		return false
	}
	budgetID, diags := d.GetRawConfigAt(cty.GetAttrPath("budget_id"))
	if diags.HasError() || budgetID.IsNull() {
		return false
	}
	if !budgetID.IsKnown() {
		return true
	}
	if budgetID.AsString() == "" {
		return false
	}
	ownsBudget, _ := d.GetChange("owns_budget")
	stateBudgetID, _ := d.GetChange("budget_id")
	return !(ownsBudget.(bool) && stateBudgetID.(string) == budgetID.AsString())
}

func tagConfiguresBudgetID(d *schema.ResourceData) bool {
	budgetID, diags := d.GetRawConfigAt(cty.GetAttrPath("budget_id"))
	if diags.HasError() || budgetID.IsNull() {
		return false
	}
	return !budgetID.IsKnown() || budgetID.AsString() != ""
}

// The proxy stores model_max_budget as written on create and in its canonical
// form after an update: budget_limit and time_period become max_budget and
// budget_duration, and numeric strings become numbers. Both forms must compare
// equal or the same change is planned on every run.
func normalizeTagModelMaxBudget(value string) string {
	var models map[string]interface{}
	if err := json.Unmarshal([]byte(value), &models); err != nil {
		return value
	}
	for _, model := range models {
		entry, ok := model.(map[string]interface{})
		if !ok {
			continue
		}
		for alias, canonical := range map[string]string{"budget_limit": "max_budget", "time_period": "budget_duration"} {
			if aliased, ok := entry[alias]; ok {
				entry[canonical] = aliased
				delete(entry, alias)
			}
		}
		for _, key := range []string{"max_budget", "tpm_limit", "rpm_limit"} {
			if text, ok := entry[key].(string); ok {
				if number, err := strconv.ParseFloat(strings.TrimSpace(text), 64); err == nil {
					entry[key] = number
				}
			}
		}
	}
	normalized, err := json.Marshal(models)
	if err != nil {
		return value
	}
	return string(normalized)
}

// setTagBudgetAttribute stores what the proxy holds for a budget attribute and
// leaves one it does not hold null unless state has a value to clear.
func setTagBudgetAttribute[T comparable](d *schema.ResourceData, key string, value *T) {
	var zero T
	if value != nil && *value != zero {
		d.Set(key, *value)
		return
	}
	if value != nil {
		if _, isString := any(zero).(string); !isString {
			d.Set(key, zero)
			return
		}
	}
	if _, inState := d.GetOk(key); inState {
		d.Set(key, nil)
	}
}

// d.Get merges state into attributes the config leaves out, so a budget_id or
// model_max_budget read from the proxy must not be sent back as if the config
// had declared it.
func tagAttributeNotConfigured(d *schema.ResourceData, key string) bool {
	raw, diags := d.GetRawConfigAt(cty.GetAttrPath(key))
	return !diags.HasError() && raw.IsNull()
}

func buildTagData(d *schema.ResourceData, name string) (map[string]interface{}, error) {
	tagData := map[string]interface{}{
		"name": name,
	}

	for _, key := range []string{"description", "models", "budget_id", "max_budget", "soft_budget",
		"max_parallel_requests", "tpm_limit", "rpm_limit", "budget_duration"} {
		if key == "budget_id" && tagAttributeNotConfigured(d, key) {
			continue
		}
		if v, ok := d.GetOk(key); ok {
			tagData[key] = v
		}
	}

	if v, ok := d.GetOk("model_max_budget"); ok && !tagAttributeNotConfigured(d, "model_max_budget") {
		var modelMaxBudget map[string]interface{}
		if err := json.Unmarshal([]byte(v.(string)), &modelMaxBudget); err != nil {
			return nil, fmt.Errorf("model_max_budget must be a JSON object: %w", err)
		}
		tagData["model_max_budget"] = modelMaxBudget
	}

	return tagData, nil
}

// fetchTagInfo returns the tag entry, or gone=true when the proxy reports the tag missing.
func fetchTagInfo(client *Client, name string) (*tagInfoEntry, bool, error) {
	resp, err := MakeRequest(client, "POST", endpointTagInfo, map[string]interface{}{
		"names": []string{name},
	})
	if err != nil {
		return nil, false, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, false, fmt.Errorf("failed to read tag info response: %w", err)
	}

	if resp.StatusCode == http.StatusNotFound ||
		(resp.StatusCode != http.StatusOK && strings.Contains(string(body), "Tags not found")) {
		return nil, true, nil
	}
	if resp.StatusCode != http.StatusOK {
		return nil, false, fmt.Errorf("error reading tag: %s - %s", resp.Status, string(body))
	}

	var tags map[string]tagInfoEntry
	if err := json.Unmarshal(body, &tags); err != nil {
		return nil, false, fmt.Errorf("error decoding tag info response: %w", err)
	}

	entry, ok := tags[name]
	if !ok {
		return nil, true, nil
	}
	return &entry, false, nil
}

func resourceLiteLLMTagCreate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	name := d.Get("name").(string)
	tagData, err := buildTagData(d, name)
	if err != nil {
		return err
	}

	log.Printf("[DEBUG] Create tag request payload: %+v", tagData)

	resp, err := MakeRequest(client, "POST", endpointTagNew, tagData)
	if err != nil {
		return fmt.Errorf("error creating tag: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "creating tag"); err != nil {
		return err
	}

	d.SetId(name)
	log.Printf("[INFO] Tag created with name: %s", name)

	if err := resourceLiteLLMTagRead(d, m); err != nil {
		return err
	}
	if d.Id() != "" {
		d.Set("owns_budget", d.Get("budget_id").(string) != "" && !tagConfiguresBudgetID(d))
	}
	return nil
}

func resourceLiteLLMTagRead(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	log.Printf("[INFO] Reading tag with name: %s", d.Id())

	entry, gone, err := fetchTagInfo(client, d.Id())
	if err != nil {
		return err
	}
	if gone {
		log.Printf("[WARN] Tag %s not found, removing from state", d.Id())
		d.SetId("")
		return nil
	}

	d.Set("name", d.Id())
	d.Set("description", GetStringValue(entry.Description, d.Get("description").(string)))
	if entry.Models != nil {
		d.Set("models", entry.Models)
	}

	bt := entry.LitellmBudgetTable
	if bt == nil {
		bt = &tagBudgetTable{}
	}
	budgetID := ""
	if entry.LitellmBudgetTable != nil {
		budgetID = GetStringValue(bt.BudgetID, d.Get("budget_id").(string))
	}
	modelMaxBudget, _ := budgetModelMaxBudgetString(bt.ModelMaxBudget)
	if budgetID != d.Get("budget_id").(string) {
		d.Set("owns_budget", false)
	}
	setTagBudgetAttribute(d, "budget_id", &budgetID)
	setTagBudgetAttribute(d, "max_budget", bt.MaxBudget)
	setTagBudgetAttribute(d, "soft_budget", bt.SoftBudget)
	setTagBudgetAttribute(d, "max_parallel_requests", bt.MaxParallelRequests)
	setTagBudgetAttribute(d, "tpm_limit", bt.TPMLimit)
	setTagBudgetAttribute(d, "rpm_limit", bt.RPMLimit)
	setTagBudgetAttribute(d, "budget_duration", &bt.BudgetDuration)
	setTagBudgetAttribute(d, "model_max_budget", &modelMaxBudget)

	log.Printf("[INFO] Successfully read tag with name: %s", d.Id())
	return nil
}

func resourceLiteLLMTagUpdate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	tagData, err := buildTagData(d, d.Id())
	if err != nil {
		return err
	}
	log.Printf("[DEBUG] Update tag request payload: %+v", tagData)

	priorOwnsBudget, _ := d.GetChange("owns_budget")
	priorBudgetID, _ := d.GetChange("budget_id")

	resp, err := MakeRequest(client, "POST", endpointTagUpdate, tagData)
	if err != nil {
		return fmt.Errorf("error updating tag: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "updating tag"); err != nil {
		return err
	}

	log.Printf("[INFO] Successfully updated tag with name: %s", d.Id())
	if err := resourceLiteLLMTagRead(d, m); err != nil {
		return err
	}
	if d.Id() != "" {
		budgetID := d.Get("budget_id").(string)
		keptOwnBudget := priorOwnsBudget.(bool) && budgetID == priorBudgetID.(string)
		proxyCreatedBudget := priorBudgetID.(string) == "" && !tagConfiguresBudgetID(d)
		d.Set("owns_budget", budgetID != "" && (keptOwnBudget || proxyCreatedBudget))
	}
	return nil
}

func resourceLiteLLMTagDelete(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	log.Printf("[INFO] Deleting tag with name: %s", d.Id())

	resp, err := MakeRequest(client, "POST", endpointTagDelete, map[string]interface{}{
		"name": d.Id(),
	})
	if err != nil {
		return fmt.Errorf("error deleting tag: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "deleting tag"); err != nil {
		return err
	}

	log.Printf("[INFO] Successfully deleted tag with name: %s", d.Id())
	d.SetId("")
	return nil
}
