package litellm

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"reflect"
	"strconv"
	"strings"

	"github.com/google/uuid"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
)

const (
	endpointOrganizationNew    = "/organization/new"
	endpointOrganizationInfo   = "/organization/info"
	endpointOrganizationUpdate = "/organization/update"
	endpointOrganizationDelete = "/organization/delete"

	organizationMaxBudgetAlertEmailsKey = "max_budget_alert_emails"
)

func resourceLiteLLMOrganization() *schema.Resource {
	return &schema.Resource{
		Create: resourceLiteLLMOrganizationCreate,
		Read:   resourceLiteLLMOrganizationRead,
		Update: resourceLiteLLMOrganizationUpdate,
		Delete: resourceLiteLLMOrganizationDelete,
		Importer: &schema.ResourceImporter{
			StateContext: schema.ImportStatePassthroughContext,
		},

		Schema: map[string]*schema.Schema{
			"organization_alias": {
				Type:     schema.TypeString,
				Required: true,
			},
			"metadata": {
				Type:     schema.TypeMap,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"models": {
				Type:     schema.TypeList,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"max_budget": {
				Type:     schema.TypeFloat,
				Optional: true,
			},
			"budget_id": {
				Type: schema.TypeString, Optional: true, Computed: true,
				Description: "Budget attached to this organization. Only proxy admins can change it.",
			},
			"model_max_budget": {
				Type: schema.TypeString, Optional: true, Computed: true,
				ValidateFunc:     validateKeyModelMaxBudget,
				DiffSuppressFunc: teamMemberModelMaxBudgetEquivalent,
				Description:      "Per-model budgets as a JSON object keyed by model name.",
			},
			"max_budget_alert_emails": {
				Type:             schema.TypeString,
				Optional:         true,
				Computed:         true,
				ValidateFunc:     validateOrganizationMaxBudgetAlertEmails,
				DiffSuppressFunc: organizationMaxBudgetAlertEmailsEquivalent,
				Description:      "JSON object mapping whole-number budget percentages (1 to 100) to recipient email lists for organization spend threshold alerts.",
			},
			"budget_duration": {
				Type:     schema.TypeString,
				Optional: true,
			},
			"tpm_limit": {
				Type:     schema.TypeInt,
				Optional: true,
			},
			"rpm_limit": {
				Type:     schema.TypeInt,
				Optional: true,
			},
			"blocked": {
				Type:     schema.TypeBool,
				Optional: true,
			},
		},
	}
}

func resourceLiteLLMOrganizationCreate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	orgID := uuid.New().String()
	orgData := buildOrganizationData(d, orgID)
	if budgetID, ok := d.GetOk("budget_id"); ok {
		orgData["budget_id"] = budgetID
	}
	if raw, ok := d.GetOk("model_max_budget"); ok {
		orgData["model_max_budget"] = parseKeyModelMaxBudget(raw.(string))
	}
	if raw, ok := d.GetOk(organizationMaxBudgetAlertEmailsKey); ok {
		parsed, err := parseOrganizationMaxBudgetAlertEmails(raw.(string))
		if err != nil {
			return fmt.Errorf("invalid %s: %w", organizationMaxBudgetAlertEmailsKey, err)
		}
		if len(parsed) > 0 {
			setOrganizationMetadataField(orgData, organizationMaxBudgetAlertEmailsKey, parsed)
		}
	}

	log.Printf("[DEBUG] Create organization request payload: %+v", orgData)

	resp, err := MakeRequest(client, "POST", endpointOrganizationNew, orgData)
	if err != nil {
		return fmt.Errorf("error creating organization: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "creating organization"); err != nil {
		return err
	}

	d.SetId(orgID)
	log.Printf("[INFO] Organization created with ID: %s", orgID)

	return resourceLiteLLMOrganizationRead(d, m)
}

func resourceLiteLLMOrganizationRead(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	log.Printf("[INFO] Reading organization with ID: %s", d.Id())

	resp, err := MakeRequest(client, "POST", endpointOrganizationInfo, map[string]interface{}{
		"organizations": []string{d.Id()},
	})
	if err != nil {
		return fmt.Errorf("error reading organization: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		log.Printf("[WARN] Organization with ID %s not found, removing from state", d.Id())
		d.SetId("")
		return nil
	}

	var orgResps []OrganizationResponse
	if err := json.NewDecoder(resp.Body).Decode(&orgResps); err != nil {
		return fmt.Errorf("error decoding organization info response: %w", err)
	}

	if len(orgResps) == 0 {
		log.Printf("[WARN] Organization with ID %s not found in response, removing from state", d.Id())
		d.SetId("")
		return nil
	}

	orgResp := orgResps[0]
	if err := d.Set("budget_id", orgResp.BudgetID); err != nil {
		return err
	}
	budget := ""
	if orgResp.Budget != nil && orgResp.Budget.ModelMaxBudget != nil {
		raw, err := json.Marshal(orgResp.Budget.ModelMaxBudget)
		if err != nil {
			return err
		}
		budget = string(raw)
	}
	if err := d.Set("model_max_budget", budget); err != nil {
		return err
	}

	d.Set("organization_alias", GetStringValue(orgResp.OrganizationAlias, d.Get("organization_alias").(string)))

	if orgResp.Metadata != nil {
		alertEmails, err := encodeOrganizationMaxBudgetAlertEmails(orgResp.Metadata[organizationMaxBudgetAlertEmailsKey])
		if err != nil {
			return err
		}
		if err := d.Set(organizationMaxBudgetAlertEmailsKey, alertEmails); err != nil {
			return err
		}
		if err := d.Set("metadata", organizationStringMetadata(orgResp.Metadata)); err != nil {
			return err
		}
	} else {
		if err := d.Set(organizationMaxBudgetAlertEmailsKey, ""); err != nil {
			return err
		}
		d.Set("metadata", d.Get("metadata"))
	}

	if orgResp.Models != nil {
		d.Set("models", orgResp.Models)
	} else {
		d.Set("models", d.Get("models"))
	}

	if orgResp.MaxBudget != nil {
		d.Set("max_budget", *orgResp.MaxBudget)
	}
	d.Set("budget_duration", GetStringValue(orgResp.BudgetDuration, d.Get("budget_duration").(string)))
	if orgResp.TPMLimit != nil {
		d.Set("tpm_limit", *orgResp.TPMLimit)
	}
	if orgResp.RPMLimit != nil {
		d.Set("rpm_limit", *orgResp.RPMLimit)
	}
	d.Set("blocked", GetBoolValue(orgResp.Blocked, d.Get("blocked").(bool)))

	log.Printf("[INFO] Successfully read organization with ID: %s", d.Id())
	return nil
}

func resourceLiteLLMOrganizationUpdate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	orgData := buildOrganizationData(d, d.Id())
	if budgetID, ok := d.GetOk("budget_id"); ok && d.HasChange("budget_id") {
		orgData["budget_id"] = budgetID
	}
	if d.HasChange("model_max_budget") {
		orgData["model_max_budget"] = parseKeyModelMaxBudget(d.Get("model_max_budget").(string))
	}
	var parsedAlerts map[string][]string
	alertsChanged := d.HasChange(organizationMaxBudgetAlertEmailsKey)
	if alertsChanged {
		if raw := d.Get(organizationMaxBudgetAlertEmailsKey).(string); raw != "" {
			var err error
			parsedAlerts, err = parseOrganizationMaxBudgetAlertEmails(raw)
			if err != nil {
				return fmt.Errorf("invalid %s: %w", organizationMaxBudgetAlertEmailsKey, err)
			}
		}
	}
	log.Printf("[DEBUG] Update organization request payload: %+v", orgData)

	resp, err := MakeRequest(client, "PATCH", endpointOrganizationUpdate, orgData)
	if err != nil {
		return fmt.Errorf("error updating organization: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "updating organization"); err != nil {
		return err
	}

	if alertsChanged {
		if err := replaceOrganizationAlertEmails(client, d.Id(), parsedAlerts); err != nil {
			return err
		}
	}

	log.Printf("[INFO] Successfully updated organization with ID: %s", d.Id())
	return resourceLiteLLMOrganizationRead(d, m)
}

func replaceOrganizationAlertEmails(client *Client, orgID string, alerts map[string][]string) error {
	infoResp, err := MakeRequest(client, "POST", endpointOrganizationInfo, map[string]interface{}{
		"organizations": []string{orgID},
	})
	if err != nil {
		return fmt.Errorf("error reading organization metadata before updating %s: %w", organizationMaxBudgetAlertEmailsKey, err)
	}
	defer infoResp.Body.Close()

	if err := handleResponse(infoResp, "reading organization metadata"); err != nil {
		return err
	}

	var orgResps []OrganizationResponse
	if err := json.NewDecoder(infoResp.Body).Decode(&orgResps); err != nil {
		return fmt.Errorf("error decoding organization info response: %w", err)
	}

	metadata := map[string]interface{}{}
	if len(orgResps) > 0 && orgResps[0].Metadata != nil {
		for k, v := range orgResps[0].Metadata {
			metadata[k] = v
		}
	}
	if len(alerts) > 0 {
		metadata[organizationMaxBudgetAlertEmailsKey] = alerts
	} else {
		delete(metadata, organizationMaxBudgetAlertEmailsKey)
	}

	patchResp, err := MakeRequest(client, "PATCH", fmt.Sprintf("/v2/organization/%s", url.PathEscape(orgID)), map[string]interface{}{
		"metadata": metadata,
	})
	if err != nil {
		return fmt.Errorf("error updating organization %s: %w", organizationMaxBudgetAlertEmailsKey, err)
	}
	defer patchResp.Body.Close()

	return handleResponse(patchResp, "updating organization metadata")
}

func resourceLiteLLMOrganizationDelete(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	log.Printf("[INFO] Deleting organization with ID: %s", d.Id())

	deleteData := map[string]interface{}{
		"organization_ids": []string{d.Id()},
	}

	resp, err := MakeRequest(client, "DELETE", endpointOrganizationDelete, deleteData)

	if err != nil {
		return fmt.Errorf("error deleting organization: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "deleting organization"); err != nil {
		return err
	}

	log.Printf("[INFO] Successfully deleted organization with ID: %s", d.Id())
	d.SetId("")
	return nil
}

func buildOrganizationData(d *schema.ResourceData, orgID string) map[string]interface{} {
	orgData := map[string]interface{}{
		"organization_id":    orgID,
		"organization_alias": d.Get("organization_alias").(string),
	}

	for _, key := range []string{"models", "max_budget", "budget_duration", "tpm_limit", "rpm_limit", "blocked"} {
		if v, ok := d.GetOk(key); ok {
			orgData[key] = v
		}
	}
	if v, ok := d.GetOk("metadata"); ok {
		metadata := map[string]interface{}{}
		for k, val := range v.(map[string]interface{}) {
			metadata[k] = val
		}
		orgData["metadata"] = metadata
	}

	return orgData
}

func setOrganizationMetadataField(orgData map[string]interface{}, key string, value interface{}) {
	metadata, ok := orgData["metadata"].(map[string]interface{})
	if !ok || metadata == nil {
		metadata = map[string]interface{}{}
	}
	metadata[key] = value
	orgData["metadata"] = metadata
}

func organizationStringMetadata(raw map[string]interface{}) map[string]string {
	metadata := map[string]string{}
	for k, v := range raw {
		if k == organizationMaxBudgetAlertEmailsKey {
			continue
		}
		if s, ok := v.(string); ok {
			metadata[k] = s
		}
	}
	return metadata
}

func parseOrganizationMaxBudgetAlertEmails(raw string) (map[string][]string, error) {
	var parsed map[string]json.RawMessage
	if err := json.Unmarshal([]byte(raw), &parsed); err != nil || parsed == nil {
		return nil, fmt.Errorf("must be a JSON object mapping percentage thresholds (1 to 100) to recipient emails")
	}
	result := make(map[string][]string, len(parsed))
	for pct, val := range parsed {
		n, err := strconv.Atoi(pct)
		if err != nil || n < 1 || n > 100 || strconv.Itoa(n) != pct {
			return nil, fmt.Errorf("threshold %q must be a whole number from 1 to 100", pct)
		}
		recipients, err := parseOrganizationAlertRecipients(val)
		if err != nil {
			return nil, fmt.Errorf("threshold %s: %w", pct, err)
		}
		if len(recipients) == 0 {
			return nil, fmt.Errorf("threshold %s needs at least one recipient email", pct)
		}
		result[pct] = recipients
	}
	return result, nil
}

func parseOrganizationAlertRecipients(raw json.RawMessage) ([]string, error) {
	var single string
	if err := json.Unmarshal(raw, &single); err == nil {
		var recipients []string
		for _, part := range strings.Split(single, ",") {
			if trimmed := strings.TrimSpace(part); trimmed != "" {
				recipients = append(recipients, trimmed)
			}
		}
		return recipients, nil
	}
	var list []string
	if err := json.Unmarshal(raw, &list); err != nil {
		return nil, fmt.Errorf("recipients must be a list of email strings or a comma-separated string")
	}
	var recipients []string
	for _, entry := range list {
		if trimmed := strings.TrimSpace(entry); trimmed != "" {
			recipients = append(recipients, trimmed)
		}
	}
	return recipients, nil
}

func validateOrganizationMaxBudgetAlertEmails(v interface{}, k string) ([]string, []error) {
	raw, ok := v.(string)
	if !ok || raw == "" {
		return nil, nil
	}
	if _, err := parseOrganizationMaxBudgetAlertEmails(raw); err != nil {
		return nil, []error{fmt.Errorf("%s: %w", k, err)}
	}
	return nil, nil
}

func isEmptyOrganizationAlertEmails(raw string) bool {
	if raw == "" {
		return true
	}
	parsed, err := parseOrganizationMaxBudgetAlertEmails(raw)
	return err == nil && len(parsed) == 0
}

func organizationMaxBudgetAlertEmailsEquivalent(_, oldValue, newValue string, _ *schema.ResourceData) bool {
	if isEmptyOrganizationAlertEmails(oldValue) && isEmptyOrganizationAlertEmails(newValue) {
		return true
	}
	oldParsed, oldErr := parseOrganizationMaxBudgetAlertEmails(oldValue)
	newParsed, newErr := parseOrganizationMaxBudgetAlertEmails(newValue)
	return oldErr == nil && newErr == nil && reflect.DeepEqual(oldParsed, newParsed)
}

func encodeOrganizationMaxBudgetAlertEmails(raw interface{}) (string, error) {
	if raw == nil {
		return "", nil
	}
	encoded, err := json.Marshal(raw)
	if err != nil {
		return "", err
	}
	parsed, err := parseOrganizationMaxBudgetAlertEmails(string(encoded))
	if err != nil || len(parsed) == 0 {
		return "", nil
	}
	canonical, err := json.Marshal(parsed)
	if err != nil {
		return "", err
	}
	return string(canonical), nil
}
