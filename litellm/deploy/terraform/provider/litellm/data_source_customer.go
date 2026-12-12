package litellm

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"strconv"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

func customerComputedFieldsSchema() map[string]*schema.Schema {
	return map[string]*schema.Schema{
		"user_id": {
			Type:        schema.TypeString,
			Computed:    true,
			Description: "Unique identifier for the customer (end-user)",
		},
		"alias": {
			Type:        schema.TypeString,
			Computed:    true,
			Description: "Human-friendly alias for the customer",
		},
		"blocked": {
			Type:        schema.TypeBool,
			Computed:    true,
			Description: "Whether requests are blocked for this customer",
		},
		"spend": {
			Type:        schema.TypeFloat,
			Computed:    true,
			Description: "Current spend in USD for this customer",
		},
		"allowed_model_region": {
			Type:        schema.TypeString,
			Computed:    true,
			Description: "Allowed model region for this customer",
		},
		"default_model": {
			Type:        schema.TypeString,
			Computed:    true,
			Description: "Default model for this customer",
		},
		"models": {
			Type:        schema.TypeList,
			Computed:    true,
			Elem:        &schema.Schema{Type: schema.TypeString},
			Description: "List of models this customer is allowed to call",
		},
		"budget_id": {
			Type:        schema.TypeString,
			Computed:    true,
			Description: "ID of the budget attached to this customer",
		},
		"max_budget": {
			Type:        schema.TypeFloat,
			Computed:    true,
			Description: "Maximum budget in USD from the attached budget",
		},
		"soft_budget": {
			Type:        schema.TypeFloat,
			Computed:    true,
			Description: "Soft budget in USD from the attached budget",
		},
		"max_parallel_requests": {
			Type:        schema.TypeInt,
			Computed:    true,
			Description: "Maximum concurrent requests from the attached budget",
		},
		"tpm_limit": {
			Type:        schema.TypeInt,
			Computed:    true,
			Description: "Maximum tokens per minute from the attached budget",
		},
		"rpm_limit": {
			Type:        schema.TypeInt,
			Computed:    true,
			Description: "Maximum requests per minute from the attached budget",
		},
		"tpd_limit": {
			Type:        schema.TypeInt,
			Computed:    true,
			Description: "Maximum tokens per day from the attached budget",
		},
		"budget_duration": {
			Type:        schema.TypeString,
			Computed:    true,
			Description: "Budget reset period from the attached budget",
		},
		"budget_reset_at": {
			Type:        schema.TypeString,
			Computed:    true,
			Description: "Datetime when the customer's budget resets",
		},
		"object_permission_id": {
			Type:        schema.TypeString,
			Computed:    true,
			Description: "Server-assigned identifier for the customer's object permissions",
		},
		"object_permission": {
			Type:        schema.TypeString,
			Computed:    true,
			Description: "JSON object string of customer-specific object permissions",
		},
	}
}

func flattenCustomer(resp customerAPIResponse) map[string]interface{} {
	item := map[string]interface{}{
		"user_id":               resp.UserID,
		"alias":                 "",
		"blocked":               resp.Blocked,
		"spend":                 resp.Spend,
		"allowed_model_region":  "",
		"default_model":         "",
		"models":                []string{},
		"budget_id":             "",
		"max_budget":            0.0,
		"soft_budget":           0.0,
		"max_parallel_requests": 0,
		"tpm_limit":             0,
		"rpm_limit":             0,
		"tpd_limit":             0,
		"budget_duration":       "",
		"budget_reset_at":       "",
		"object_permission_id":  "",
		"object_permission":     "",
	}

	if resp.Alias != nil {
		item["alias"] = *resp.Alias
	}
	if resp.AllowedModelRegion != nil {
		item["allowed_model_region"] = *resp.AllowedModelRegion
	}
	if resp.DefaultModel != nil {
		item["default_model"] = *resp.DefaultModel
	}
	if resp.Models != nil {
		item["models"] = resp.Models
	}
	if resp.BudgetID != nil {
		item["budget_id"] = *resp.BudgetID
	}
	if resp.ObjectPermissionID != nil {
		item["object_permission_id"] = *resp.ObjectPermissionID
	}
	if resp.ObjectPermission != nil {
		if encoded, err := json.Marshal(resp.ObjectPermission); err == nil {
			item["object_permission"] = string(encoded)
		}
	}

	if bt := resp.LitellmBudgetTable; bt != nil {
		if bt.MaxBudget != nil {
			item["max_budget"] = *bt.MaxBudget
		}
		if bt.SoftBudget != nil {
			item["soft_budget"] = *bt.SoftBudget
		}
		if bt.MaxParallelRequests != nil {
			item["max_parallel_requests"] = *bt.MaxParallelRequests
		}
		if bt.TPMLimit != nil {
			item["tpm_limit"] = *bt.TPMLimit
		}
		if bt.RPMLimit != nil {
			item["rpm_limit"] = *bt.RPMLimit
		}
		if bt.TPDLimit != nil {
			item["tpd_limit"] = *bt.TPDLimit
		}
		if bt.BudgetDuration != nil {
			item["budget_duration"] = *bt.BudgetDuration
		}
		if bt.BudgetResetAt != nil {
			item["budget_reset_at"] = *bt.BudgetResetAt
		}
	}

	return item
}

func dataSourceLiteLLMCustomer() *schema.Resource {
	s := customerComputedFieldsSchema()
	s["user_id"] = &schema.Schema{
		Type:        schema.TypeString,
		Required:    true,
		Description: "Unique identifier of the customer (end-user) to look up",
	}

	return &schema.Resource{
		Read:   dataSourceLiteLLMCustomerRead,
		Schema: s,
	}
}

func dataSourceLiteLLMCustomerRead(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	userID := d.Get("user_id").(string)

	log.Printf("[INFO] Reading customer data source with user_id: %s", userID)

	endpoint := fmt.Sprintf("%s?end_user_id=%s", endpointCustomerInfo, url.QueryEscape(userID))
	resp, err := MakeRequest(client, "GET", endpoint, nil)
	if err != nil {
		return fmt.Errorf("error reading customer: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		return fmt.Errorf("customer '%s' not found", userID)
	}
	if err := handleResponse(resp, "reading customer"); err != nil {
		return err
	}

	var customerResp customerAPIResponse
	if err := json.NewDecoder(resp.Body).Decode(&customerResp); err != nil {
		return fmt.Errorf("error decoding customer info response: %w", err)
	}

	flat := flattenCustomer(customerResp)
	for k, v := range flat {
		d.Set(k, v)
	}

	if customerResp.UserID != "" {
		d.SetId(customerResp.UserID)
	} else {
		d.SetId(userID)
	}

	return nil
}

func dataSourceLiteLLMCustomers() *schema.Resource {
	return &schema.Resource{
		Read: dataSourceLiteLLMCustomersRead,

		Schema: map[string]*schema.Schema{
			"page": {
				Type:         schema.TypeInt,
				Optional:     true,
				Default:      1,
				ValidateFunc: validation.IntAtLeast(1),
				Description:  "Page number to retrieve (1-indexed)",
			},
			"page_size": {
				Type:         schema.TypeInt,
				Optional:     true,
				Default:      50,
				ValidateFunc: validation.IntBetween(1, 100),
				Description:  "Number of customers per page (1-100)",
			},
			"search": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Case-insensitive search filter matching customer user_id or alias",
			},
			"customers": {
				Type:        schema.TypeList,
				Computed:    true,
				Description: "List of LiteLLM customers",
				Elem: &schema.Resource{
					Schema: customerComputedFieldsSchema(),
				},
			},
			"ids": {
				Type:        schema.TypeList,
				Computed:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "List of customer user IDs",
			},
		},
	}
}

func dataSourceLiteLLMCustomersRead(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	params := url.Values{}
	params.Set("page", strconv.Itoa(d.Get("page").(int)))
	params.Set("page_size", strconv.Itoa(d.Get("page_size").(int)))
	if search, ok := d.GetOk("search"); ok {
		params.Set("search", search.(string))
	}

	endpoint := fmt.Sprintf("%s?%s", endpointCustomerList, params.Encode())
	log.Printf("[INFO] Listing customers via %s", endpoint)

	resp, err := MakeRequest(client, "GET", endpoint, nil)
	if err != nil {
		return fmt.Errorf("error listing customers: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "listing customers"); err != nil {
		return err
	}

	var listResp []customerAPIResponse
	if err := json.NewDecoder(resp.Body).Decode(&listResp); err != nil {
		return fmt.Errorf("error decoding customers list response: %w", err)
	}

	customers := make([]map[string]interface{}, 0, len(listResp))
	ids := make([]string, 0, len(listResp))
	for _, c := range listResp {
		customers = append(customers, flattenCustomer(c))
		ids = append(ids, c.UserID)
	}

	d.Set("customers", customers)
	d.Set("ids", ids)
	d.SetId(fmt.Sprintf("customers-%s", params.Encode()))

	log.Printf("[INFO] Successfully listed %d customers", len(customers))
	return nil
}
