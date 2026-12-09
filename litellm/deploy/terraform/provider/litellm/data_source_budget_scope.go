package litellm

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
)

func budgetScopeComputedSchema() map[string]*schema.Schema {
	return map[string]*schema.Schema{
		"scope_id":        {Type: schema.TypeString, Computed: true, Description: "ID of the budget scope"},
		"team_id":         {Type: schema.TypeString, Computed: true, Description: "Team whose requests the scope limits"},
		"org_id":          {Type: schema.TypeString, Computed: true, Description: "Organization the scope is stored under, if any"},
		"ai_tools":        {Type: schema.TypeList, Computed: true, Elem: &schema.Schema{Type: schema.TypeString}, Description: "AI tools the scope applies to"},
		"user_ids":        {Type: schema.TypeList, Computed: true, Elem: &schema.Schema{Type: schema.TypeString}, Description: "Team members the scope applies to"},
		"per_member":      {Type: schema.TypeBool, Computed: true, Description: "Whether every team member gets their own budget"},
		"budget_id":       {Type: schema.TypeString, Computed: true, Description: "Budget the scope is linked to"},
		"max_budget":      {Type: schema.TypeFloat, Computed: true, Description: "Spend limit in USD for each budget window"},
		"budget_duration": {Type: schema.TypeString, Computed: true, Description: "UTC budget window"},
		"spend":           {Type: schema.TypeFloat, Computed: true, Description: "Spend in USD in the current budget window"},
		"by_user": {
			Type:        schema.TypeMap,
			Computed:    true,
			Elem:        &schema.Schema{Type: schema.TypeFloat},
			Description: "Current-window spend in USD per team member, for per_member scopes",
		},
		"resets_at": {Type: schema.TypeString, Computed: true, Description: "When the current budget window ends"},
	}
}

func budgetScopeEntry(scope budgetScopeResponse) map[string]interface{} {
	return map[string]interface{}{
		"scope_id":        scope.ScopeID,
		"team_id":         firstOrEmpty(scope.Match.TeamID),
		"org_id":          firstOrEmpty(scope.Match.OrgID),
		"ai_tools":        scope.Match.AITool,
		"user_ids":        scope.Match.UserID,
		"per_member":      len(scope.GroupBy) > 0,
		"budget_id":       scope.BudgetID,
		"max_budget":      scope.MaxBudget,
		"budget_duration": scope.BudgetDuration,
		"spend":           scope.Spend,
		"by_user":         scope.ByUser,
		"resets_at":       scope.ResetsAt,
	}
}

func dataSourceLiteLLMBudgetScope() *schema.Resource {
	s := budgetScopeComputedSchema()
	s["scope_id"] = &schema.Schema{
		Type:        schema.TypeString,
		Required:    true,
		Description: "ID of the budget scope to retrieve",
	}
	return &schema.Resource{
		Read:   dataSourceLiteLLMBudgetScopeRead,
		Schema: s,
	}
}

func dataSourceLiteLLMBudgetScopeRead(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	scopeID := d.Get("scope_id").(string)

	resp, err := MakeRequest(client, "GET", fmt.Sprintf("%s?scope_id=%s", endpointBudgetScopeInfo, url.QueryEscape(scopeID)), nil)
	if err != nil {
		return fmt.Errorf("failed to read budget scope: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		return fmt.Errorf("budget scope '%s' not found", scopeID)
	}

	scope, err := decodeBudgetScope(resp, "reading budget scope")
	if err != nil {
		return err
	}

	d.SetId(scope.ScopeID)
	for key, value := range budgetScopeEntry(scope) {
		if err := d.Set(key, value); err != nil {
			return fmt.Errorf("error setting %s: %w", key, err)
		}
	}
	return nil
}

func dataSourceLiteLLMBudgetScopes() *schema.Resource {
	return &schema.Resource{
		Read: dataSourceLiteLLMBudgetScopesRead,

		Schema: map[string]*schema.Schema{
			"team_id": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Only return scopes for this team",
			},
			"org_id": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Only return scopes for this organization",
			},
			"scopes": {
				Type:        schema.TypeList,
				Computed:    true,
				Description: "Budget scopes matching the filters, with current-window spend",
				Elem:        &schema.Resource{Schema: budgetScopeComputedSchema()},
			},
			"ids": {
				Type:        schema.TypeList,
				Computed:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "IDs of the budget scopes matching the filters",
			},
		},
	}
}

func dataSourceLiteLLMBudgetScopesRead(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	query := url.Values{}
	for _, field := range []string{"team_id", "org_id"} {
		if v, ok := d.GetOk(field); ok {
			query.Set(field, v.(string))
		}
	}
	endpoint := endpointBudgetScopeList
	if len(query) > 0 {
		endpoint = fmt.Sprintf("%s?%s", endpointBudgetScopeList, query.Encode())
	}

	resp, err := MakeRequest(client, "GET", endpoint, nil)
	if err != nil {
		return fmt.Errorf("failed to list budget scopes: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "listing budget scopes"); err != nil {
		return err
	}

	var scopeResps []budgetScopeResponse
	if err := json.NewDecoder(resp.Body).Decode(&scopeResps); err != nil {
		return fmt.Errorf("error decoding budget scope list response: %w", err)
	}

	scopes := make([]map[string]interface{}, 0, len(scopeResps))
	ids := make([]string, 0, len(scopeResps))
	for _, scope := range scopeResps {
		scopes = append(scopes, budgetScopeEntry(scope))
		ids = append(ids, scope.ScopeID)
	}

	d.SetId("budget_scopes:" + strings.Join([]string{d.Get("team_id").(string), d.Get("org_id").(string)}, ":"))
	if err := d.Set("scopes", scopes); err != nil {
		return fmt.Errorf("error setting scopes: %w", err)
	}
	d.Set("ids", ids)
	return nil
}
