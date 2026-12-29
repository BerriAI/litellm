package litellm

import (
	"encoding/json"
	"fmt"
	"strconv"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
)

type skillListResponse struct {
	Plugins []skillResponse `json:"plugins"`
	Count   int             `json:"count"`
}

func dataSourceLiteLLMSkill() *schema.Resource {
	return &schema.Resource{
		Read: dataSourceLiteLLMSkillRead,

		Schema: map[string]*schema.Schema{
			"name": {
				Type:        schema.TypeString,
				Required:    true,
				Description: "Name of the skill to retrieve.",
			},
			"plugin_id": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Server-assigned unique ID of the skill.",
			},
			"version": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Semantic version of the skill.",
			},
			"description": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Description of the skill.",
			},
			"source": {
				Type:        schema.TypeMap,
				Computed:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "Skill source specification.",
			},
			"author": {
				Type:        schema.TypeList,
				Computed:    true,
				Elem:        skillAuthorComputedSchema(),
				Description: "Author metadata for the skill.",
			},
			"homepage": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Homepage or documentation URL for the skill.",
			},
			"keywords": {
				Type:        schema.TypeList,
				Computed:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "Search keywords for the skill.",
			},
			"category": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Category for organizing the skill.",
			},
			"domain": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Domain classification for the skill.",
			},
			"namespace": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Namespace scoping the skill.",
			},
			"installation_preference": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Client installation preference for the skill.",
			},
			"enabled": {
				Type:        schema.TypeBool,
				Computed:    true,
				Description: "Whether the skill is enabled in the marketplace.",
			},
			"created_at": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Timestamp when the skill was created.",
			},
			"updated_at": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Timestamp when the skill was last updated.",
			},
			"created_by": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "User that created the skill.",
			},
		},
	}
}

func dataSourceLiteLLMSkillRead(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	name := d.Get("name").(string)

	skill, gone, err := fetchSkill(client, name)
	if err != nil {
		return fmt.Errorf("failed to read skill: %w", err)
	}
	if gone {
		return fmt.Errorf("skill '%s' not found", name)
	}

	d.SetId(skill.Name)
	return setSkillResourceState(d, skill)
}

func dataSourceLiteLLMSkills() *schema.Resource {
	return &schema.Resource{
		Read: dataSourceLiteLLMSkillsRead,

		Schema: map[string]*schema.Schema{
			"enabled_only": {
				Type:        schema.TypeBool,
				Optional:    true,
				Default:     false,
				Description: "When true, only return enabled skills.",
			},
			"ids": {
				Type:        schema.TypeList,
				Computed:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "Names of all returned skills (skill names are their IDs).",
			},
			"skills": {
				Type:        schema.TypeList,
				Computed:    true,
				Description: "List of skills.",
				Elem: &schema.Resource{
					Schema: map[string]*schema.Schema{
						"plugin_id":               {Type: schema.TypeString, Computed: true},
						"name":                    {Type: schema.TypeString, Computed: true},
						"version":                 {Type: schema.TypeString, Computed: true},
						"description":             {Type: schema.TypeString, Computed: true},
						"source":                  {Type: schema.TypeMap, Computed: true, Elem: &schema.Schema{Type: schema.TypeString}},
						"author":                  {Type: schema.TypeList, Computed: true, Elem: skillAuthorComputedSchema()},
						"homepage":                {Type: schema.TypeString, Computed: true},
						"keywords":                {Type: schema.TypeList, Computed: true, Elem: &schema.Schema{Type: schema.TypeString}},
						"category":                {Type: schema.TypeString, Computed: true},
						"domain":                  {Type: schema.TypeString, Computed: true},
						"namespace":               {Type: schema.TypeString, Computed: true},
						"installation_preference": {Type: schema.TypeString, Computed: true},
						"enabled":                 {Type: schema.TypeBool, Computed: true},
						"created_at":              {Type: schema.TypeString, Computed: true},
						"updated_at":              {Type: schema.TypeString, Computed: true},
						"created_by":              {Type: schema.TypeString, Computed: true},
						"download_count":          {Type: schema.TypeInt, Computed: true},
					},
				},
			},
		},
	}
}

func dataSourceLiteLLMSkillsRead(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	enabledOnly := d.Get("enabled_only").(bool)

	endpoint := endpointSkills
	if enabledOnly {
		endpoint = fmt.Sprintf("%s?enabled_only=true", endpointSkills)
	}

	resp, err := MakeRequest(client, "GET", endpoint, nil)
	if err != nil {
		return fmt.Errorf("failed to list skills: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "listing skills"); err != nil {
		return err
	}

	var listResp skillListResponse
	if err := json.NewDecoder(resp.Body).Decode(&listResp); err != nil {
		return fmt.Errorf("error decoding skills list response: %w", err)
	}

	ids := make([]string, 0, len(listResp.Plugins))
	skills := make([]map[string]interface{}, 0, len(listResp.Plugins))
	for i := range listResp.Plugins {
		entry := &listResp.Plugins[i]
		ids = append(ids, entry.Name)
		skills = append(skills, map[string]interface{}{
			"plugin_id":               entry.ID,
			"name":                    entry.Name,
			"version":                 entry.Version,
			"description":             entry.Description,
			"source":                  entry.Source,
			"author":                  flattenSkillAuthor(entry.Author),
			"homepage":                entry.Homepage,
			"keywords":                entry.Keywords,
			"category":                entry.Category,
			"domain":                  entry.Domain,
			"namespace":               entry.Namespace,
			"installation_preference": entry.InstallationPreference,
			"enabled":                 entry.Enabled,
			"created_at":              entry.CreatedAt,
			"updated_at":              entry.UpdatedAt,
			"created_by":              entry.CreatedBy,
			"download_count":          entry.DownloadCount,
		})
	}

	d.SetId("litellm-skills-" + strconv.FormatBool(enabledOnly))
	if err := d.Set("ids", ids); err != nil {
		return err
	}
	if err := d.Set("skills", skills); err != nil {
		return err
	}

	return nil
}
