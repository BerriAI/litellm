package litellm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"regexp"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

const (
	endpointSkills       = "/claude-code/plugins"
	endpointSkillByName  = "/claude-code/plugins/%s"
	endpointSkillEnable  = "/claude-code/plugins/%s/enable"
	endpointSkillDisable = "/claude-code/plugins/%s/disable"
)

var skillNameRegex = regexp.MustCompile(`^[a-z0-9-]+$`)

type skillAuthor struct {
	Name  string `json:"name"`
	Email string `json:"email,omitempty"`
}

func (a *skillAuthor) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		return nil
	}
	var rawString string
	if err := json.Unmarshal(data, &rawString); err == nil {
		a.Name = rawString
		a.Email = ""
		return nil
	}
	type authorAlias skillAuthor
	var decoded authorAlias
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	*a = skillAuthor(decoded)
	return nil
}

type skillResponse struct {
	ID                     string            `json:"id"`
	Name                   string            `json:"name"`
	Version                string            `json:"version"`
	Description            string            `json:"description"`
	Source                 map[string]string `json:"source"`
	Author                 *skillAuthor      `json:"author"`
	Homepage               string            `json:"homepage"`
	Keywords               []string          `json:"keywords"`
	Category               string            `json:"category"`
	Domain                 string            `json:"domain"`
	Namespace              string            `json:"namespace"`
	InstallationPreference string            `json:"installation_preference"`
	Enabled                bool              `json:"enabled"`
	CreatedAt              string            `json:"created_at"`
	UpdatedAt              string            `json:"updated_at"`
	CreatedBy              string            `json:"created_by"`
	DownloadCount          int               `json:"download_count"`
}

func skillAuthorSchema() *schema.Resource {
	return &schema.Resource{
		Schema: map[string]*schema.Schema{
			"name": {
				Type:        schema.TypeString,
				Required:    true,
				Description: "Author name.",
			},
			"email": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Author email address.",
			},
		},
	}
}

func skillAuthorComputedSchema() *schema.Resource {
	return &schema.Resource{
		Schema: map[string]*schema.Schema{
			"name": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Author name.",
			},
			"email": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Author email address.",
			},
		},
	}
}

func resourceLiteLLMSkill() *schema.Resource {
	return &schema.Resource{
		Create: resourceLiteLLMSkillCreate,
		Read:   resourceLiteLLMSkillRead,
		Update: resourceLiteLLMSkillUpdate,
		Delete: resourceLiteLLMSkillDelete,

		CustomizeDiff: customizeSkillDiff,

		Importer: &schema.ResourceImporter{StateContext: schema.ImportStatePassthroughContext},

		Schema: map[string]*schema.Schema{
			"name": {
				Type:         schema.TypeString,
				Required:     true,
				ForceNew:     true,
				ValidateFunc: validation.StringMatch(skillNameRegex, "must be kebab-case (lowercase letters, numbers, and hyphens)"),
				Description:  "Unique kebab-case name of the skill. Also used as the resource ID.",
			},
			"source": {
				Type:        schema.TypeMap,
				Required:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "Skill source specification (for example, source='github' and repo='org/repo', or source='url' and url='https://...').",
			},
			"version": {
				Type:        schema.TypeString,
				Optional:    true,
				Computed:    true,
				Description: "Semantic version of the skill. Omit to default to 1.0.0 on create and auto-bump patch on update.",
			},
			"description": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Description of the skill.",
			},
			"author": {
				Type:        schema.TypeList,
				Optional:    true,
				MaxItems:    1,
				Elem:        skillAuthorSchema(),
				Description: "Author metadata for the skill.",
			},
			"homepage": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Homepage or documentation URL for the skill.",
			},
			"keywords": {
				Type:        schema.TypeList,
				Optional:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "Search keywords for the skill.",
			},
			"category": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Category for organizing the skill.",
			},
			"domain": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Domain classification for the skill.",
			},
			"namespace": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Namespace scoping the skill.",
			},
			"installation_preference": {
				Type:         schema.TypeString,
				Optional:     true,
				ValidateFunc: validation.StringInSlice([]string{"available", "auto_install", "required"}, false),
				Description:  "How clients should install the skill: available, auto_install, or required.",
			},
			"enabled": {
				Type:        schema.TypeBool,
				Optional:    true,
				Default:     true,
				Description: "Whether the skill is enabled in the marketplace.",
			},
			"plugin_id": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Server-assigned unique ID of the skill.",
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

func buildSkillPayload(d *schema.ResourceData, includeName bool, includeVersion bool) map[string]interface{} {
	payload := make(map[string]interface{})

	if includeName {
		payload["name"] = d.Get("name").(string)
	}

	rawSource := d.Get("source").(map[string]interface{})
	source := make(map[string]string, len(rawSource))
	for k, v := range rawSource {
		source[k] = v.(string)
	}
	payload["source"] = source

	if includeVersion {
		if v, ok := d.GetOk("version"); ok {
			payload["version"] = v.(string)
		}
	}

	for _, key := range []string{"description", "homepage", "category", "domain", "namespace", "installation_preference"} {
		if v, ok := d.GetOk(key); ok {
			payload[key] = v.(string)
		}
	}

	if v, ok := d.GetOk("author"); ok {
		authorList := v.([]interface{})
		if len(authorList) > 0 {
			if rawAuthor, ok := authorList[0].(map[string]interface{}); ok {
				author := map[string]string{
					"name": rawAuthor["name"].(string),
				}
				if email, ok := rawAuthor["email"].(string); ok && email != "" {
					author["email"] = email
				}
				payload["author"] = author
			}
		}
	}

	if v, ok := d.GetOk("keywords"); ok {
		rawKeywords := v.([]interface{})
		keywords := make([]string, 0, len(rawKeywords))
		for _, kw := range rawKeywords {
			keywords = append(keywords, kw.(string))
		}
		payload["keywords"] = keywords
	}

	return payload
}

func customizeSkillDiff(_ context.Context, d *schema.ResourceDiff, _ interface{}) error {
	if d.Id() == "" {
		return nil
	}
	if !d.HasChanges("source", "description", "author", "homepage", "keywords", "category", "domain", "namespace", "installation_preference") {
		return nil
	}
	rawConfig := d.GetRawConfig()
	if !rawConfig.IsNull() && rawConfig.IsKnown() && rawConfig.Type().IsObjectType() && rawConfig.Type().HasAttribute("version") {
		if rawConfig.GetAttr("version").IsNull() {
			return d.SetNewComputed("version")
		}
	}
	return nil
}

func shouldSendSkillVersionOnUpdate(d *schema.ResourceData) bool {
	rawConfig := d.GetRawConfig()
	if !rawConfig.IsNull() && rawConfig.IsKnown() && rawConfig.Type().IsObjectType() && rawConfig.Type().HasAttribute("version") {
		return !rawConfig.GetAttr("version").IsNull()
	}
	return d.HasChange("version")
}

func flattenSkillAuthor(author *skillAuthor) []interface{} {
	if author == nil || (author.Name == "" && author.Email == "") {
		return []interface{}{}
	}
	return []interface{}{
		map[string]interface{}{
			"name":  author.Name,
			"email": author.Email,
		},
	}
}

func setSkillEnabled(client *Client, name string, enabled bool) error {
	endpoint := fmt.Sprintf(endpointSkillDisable, url.PathEscape(name))
	action := "disabling skill"
	if enabled {
		endpoint = fmt.Sprintf(endpointSkillEnable, url.PathEscape(name))
		action = "enabling skill"
	}

	resp, err := MakeRequest(client, "POST", endpoint, nil)
	if err != nil {
		return fmt.Errorf("failed %s: %w", action, err)
	}
	defer resp.Body.Close()

	return handleResponse(resp, action)
}

func fetchSkill(client *Client, name string) (*skillResponse, bool, error) {
	endpoint := fmt.Sprintf(endpointSkillByName, url.PathEscape(name))
	resp, err := MakeRequest(client, "GET", endpoint, nil)
	if err != nil {
		return nil, false, err
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		return nil, true, nil
	}
	if err := handleResponse(resp, "reading skill"); err != nil {
		return nil, false, err
	}

	var skill skillResponse
	if err := json.NewDecoder(resp.Body).Decode(&skill); err != nil {
		return nil, false, fmt.Errorf("error decoding skill response: %w", err)
	}
	return &skill, false, nil
}

func setSkillResourceState(d *schema.ResourceData, skill *skillResponse) error {
	if err := d.Set("name", skill.Name); err != nil {
		return err
	}
	if err := d.Set("plugin_id", skill.ID); err != nil {
		return err
	}
	if err := d.Set("version", skill.Version); err != nil {
		return err
	}
	if err := d.Set("description", skill.Description); err != nil {
		return err
	}
	if err := d.Set("source", skill.Source); err != nil {
		return err
	}
	if err := d.Set("author", flattenSkillAuthor(skill.Author)); err != nil {
		return err
	}
	if err := d.Set("homepage", skill.Homepage); err != nil {
		return err
	}
	if err := d.Set("keywords", skill.Keywords); err != nil {
		return err
	}
	if err := d.Set("category", skill.Category); err != nil {
		return err
	}
	if err := d.Set("domain", skill.Domain); err != nil {
		return err
	}
	if err := d.Set("namespace", skill.Namespace); err != nil {
		return err
	}
	if err := d.Set("installation_preference", skill.InstallationPreference); err != nil {
		return err
	}
	if err := d.Set("enabled", skill.Enabled); err != nil {
		return err
	}
	if err := d.Set("created_at", skill.CreatedAt); err != nil {
		return err
	}
	if err := d.Set("updated_at", skill.UpdatedAt); err != nil {
		return err
	}
	if err := d.Set("created_by", skill.CreatedBy); err != nil {
		return err
	}
	return nil
}

func resourceLiteLLMSkillCreate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	name := d.Get("name").(string)
	payload := buildSkillPayload(d, true, true)

	resp, err := MakeRequest(client, "POST", endpointSkills, payload)
	if err != nil {
		return fmt.Errorf("failed to create skill: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "creating skill"); err != nil {
		return err
	}

	d.SetId(name)

	if !d.Get("enabled").(bool) {
		if err := setSkillEnabled(client, name, false); err != nil {
			return err
		}
	}

	return resourceLiteLLMSkillRead(d, m)
}

func resourceLiteLLMSkillRead(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	name := d.Id()

	skill, gone, err := fetchSkill(client, name)
	if err != nil {
		return fmt.Errorf("failed to read skill: %w", err)
	}
	if gone {
		d.SetId("")
		return nil
	}

	return setSkillResourceState(d, skill)
}

func resourceLiteLLMSkillUpdate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	name := d.Id()

	if d.HasChanges("source", "version", "description", "author", "homepage", "keywords", "category", "domain", "namespace", "installation_preference") {
		payload := buildSkillPayload(d, false, shouldSendSkillVersionOnUpdate(d))
		endpoint := fmt.Sprintf(endpointSkillByName, url.PathEscape(name))

		resp, err := MakeRequest(client, "PUT", endpoint, payload)
		if err != nil {
			return fmt.Errorf("failed to update skill: %w", err)
		}
		defer resp.Body.Close()

		if err := handleResponse(resp, "updating skill"); err != nil {
			return err
		}
	}

	if d.HasChange("enabled") {
		if err := setSkillEnabled(client, name, d.Get("enabled").(bool)); err != nil {
			return err
		}
	}

	return resourceLiteLLMSkillRead(d, m)
}

func resourceLiteLLMSkillDelete(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	name := d.Id()

	endpoint := fmt.Sprintf(endpointSkillByName, url.PathEscape(name))
	resp, err := MakeRequest(client, "DELETE", endpoint, nil)
	if err != nil {
		return fmt.Errorf("failed to delete skill: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		d.SetId("")
		return nil
	}

	if err := handleResponse(resp, "deleting skill"); err != nil {
		return err
	}

	d.SetId("")
	return nil
}
