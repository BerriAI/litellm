package litellm

import (
	"bytes"
	"encoding/json"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

type mcpOAuthIdentityBinding struct {
	Mode                 string   `json:"mode"`
	Issuer               string   `json:"issuer"`
	JWKSURL              string   `json:"jwks_url,omitempty"`
	Audiences            []string `json:"audiences"`
	PrincipalClaim       string   `json:"principal_claim"`
	CallerField          string   `json:"caller_field"`
	RequireEmailVerified bool     `json:"require_email_verified"`
}

type optionalMCPOAuthIdentityBinding struct {
	Present bool
	Value   *mcpOAuthIdentityBinding
}

func (o *optionalMCPOAuthIdentityBinding) UnmarshalJSON(data []byte) error {
	o.Present = true
	if bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		o.Value = nil
		return nil
	}
	var binding mcpOAuthIdentityBinding
	if err := json.Unmarshal(data, &binding); err != nil {
		return err
	}
	o.Value = &binding
	return nil
}

func mcpOAuthIdentityBindingSchema(computed bool) *schema.Schema {
	fields := map[string]*schema.Schema{
		"mode":                   {Type: schema.TypeString, Optional: true, Default: "disabled", ValidateFunc: validation.StringInSlice([]string{"disabled", "audit", "enforce"}, false)},
		"issuer":                 {Type: schema.TypeString, Required: true, ValidateFunc: validation.StringIsNotEmpty},
		"jwks_url":               {Type: schema.TypeString, Optional: true},
		"audiences":              {Type: schema.TypeList, Required: true, MinItems: 1, Elem: &schema.Schema{Type: schema.TypeString}},
		"principal_claim":        {Type: schema.TypeString, Optional: true, Default: "email"},
		"caller_field":           {Type: schema.TypeString, Optional: true, Default: "user_email", ValidateFunc: validation.StringInSlice([]string{"user_email", "user_id"}, false)},
		"require_email_verified": {Type: schema.TypeBool, Optional: true, Default: true},
	}
	if computed {
		for name, field := range fields {
			fields[name] = &schema.Schema{Type: field.Type, Elem: field.Elem, Computed: true}
		}
	}
	result := &schema.Schema{Type: schema.TypeList, Optional: !computed, Computed: true, Elem: &schema.Resource{Schema: fields}}
	if !computed {
		result.ConfigMode = schema.SchemaConfigModeAttr
		result.MaxItems = 1
	}
	return result
}

func mcpOAuthIdentityBindingFromState(d *schema.ResourceData) *mcpOAuthIdentityBinding {
	blocks := d.Get("oauth_identity_binding").([]interface{})
	if len(blocks) == 0 || blocks[0] == nil {
		return nil
	}
	block := blocks[0].(map[string]interface{})
	return &mcpOAuthIdentityBinding{
		Mode: block["mode"].(string), Issuer: block["issuer"].(string), JWKSURL: block["jwks_url"].(string),
		Audiences:      expandStringList(block["audiences"].([]interface{})),
		PrincipalClaim: block["principal_claim"].(string), CallerField: block["caller_field"].(string),
		RequireEmailVerified: block["require_email_verified"].(bool),
	}
}

func (b *mcpOAuthIdentityBinding) state() []map[string]interface{} {
	if b == nil {
		return nil
	}
	return []map[string]interface{}{{
		"mode": b.Mode, "issuer": b.Issuer, "jwks_url": b.JWKSURL, "audiences": b.Audiences,
		"principal_claim": b.PrincipalClaim, "caller_field": b.CallerField, "require_email_verified": b.RequireEmailVerified,
	}}
}
