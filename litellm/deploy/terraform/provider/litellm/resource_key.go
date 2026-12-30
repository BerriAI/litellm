package litellm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/netip"
	"slices"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/terraform-plugin-sdk/v2/diag"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

func resourceKey() *schema.Resource {
	r := &schema.Resource{
		CreateContext: resourceKeyCreate,
		ReadContext:   resourceKeyRead,
		UpdateContext: resourceKeyUpdate,
		DeleteContext: resourceKeyDelete,
		CustomizeDiff: validateLoggingCallbackDiff,
		Importer: &schema.ResourceImporter{
			StateContext: schema.ImportStatePassthroughContext,
		},
		SchemaVersion: 1,
		Schema: map[string]*schema.Schema{
			"key": {
				Type:      schema.TypeString,
				Optional:  true,
				WriteOnly: true,
				Sensitive: true,
			},
			"token_id": {
				Type:     schema.TypeString,
				Computed: true,
			},
			"key_type": {
				Type:         schema.TypeString,
				Optional:     true,
				Computed:     true,
				ForceNew:     true,
				ValidateFunc: validation.StringInSlice([]string{"llm_api", "management", "read_only", "default"}, false),
				Description:  "Type of key that determines its default allowed routes. Changing it creates a new key",
			},
			"models": {
				Type:     schema.TypeList,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"max_budget": {
				Type:     schema.TypeFloat,
				Optional: true,
				Computed: true,
			},
			"user_id": {
				Type:     schema.TypeString,
				Optional: true,
			},
			"team_id": {
				Type:     schema.TypeString,
				Optional: true,
			},
			"max_parallel_requests": {
				Type:     schema.TypeInt,
				Optional: true,
				Computed: true,
			},
			"metadata": {
				Type:     schema.TypeMap,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"mcp_tool_search_ranking":         mcpToolSearchRankingSchema(),
			"mcp_tool_search_embedding_model": mcpToolSearchEmbeddingModelSchema(),
			"mcp_servers": {
				Type:             schema.TypeList,
				Optional:         true,
				Elem:             &schema.Schema{Type: schema.TypeString},
				DiffSuppressFunc: suppressUnconfiguredMCPServers,
				Description:      "List of MCP server IDs this key is allowed to access (stored under object_permission.mcp_servers). Omit to keep the current list on update, or set to [] to clear it.",
			},
			"mcp_auth_profiles": {
				Type:             schema.TypeMap,
				Optional:         true,
				ForceNew:         true,
				Elem:             &schema.Schema{Type: schema.TypeString},
				RequiredWith:     []string{"mcp_servers"},
				DiffSuppressFunc: suppressUnconfiguredMCPAuthProfiles,
				Description: "Map of MCP server ID to named authentication account ID (stored under object_permission.mcp_auth_profiles). " +
					"Every server ID in this map must also be listed in mcp_servers. Requires a proxy admin key. " +
					"Omit to preserve grants configured outside Terraform; changing an explicit value forces a new key because the proxy only accepts mcp_auth_profiles on key creation.",
			},
			"lens_enabled": {
				Type: schema.TypeString, Optional: true, Computed: true,
				ValidateFunc: validation.StringInSlice([]string{"true", "false", "inherit"}, false),
				Description:  "Lens collection override for this key. Set to true, false, or inherit.",
			},
			loggingCallbackAttr: loggingCallbackSchema(),
			"server_metadata": {
				Type:        schema.TypeMap,
				Computed:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "Read-only metadata stored by the proxy, including entries not declared in metadata. Non-string values are JSON encoded. Entries exposed as separate attributes and callback credential values are omitted.",
			},
			"tpm_limit": {
				Type:     schema.TypeInt,
				Optional: true,
				Computed: true,
			},
			"rpm_limit": {
				Type:     schema.TypeInt,
				Optional: true,
				Computed: true,
			},
			"budget_duration": {
				Type:     schema.TypeString,
				Optional: true,
			},
			"allowed_cache_controls": {
				Type:     schema.TypeList,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"soft_budget": {
				Type:     schema.TypeFloat,
				Optional: true,
				Computed: true,
			},
			"key_alias": {
				Type:     schema.TypeString,
				Optional: true,
			},
			"duration": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "How long the key stays valid, e.g. \"30d\" or \"12h\". Changing it resets the expiry to the time of the update plus the new duration; removing it leaves the current expiry in place",
			},
			"aliases": {
				Type:     schema.TypeMap,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"config": {
				Type:     schema.TypeMap,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"permissions": {
				Type:     schema.TypeMap,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"model_max_budget": {
				Type:             schema.TypeString,
				Optional:         true,
				ValidateFunc:     validateKeyModelMaxBudget,
				DiffSuppressFunc: budgetSuppressEquivalentJSON,
				Description:      "JSON string of per-model budget config (e.g. '{\"gpt-4o-mini\": {\"budget_limit\": 50, \"time_period\": \"30d\"}}')",
			},
			"model_rpm_limit": {
				Type:     schema.TypeMap,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeInt, Computed: true},
			},
			"model_tpm_limit": {
				Type:     schema.TypeMap,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeInt, Computed: true},
			},
			"guardrails": {
				Type:     schema.TypeList,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"blocked": {
				Type:     schema.TypeBool,
				Optional: true,
			},
			"tags": {
				Type:     schema.TypeList,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"spend": {
				Type:     schema.TypeFloat,
				Computed: true,
			},
			"budget_id": {
				Type:     schema.TypeString,
				Optional: true,
			},
			"enforced_params": {
				Type:     schema.TypeList,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"allowed_routes": {
				Type:             schema.TypeList,
				Optional:         true,
				Elem:             &schema.Schema{Type: schema.TypeString},
				DiffSuppressFunc: suppressUnconfiguredAllowedRoutes,
			},
			"allowed_ips": {
				Type:     schema.TypeList,
				Optional: true,
				Elem: &schema.Schema{
					Type:         schema.TypeString,
					ValidateFunc: validateAllowedIPEntry,
				},
				DiffSuppressFunc: suppressUnconfiguredAllowedIPs,
				Description:      "Client IPv4 or IPv6 addresses and CIDR ranges allowed to use this key. Omit to keep the current list on update, or set to [] to clear it (proxy admin only).",
			},
			"allowed_passthrough_routes": {
				Type:     schema.TypeList,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"rpm_limit_type": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "One of 'guaranteed_throughput', 'best_effort_throughput' or 'dynamic'",
			},
			"tpm_limit_type": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "One of 'guaranteed_throughput', 'best_effort_throughput' or 'dynamic'",
			},
			"prompts": {
				Type:     schema.TypeList,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
			"organization_id": {
				Type:     schema.TypeString,
				Optional: true,
			},
			"project_id": {
				Type:     schema.TypeString,
				Optional: true,
				ForceNew: true,
			},
		},
	}
	r.StateUpgraders = []schema.StateUpgrader{{
		Version: 0,
		Type:    resourceKeyV0Type(r.Schema),
		Upgrade: resourceKeyStateUpgradeV0,
	}}
	return r
}

// Schema version 0 typed model_max_budget as map(number), which the proxy
// rejects; version 1 stores the per-model BudgetConfig objects as a JSON string.
func resourceKeyV0Type(current map[string]*schema.Schema) cty.Type {
	v0 := make(map[string]*schema.Schema, len(current))
	for k, v := range current {
		v0[k] = v
	}
	v0["model_max_budget"] = &schema.Schema{
		Type:     schema.TypeMap,
		Optional: true,
		Elem:     &schema.Schema{Type: schema.TypeFloat},
	}
	delete(v0, "lens_enabled")
	delete(v0, "mcp_tool_search_ranking")
	delete(v0, "mcp_tool_search_embedding_model")
	delete(v0, "allowed_ips")
	return (&schema.Resource{Schema: v0}).CoreConfigSchema().ImpliedType()
}

func resourceKeyStateUpgradeV0(_ context.Context, rawState map[string]interface{}, _ interface{}) (map[string]interface{}, error) {
	delete(rawState, "model_max_budget")
	return rawState, nil
}

var keyModelBudgetFields = map[string]bool{
	"budget_limit":    true,
	"max_budget":      true,
	"time_period":     true,
	"budget_duration": true,
	"tpm_limit":       true,
	"rpm_limit":       true,
}

func validateAllowedIPEntry(v interface{}, k string) ([]string, []error) {
	raw, ok := v.(string)
	if !ok || raw == "" {
		return nil, []error{fmt.Errorf("%q must be a non-empty IP address or CIDR range", k)}
	}
	if _, err := netip.ParseAddr(raw); err == nil {
		return nil, nil
	}
	if _, err := netip.ParsePrefix(raw); err == nil {
		return nil, nil
	}
	return nil, []error{fmt.Errorf("%q must be a valid IPv4/IPv6 address or CIDR range, got %q", k, raw)}
}

func validateKeyModelMaxBudget(v interface{}, k string) ([]string, []error) {
	var parsed map[string]json.RawMessage
	if err := json.Unmarshal([]byte(v.(string)), &parsed); err != nil || parsed == nil {
		return nil, []error{fmt.Errorf("%q must be a JSON object keyed by model name, got %s", k, v)}
	}
	for model, cfg := range parsed {
		var budget map[string]json.RawMessage
		if err := json.Unmarshal(cfg, &budget); err != nil || len(budget) == 0 {
			return nil, []error{fmt.Errorf("%q[%q] must be a budget object such as {\"budget_limit\": 50, \"time_period\": \"30d\"}, got %s", k, model, cfg)}
		}
		for field := range budget {
			if !keyModelBudgetFields[field] {
				return nil, []error{fmt.Errorf("%q[%q] has unknown budget field %q; supported fields are budget_limit, max_budget, time_period, budget_duration, tpm_limit, rpm_limit", k, model, field)}
			}
		}
	}
	return nil, nil
}

func parseKeyModelMaxBudget(raw string) map[string]interface{} {
	var parsed map[string]interface{}
	if err := json.Unmarshal([]byte(raw), &parsed); err != nil || parsed == nil {
		return map[string]interface{}{}
	}
	return parsed
}

func keyModelMaxBudgetJSON(modelMaxBudget map[string]interface{}) string {
	if len(modelMaxBudget) == 0 {
		return ""
	}
	encoded, err := json.Marshal(modelMaxBudget)
	if err != nil {
		return ""
	}
	return string(encoded)
}

func keyObjectPermission(d *schema.ResourceData, update bool) map[string]interface{} {
	permission := mcpToolSearchPermission(d, update)
	ensure := func() {
		if permission == nil {
			permission = map[string]interface{}{}
		}
	}
	if update {
		mcpServersConfigured, hasMCPServersRaw := attrConfigured(d, "mcp_servers")
		if d.HasChange("mcp_servers") && (!hasMCPServersRaw || mcpServersConfigured) {
			ensure()
			permission["mcp_servers"] = expandStringList(d.Get("mcp_servers").([]interface{}))
		}
	} else {
		mcpServersConfigured, hasMCPServersRaw := attrConfigured(d, "mcp_servers")
		if mcpServersConfigured {
			ensure()
			permission["mcp_servers"] = expandStringList(d.Get("mcp_servers").([]interface{}))
		} else if !hasMCPServersRaw {
			if raw, ok := d.GetOk("mcp_servers"); ok {
				ensure()
				permission["mcp_servers"] = expandStringList(raw.([]interface{}))
			}
		}
		if raw, ok := d.GetOk("mcp_auth_profiles"); ok {
			profiles := map[string]string{}
			for k, v := range raw.(map[string]interface{}) {
				profiles[k] = v.(string)
			}
			ensure()
			permission["mcp_auth_profiles"] = profiles
		}
	}
	return permission
}

func readKeyMCPObjectPermission(d *schema.ResourceData, permission map[string]interface{}) error {
	servers := []string{}
	if raw, ok := permission["mcp_servers"].([]interface{}); ok {
		servers = expandStringList(raw)
	}
	if err := d.Set("mcp_servers", servers); err != nil {
		return err
	}
	if profiles, ok := permission["mcp_auth_profiles"].(map[string]interface{}); ok {
		if err := d.Set("mcp_auth_profiles", profiles); err != nil {
			return err
		}
	}
	return nil
}

func resourceKeyCreate(ctx context.Context, d *schema.ResourceData, m interface{}) diag.Diagnostics {
	c := m.(*Client)

	key := &Key{}
	mapResourceDataToKey(d, key)
	key.ObjectPermission = keyObjectPermission(d, false)
	if lens := lensEnabledValue(d.Get("lens_enabled").(string)); lens != nil {
		key.Metadata = mergeKeyMetadata(key.Metadata, nil, nil)
		key.Metadata["lens_enabled"] = *lens
	}
	if len(d.Get(loggingCallbackAttr).([]interface{})) != 0 {
		key.Metadata = mergeKeyMetadata(key.Metadata, nil, nil)
		if err := writeLoggingCallbackMetadata(d, key.Metadata); err != nil {
			return diag.FromErr(err)
		}
	}
	// A config-supplied key value becomes the key itself; when absent the
	// proxy generates one. Write-only attributes are invisible to d.Get in
	// real Terraform runs, so read the raw config first.
	if raw, err := d.GetRawConfigAt(cty.GetAttrPath("key")); err == nil && !raw.IsNull() && raw.Type() == cty.String && raw.AsString() != "" {
		key.Key = raw.AsString()
	} else if v := d.Get("key").(string); v != "" {
		key.Key = v
	}
	proxyMintedKey := key.Key == ""

	createdKey, err := c.CreateKey(key)
	if err != nil {
		return diag.FromErr(fmt.Errorf("error creating key: %s", err))
	}

	// /key/generate replaces a declared allowed_routes with the key_type
	// preset, while /key/update stores the list verbatim. Re-assert the
	// declared routes right after create so the first apply already leaves
	// the key with the routes the config asks for (a replacement forced by
	// any ForceNew attribute would otherwise hand out the preset until a
	// second apply).
	if keyTypePresetsRoutes(key.KeyType) && len(key.AllowedRoutes) > 0 &&
		!slices.Equal(createdKey.AllowedRoutes, key.AllowedRoutes) {
		// Echo the values the generate just stored for the two fields
		// /key/update requires non-null; empty objects would clear
		// configured or server-defaulted restrictions.
		storedOrConfigured := func(stored, configured map[string]interface{}) map[string]interface{} {
			if stored != nil {
				return stored
			}
			return configured
		}
		if _, err := c.RestoreKeyRoutes(createdKey.TokenID, key.AllowedRoutes,
			storedOrConfigured(createdKey.Permissions, key.Permissions),
			storedOrConfigured(createdKey.ModelMaxBudget, key.ModelMaxBudget)); err != nil {
			// For a proxy-minted key nothing is in state yet, so returning
			// without cleanup would orphan an active key terraform cannot see
			// or delete, and a retried apply would mint another one. Delete it
			// so the retry starts clean; a config-supplied key may predate
			// this apply, so it is never deleted here. Name the hash either
			// way so an operator can finish by hand if cleanup fails.
			if proxyMintedKey {
				if delErr := c.DeleteKey(createdKey.TokenID); delErr != nil {
					return diag.FromErr(fmt.Errorf("error restoring allowed_routes over the key_type preset: %s; cleanup failed too, key %s must be deleted manually: %s", err, createdKey.TokenID, delErr))
				}
				return diag.FromErr(fmt.Errorf("error restoring allowed_routes over the key_type preset (created key deleted, retry the apply): %s", err))
			}
			return diag.FromErr(fmt.Errorf("error restoring allowed_routes over the key_type preset on config-supplied key %s; the key was left in place: %s", createdKey.TokenID, err))
		}
	}

	d.SetId(createdKey.TokenID)
	// Set the write-only key value so it's available during this apply
	// but will not be persisted to state.
	d.Set("key", createdKey.Key)
	return resourceKeyRead(ctx, d, m)
}

func resourceKeyRead(ctx context.Context, d *schema.ResourceData, m interface{}) diag.Diagnostics {
	c := m.(*Client)

	key, err := c.GetKey(d.Id())
	if err != nil {
		return diag.FromErr(fmt.Errorf("error reading key: %s", err))
	}

	if key == nil {
		log.Printf("[WARN] Key %s not found, removing from state", d.Id())
		d.SetId("")
		return nil
	}

	d.Set("server_metadata", serverKeyMetadata(key.Metadata))
	if err := readMCPToolSearchPermission(d, key.ObjectPermission); err != nil {
		return diag.FromErr(err)
	}
	if err := readKeyMCPObjectPermission(d, key.ObjectPermission); err != nil {
		return diag.FromErr(err)
	}
	lensEnabled := "inherit"
	if enabled, ok := key.Metadata["lens_enabled"].(bool); ok {
		lensEnabled = "false"
		if enabled {
			lensEnabled = "true"
		}
	}
	if err := d.Set("lens_enabled", lensEnabled); err != nil {
		return diag.FromErr(err)
	}
	if err := readLoggingCallbacks(d, key.Metadata); err != nil {
		return diag.FromErr(err)
	}
	key.Metadata = declaredKeyMetadata(key.Metadata, d.Get("metadata").(map[string]interface{}))
	mapKeyToResourceData(d, key)
	return nil
}

func resourceKeyUpdate(ctx context.Context, d *schema.ResourceData, m interface{}) diag.Diagnostics {
	c := m.(*Client)

	key := &Key{Key: d.Id()}
	mapResourceDataToKey(d, key)
	key.ObjectPermission = keyObjectPermission(d, true)
	key.UpdateLensEnabled = d.HasChange("lens_enabled")
	key.LensEnabled = lensEnabledValue(d.Get("lens_enabled").(string))
	allowedIPsConfigured, hasAllowedIPsRaw := attrConfigured(d, "allowed_ips")
	key.UpdateAllowedIPs = d.HasChange("allowed_ips") && (!hasAllowedIPsRaw || allowedIPsConfigured)
	if allowedRoutesNotConfigured(d) {
		key.AllowedRoutes = nil
	}
	if !d.HasChange("duration") {
		key.Duration = ""
	}
	key.ModelRPMLimit = changedMap(d, "model_rpm_limit")
	key.ModelTPMLimit = changedMap(d, "model_tpm_limit")

	metadata, err := plannedKeyMetadata(c, d)
	if err != nil {
		return failedKeyUpdate(ctx, d, m, err)
	}
	key.Metadata = metadata

	if _, err := c.UpdateKey(key); err != nil {
		return failedKeyUpdate(ctx, d, m, err)
	}

	return resourceKeyRead(ctx, d, m)
}

func lensEnabledValue(mode string) *bool {
	if mode != "true" && mode != "false" {
		return nil
	}
	enabled := mode == "true"
	return &enabled
}

// Deleting a team cascade-deletes its keys, so an apply that moves a key onto a
// replacement team can find the key already gone, and recreating it is the only
// way forward. Confirming it is really gone keeps an unrelated 404 (a rejected
// project_id, say) a hard failure rather than silently orphaning a live key.
func failedKeyUpdate(ctx context.Context, d *schema.ResourceData, m interface{}, err error) diag.Diagnostics {
	c := m.(*Client)
	if d.HasChange("team_id") && keyIsGone(c, d.Id(), err) {
		log.Printf("[WARN] Key %q no longer exists, most likely cascade-deleted with its previous team; recreating it under the new team_id", d.Id())
		return resourceKeyCreate(ctx, d, m)
	}
	d.Partial(true)
	return diag.FromErr(fmt.Errorf("error updating key: %s", err))
}

func keyIsGone(c *Client, keyID string, err error) bool {
	if errors.Is(err, errKeyGone) {
		return true
	}
	if !isNotFound(err) {
		return false
	}
	key, getErr := c.GetKey(keyID)
	return getErr == nil && key == nil
}

func changedMap(d *schema.ResourceData, name string) map[string]interface{} {
	if !d.HasChange(name) {
		return nil
	}
	return d.Get(name).(map[string]interface{})
}

// allowedRoutesNotConfigured reports whether the raw configuration leaves
// allowed_routes unset. d.Get cannot answer this: it merges state into
// unconfigured attributes, so once a refresh has materialized the server's
// routes into state (or left a stale copy behind with -refresh=false), the
// configured and unconfigured cases read identically.
func allowedRoutesNotConfigured(d *schema.ResourceData) bool {
	raw, diags := d.GetRawConfigAt(cty.GetAttrPath("allowed_routes"))
	return !diags.HasError() && raw.IsNull()
}

// keyTypePresetsRoutes reports whether the proxy derives allowed_routes from
// this key_type at create time, overwriting whatever the request declared.
// "default" (and an unset type) preset nothing.
func keyTypePresetsRoutes(keyType string) bool {
	switch keyType {
	case "llm_api", "management", "read_only":
		return true
	}
	return false
}

// Reads copy the server's routes into state so drift on them stays visible,
// and /key/update keeps the stored routes whenever allowed_routes is absent
// from the payload. Suppressing the diff for a config that never declares the
// attribute therefore matches the wire behavior: without suppression the plan
// would show a perpetual removal diff against server-derived routes (the
// presets a key_type implies, or routes granted directly on the proxy) that
// no apply can ever clear. When the raw config is unavailable (helpers that
// diff without one), only a whole-list removal shape is suppressed so a
// config that shrinks the list still diffs.
func suppressUnconfiguredAllowedRoutes(k, old, new string, d *schema.ResourceData) bool {
	if new != "" && new != "0" {
		return false
	}
	raw, diags := d.GetRawConfigAt(cty.GetAttrPath("allowed_routes"))
	if !diags.HasError() {
		return raw.IsNull()
	}
	return true
}

func suppressUnconfiguredListAttr(attr, new string, d *schema.ResourceData) bool {
	if new != "" && new != "0" {
		return false
	}
	configured, hasRaw := attrConfigured(d, attr)
	return hasRaw && !configured
}

func suppressUnconfiguredAllowedIPs(k, old, new string, d *schema.ResourceData) bool {
	return suppressUnconfiguredListAttr("allowed_ips", new, d)
}

func suppressUnconfiguredMCPServers(k, old, new string, d *schema.ResourceData) bool {
	return suppressUnconfiguredListAttr("mcp_servers", new, d)
}

func suppressUnconfiguredMCPAuthProfiles(k, old, new string, d *schema.ResourceData) bool {
	return suppressUnconfiguredListAttr("mcp_auth_profiles", new, d)
}

var errKeyGone = errors.New("no longer exists")

func plannedKeyMetadata(c *Client, d *schema.ResourceData) (map[string]interface{}, error) {
	metadataChanged := d.HasChange("metadata")
	callbacksChanged := d.HasChange(loggingCallbackAttr)
	if !metadataChanged && !callbacksChanged {
		return nil, nil
	}
	current, err := c.GetKey(d.Id())
	if err != nil {
		return nil, err
	}
	if current == nil {
		return nil, fmt.Errorf("key %s %w", d.Id(), errKeyGone)
	}
	var oldDeclared, newDeclared map[string]interface{}
	if metadataChanged {
		oldValue, newValue := d.GetChange("metadata")
		oldDeclared, newDeclared = oldValue.(map[string]interface{}), newValue.(map[string]interface{})
	}
	metadata := mergeKeyMetadata(current.Metadata, oldDeclared, newDeclared)
	if callbacksChanged {
		for _, field := range keyFieldsStoredInMetadata {
			if d.HasChange(field) {
				delete(metadata, field)
			}
		}
		if err := writeLoggingCallbackMetadata(d, metadata); err != nil {
			return nil, err
		}
	}
	return metadata, nil
}

func declaredKeyMetadata(server, declared map[string]interface{}) map[string]interface{} {
	if server == nil {
		return nil
	}
	result := make(map[string]interface{}, len(declared))
	for k := range declared {
		if v, ok := server[k]; ok {
			result[k] = v
		}
	}
	return result
}

func formatServerMetadata(server map[string]interface{}, excluded []string) map[string]string {
	result := make(map[string]string, len(server))
	for k, v := range server {
		if slices.Contains(excluded, k) {
			continue
		}
		v, ok := callbackMetadataForState(k, v)
		if !ok {
			continue
		}
		if s, ok := v.(string); ok {
			result[k] = s
			continue
		}
		encoded, err := json.Marshal(v)
		if err != nil {
			continue
		}
		result[k] = string(encoded)
	}
	return result
}

func serverKeyMetadata(server map[string]interface{}) map[string]string {
	return formatServerMetadata(server, keyFieldsStoredInMetadata)
}

func mergeKeyMetadata(server, oldDeclared, newDeclared map[string]interface{}) map[string]interface{} {
	result := make(map[string]interface{}, len(server)+len(newDeclared))
	for k, v := range server {
		result[k] = v
	}
	for k := range oldDeclared {
		delete(result, k)
	}
	for k, v := range newDeclared {
		result[k] = v
	}
	return result
}

func resourceKeyDelete(ctx context.Context, d *schema.ResourceData, m interface{}) diag.Diagnostics {
	c := m.(*Client)

	if err := c.DeleteKey(d.Id()); err != nil {
		if !keyIsGone(c, d.Id(), err) {
			return diag.FromErr(fmt.Errorf("error deleting key: %s", err))
		}
		log.Printf("[WARN] Key %q was already deleted outside Terraform, removing from state", d.Id())
	}

	d.SetId("")
	return nil
}

func configuredKeyFloat(d *schema.ResourceData, attr string) *float64 {
	configured, hasRaw := attrConfigured(d, attr)
	if hasRaw {
		if !configured {
			return nil
		}
		val := d.Get(attr).(float64)
		return &val
	}
	if v, ok := d.GetOk(attr); ok {
		val := v.(float64)
		return &val
	}
	return nil
}

func configuredKeyInt(d *schema.ResourceData, attr string) *int {
	configured, hasRaw := attrConfigured(d, attr)
	if hasRaw {
		if !configured {
			return nil
		}
		val := d.Get(attr).(int)
		return &val
	}
	if v, ok := d.GetOk(attr); ok {
		val := v.(int)
		return &val
	}
	return nil
}

func mapResourceDataToKey(d *schema.ResourceData, key *Key) {
	key.KeyType = d.Get("key_type").(string)
	key.Models = expandStringList(d.Get("models").([]interface{}))
	key.MaxBudget = configuredKeyFloat(d, "max_budget")
	key.UserID = d.Get("user_id").(string)
	key.TeamID = d.Get("team_id").(string)
	key.MaxParallelRequests = configuredKeyInt(d, "max_parallel_requests")
	key.Metadata = d.Get("metadata").(map[string]interface{})
	key.TPMLimit = configuredKeyInt(d, "tpm_limit")
	key.RPMLimit = configuredKeyInt(d, "rpm_limit")
	key.BudgetDuration = d.Get("budget_duration").(string)
	key.AllowedCacheControls = expandStringList(d.Get("allowed_cache_controls").([]interface{}))
	key.SoftBudget = configuredKeyFloat(d, "soft_budget")
	key.KeyAlias = d.Get("key_alias").(string)
	key.Duration = d.Get("duration").(string)
	key.Aliases = d.Get("aliases").(map[string]interface{})
	key.Config = d.Get("config").(map[string]interface{})
	key.Permissions = d.Get("permissions").(map[string]interface{})
	key.ModelMaxBudget = parseKeyModelMaxBudget(d.Get("model_max_budget").(string))
	key.ModelRPMLimit = d.Get("model_rpm_limit").(map[string]interface{})
	key.ModelTPMLimit = d.Get("model_tpm_limit").(map[string]interface{})
	key.Guardrails = expandStringList(d.Get("guardrails").([]interface{}))
	key.Blocked = d.Get("blocked").(bool)
	key.Tags = expandStringList(d.Get("tags").([]interface{}))
	key.BudgetID = d.Get("budget_id").(string)
	key.EnforcedParams = expandStringList(d.Get("enforced_params").([]interface{}))
	key.AllowedRoutes = expandStringList(d.Get("allowed_routes").([]interface{}))
	key.AllowedIPs = expandStringList(d.Get("allowed_ips").([]interface{}))
	key.AllowedPassthroughRoutes = expandStringList(d.Get("allowed_passthrough_routes").([]interface{}))
	key.RPMLimitType = d.Get("rpm_limit_type").(string)
	key.TPMLimitType = d.Get("tpm_limit_type").(string)
	key.Prompts = expandStringList(d.Get("prompts").([]interface{}))
	key.OrganizationID = d.Get("organization_id").(string)
	key.ProjectID = d.Get("project_id").(string)
}

func mapKeyToResourceData(d *schema.ResourceData, key *Key) {
	// token_id is the SHA-256 hash of the key, used as the resource ID.
	// It is safe to store in state since it cannot be used to authenticate.
	d.Set("token_id", d.Id())

	// Note: "key" is write-only and must not be set here (Read operations).
	// It is only set during Create so it is available during apply.
	if key.KeyType != "" {
		d.Set("key_type", key.KeyType)
	}

	if len(key.Models) > 0 {
		d.Set("models", key.Models)
	}
	if key.MaxBudget != nil {
		d.Set("max_budget", *key.MaxBudget)
	}
	if key.UserID != "" {
		d.Set("user_id", key.UserID)
	}
	if key.TeamID != "" {
		d.Set("team_id", key.TeamID)
	}
	if key.MaxParallelRequests != nil {
		d.Set("max_parallel_requests", *key.MaxParallelRequests)
	}
	if key.Metadata != nil {
		d.Set("metadata", key.Metadata)
	}
	if key.TPMLimit != nil {
		d.Set("tpm_limit", *key.TPMLimit)
	}
	if key.RPMLimit != nil {
		d.Set("rpm_limit", *key.RPMLimit)
	}
	if key.BudgetDuration != "" {
		d.Set("budget_duration", key.BudgetDuration)
	}
	if len(key.AllowedCacheControls) > 0 {
		d.Set("allowed_cache_controls", key.AllowedCacheControls)
	}
	if key.SoftBudget != nil {
		d.Set("soft_budget", *key.SoftBudget)
	}
	if key.KeyAlias != "" {
		d.Set("key_alias", key.KeyAlias)
	}
	if key.Duration != "" {
		d.Set("duration", key.Duration)
	}
	if key.Aliases != nil {
		d.Set("aliases", key.Aliases)
	}
	if key.Config != nil {
		d.Set("config", key.Config)
	}
	if key.Permissions != nil {
		d.Set("permissions", key.Permissions)
	}
	d.Set("model_max_budget", keyModelMaxBudgetJSON(key.ModelMaxBudget))
	if key.ModelRPMLimit != nil {
		d.Set("model_rpm_limit", key.ModelRPMLimit)
	}
	if key.ModelTPMLimit != nil {
		d.Set("model_tpm_limit", key.ModelTPMLimit)
	}
	if len(key.Guardrails) > 0 {
		d.Set("guardrails", key.Guardrails)
	}
	d.Set("blocked", key.Blocked)
	if len(key.Tags) > 0 {
		d.Set("tags", key.Tags)
	}
	if key.Spend != 0 {
		d.Set("spend", key.Spend)
	}
	if key.BudgetID != "" {
		d.Set("budget_id", key.BudgetID)
	}
	if len(key.EnforcedParams) > 0 {
		d.Set("enforced_params", key.EnforcedParams)
	}
	d.Set("allowed_routes", append([]string{}, key.AllowedRoutes...))
	d.Set("allowed_ips", append([]string{}, key.AllowedIPs...))
	if len(key.AllowedPassthroughRoutes) > 0 {
		d.Set("allowed_passthrough_routes", key.AllowedPassthroughRoutes)
	}
	if key.RPMLimitType != "" {
		d.Set("rpm_limit_type", key.RPMLimitType)
	}
	if key.TPMLimitType != "" {
		d.Set("tpm_limit_type", key.TPMLimitType)
	}
	if len(key.Prompts) > 0 {
		d.Set("prompts", key.Prompts)
	}
	if key.OrganizationID != "" {
		d.Set("organization_id", key.OrganizationID)
	}
	if key.ProjectID != "" {
		d.Set("project_id", key.ProjectID)
	}
}
