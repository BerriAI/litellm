# litellm_skills (Data Source)

Retrieves the list of LiteLLM marketplace skills registered under `/claude-code/plugins`.

## Example Usage

```hcl
data "litellm_skills" "all" {}

output "skill_names" {
  value = data.litellm_skills.all.ids
}
```

## Example Usage with Enabled Filter

```hcl
data "litellm_skills" "enabled" {
  enabled_only = true
}
```

## Argument Reference

The following arguments are supported:

* `enabled_only` - (Optional, Default `false`) When true, only return enabled skills.

## Attribute Reference

The following attributes are exported:

* `ids` - Names of all returned skills (skill names are their IDs).
* `skills` - List of skills. Each entry exports:
  * `plugin_id` - Server-assigned unique ID of the skill.
  * `name` - Name of the skill.
  * `version` - Semantic version of the skill.
  * `description` - Description of the skill.
  * `source` - Map describing the skill source.
  * `author` - Single-element list with `name` and `email` for the skill author.
  * `homepage` - Homepage or documentation URL for the skill.
  * `keywords` - List of search keywords for the skill.
  * `category` - Category for organizing the skill.
  * `domain` - Domain classification for the skill.
  * `namespace` - Namespace scoping the skill.
  * `installation_preference` - Client installation preference for the skill.
  * `enabled` - Whether the skill is enabled in the marketplace.
  * `created_at` - Timestamp when the skill was created.
  * `updated_at` - Timestamp when the skill was last updated.
  * `created_by` - User that created the skill.
  * `download_count` - Number of recorded downloads for the skill.
