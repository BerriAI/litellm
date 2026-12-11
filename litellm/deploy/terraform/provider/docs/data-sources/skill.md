# litellm_skill (Data Source)

Retrieves information about an existing LiteLLM marketplace skill by name.

## Example Usage

```hcl
data "litellm_skill" "code_review" {
  name = "code-review"
}

output "code_review_version" {
  value = data.litellm_skill.code_review.version
}
```

## Argument Reference

The following arguments are supported:

* `name` - (Required) Name of the skill to retrieve.

## Attribute Reference

In addition to all arguments above, the following attributes are exported:

* `plugin_id` - Server-assigned unique ID of the skill.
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
