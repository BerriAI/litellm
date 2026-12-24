# litellm_skill Resource

Manages a skill in the LiteLLM Claude Code plugin marketplace (`/claude-code/plugins`).

## Example Usage

```hcl
resource "litellm_skill" "code_review" {
  name        = "code-review"
  version     = "1.0.0"
  description = "Automated pull request review skill"
  category    = "development"
  homepage    = "https://example.com/code-review"
  keywords    = ["review", "ci"]

  source = {
    source = "github"
    repo   = "org/code-review-skill"
  }

  author {
    name  = "Platform Team"
    email = "platform@example.com"
  }

  enabled = true
}
```

## Argument Reference

The following arguments are supported:

* `name` - (Required, Forces new resource) Unique kebab-case name of the skill (`^[a-z0-9-]+$`). Also used as the resource ID.
* `source` - (Required) Map describing the skill source, for example `{ source = "github", repo = "org/repo" }`, `{ source = "url", url = "https://..." }`, `{ source = "git-subdir", url = "https://...", path = "skills/my-skill" }`, or `{ source = "archive", url = "https://..." }`.
* `version` - (Optional, Computed) Semantic version of the skill. When omitted, the proxy defaults to `1.0.0` on create and automatically bumps the patch version on metadata updates. When set explicitly, metadata updates must supply a strictly higher version.
* `description` - (Optional) Description of the skill.
* `author` - (Optional) Single block describing the skill author with `name` (Required) and `email` (Optional).
* `homepage` - (Optional) Homepage or documentation URL for the skill.
* `keywords` - (Optional) List of search keywords for the skill.
* `category` - (Optional) Category for organizing the skill.
* `domain` - (Optional) Domain classification for the skill.
* `namespace` - (Optional) Namespace scoping the skill.
* `installation_preference` - (Optional) How clients should install the skill: `available`, `auto_install`, or `required`. Supported only for `archive` sources.
* `enabled` - (Optional, Default `true`) Whether the skill is enabled in the marketplace.

## Attribute Reference

In addition to all arguments above, the following attributes are exported:

* `id` - The skill name.
* `plugin_id` - Server-assigned unique ID of the skill.
* `created_at` - Timestamp when the skill was created.
* `updated_at` - Timestamp when the skill was last updated.
* `created_by` - User that created the skill.

## Import

Skills can be imported using the skill name:

```shell
terraform import litellm_skill.code_review code-review
```
