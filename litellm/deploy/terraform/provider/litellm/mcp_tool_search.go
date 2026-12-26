package litellm

import (
	"strings"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

const (
	mcpToolSearchRanking        = "mcp_tool_search_ranking"
	mcpToolSearchEmbeddingModel = "mcp_tool_search_embedding_model"
)

func mcpToolSearchRankingSchema() *schema.Schema {
	return &schema.Schema{
		Type: schema.TypeString, Optional: true, Computed: true,
		ValidateFunc: validation.StringInSlice([]string{"keyword", "embedding"}, false),
		Description:  "Ranking method for MCP tool search. Omit to leave the proxy's setting unchanged.",
	}
}

func mcpToolSearchEmbeddingModelSchema() *schema.Schema {
	return &schema.Schema{
		Type: schema.TypeString, Optional: true, Computed: true,
		StateFunc:    func(v interface{}) string { return strings.TrimSpace(v.(string)) },
		ValidateFunc: validation.StringIsNotWhiteSpace,
		Description:  "Embedding model for MCP tool-search ranking.",
	}
}

func mcpToolSearchPermission(d *schema.ResourceData, update bool) map[string]interface{} {
	permission := map[string]interface{}{}
	for _, field := range []string{mcpToolSearchRanking, mcpToolSearchEmbeddingModel} {
		if value, ok := d.GetOk(field); ok && (!update || d.HasChange(field)) {
			permission[field] = value
		}
	}
	if len(permission) == 0 {
		return nil
	}
	return permission
}

func readMCPToolSearchPermission(d *schema.ResourceData, permission map[string]interface{}) error {
	for _, field := range []string{mcpToolSearchRanking, mcpToolSearchEmbeddingModel} {
		if err := d.Set(field, permission[field]); err != nil {
			return err
		}
	}
	return nil
}
