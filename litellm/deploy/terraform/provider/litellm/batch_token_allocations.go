package litellm

import (
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

const batchTokenAllocations = "model_batch_enqueued_token_limit"

func batchTokenAllocationsSchema() *schema.Schema {
	return &schema.Schema{
		Type: schema.TypeMap, Optional: true, Computed: true,
		Elem:        &schema.Schema{Type: schema.TypeInt, ValidateFunc: validation.IntAtLeast(1)},
		Description: "Positive batch enqueued-token allocation for each model pool.",
	}
}

func updateBatchTokenAllocations(d *schema.ResourceData, metadata map[string]interface{}, update bool) {
	if update && !d.HasChange(batchTokenAllocations) {
		return
	}
	delete(metadata, batchTokenAllocations)
	if allocations, ok := d.GetOk(batchTokenAllocations); ok {
		metadata[batchTokenAllocations] = allocations
	} else if update && d.HasChange(batchTokenAllocations) {
		metadata[batchTokenAllocations] = map[string]int{}
	}
}
