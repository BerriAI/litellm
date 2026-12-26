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

func patchBatchTokenAllocations(d *schema.ResourceData, patch map[string]interface{}) {
	if !d.HasChange(batchTokenAllocations) {
		return
	}
	oldRaw, newRaw := d.GetChange(batchTokenAllocations)
	oldMap, _ := oldRaw.(map[string]interface{})
	newMap, _ := newRaw.(map[string]interface{})
	if len(newMap) == 0 {
		patch[batchTokenAllocations] = nil
		return
	}
	nested := make(map[string]interface{}, len(oldMap)+len(newMap))
	for k := range oldMap {
		if _, stillPresent := newMap[k]; !stillPresent {
			nested[k] = nil
		}
	}
	for k, v := range newMap {
		nested[k] = v
	}
	patch[batchTokenAllocations] = nested
}
