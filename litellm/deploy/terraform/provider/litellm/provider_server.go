package litellm

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/url"
	"time"

	"github.com/hashicorp/terraform-plugin-go/tfprotov5"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
)

const modelAccessGroupsTimeout = 60 * time.Second

type providerServer struct {
	*schema.GRPCProviderServer
	provider *schema.Provider
}

// ProviderServer serves Provider and fills in model access groups that older provider versions did not store.
func ProviderServer() tfprotov5.ProviderServer {
	provider := Provider()
	return &providerServer{GRPCProviderServer: schema.NewGRPCProviderServer(provider), provider: provider}
}

// A StateUpgrader would need a schema version bump, which stops users from rolling back to an older provider.
func (s *providerServer) UpgradeResourceState(ctx context.Context, req *tfprotov5.UpgradeResourceStateRequest) (*tfprotov5.UpgradeResourceStateResponse, error) {
	client, configured := s.provider.Meta().(*Client)
	if !configured || req.TypeName != "litellm_model" || req.RawState == nil {
		return s.GRPCProviderServer.UpgradeResourceState(ctx, req)
	}
	state, err := withStoredAccessGroups(ctx, client, req.RawState.JSON)
	if err != nil {
		return &tfprotov5.UpgradeResourceStateResponse{Diagnostics: []*tfprotov5.Diagnostic{{
			Severity: tfprotov5.DiagnosticSeverityError,
			Summary:  "Could not read the model's access groups",
			Detail: fmt.Sprintf("This state was written by a provider version that did not store access_groups, so the provider reads them from the proxy once. "+
				"That read failed, and planning without them could give a key or team that uses this model's access_groups access to every model. "+
				"Run Terraform again when the proxy can be reached. %v", err),
		}}}, nil
	}
	upgraded := *req
	upgraded.RawState = &tfprotov5.RawState{JSON: state, Flatmap: req.RawState.Flatmap}
	return s.GRPCProviderServer.UpgradeResourceState(ctx, &upgraded)
}

// A failed read is an error because the read can succeed when a saved plan is applied, and Terraform then skips the planned update and leaves the groups empty.
func withStoredAccessGroups(ctx context.Context, client *Client, state []byte) ([]byte, error) {
	var attrs map[string]json.RawMessage
	if err := json.Unmarshal(state, &attrs); err != nil {
		return state, nil
	}
	if groups, ok := attrs["access_groups"]; ok && string(groups) != "null" {
		return state, nil
	}
	var modelID string
	if err := json.Unmarshal(attrs["id"], &modelID); err != nil || modelID == "" {
		return state, nil
	}
	groups, found, err := readModelAccessGroups(ctx, client, modelID)
	if err != nil {
		return nil, fmt.Errorf("could not read access_groups of model %s: %w", modelID, err)
	}
	if !found {
		log.Printf("[WARN] model %s is not on the proxy, so its access_groups are planned as unknown", modelID)
		return state, nil
	}
	encoded, err := json.Marshal(groups)
	if err != nil {
		return nil, err
	}
	attrs["access_groups"] = encoded
	return json.Marshal(attrs)
}

func readModelAccessGroups(ctx context.Context, client *Client, modelID string) ([]string, bool, error) {
	resp, err := makeRequestWithContext(ctx, client.withTimeout(modelAccessGroupsTimeout), "GET", fmt.Sprintf("%s?litellm_model_id=%s", endpointModelInfo, url.QueryEscape(modelID)), nil)
	if err != nil {
		return nil, false, err
	}
	defer resp.Body.Close()
	model, err := handleAPIResponse(resp, nil, client)
	if err != nil {
		if err.Error() == "model_not_found" {
			return nil, false, nil
		}
		return nil, false, err
	}
	if model == nil || model.ModelInfo.ID != modelID {
		return nil, false, nil
	}
	return append([]string{}, model.ModelInfo.AccessGroups...), true, nil
}
