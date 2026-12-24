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
	upgraded := *req
	upgraded.RawState = &tfprotov5.RawState{
		JSON:    withStoredAccessGroups(ctx, client, req.RawState.JSON),
		Flatmap: req.RawState.Flatmap,
	}
	return s.GRPCProviderServer.UpgradeResourceState(ctx, &upgraded)
}

// withStoredAccessGroups returns state unchanged when the groups cannot be read, so Terraform plans them as unknown instead of empty.
func withStoredAccessGroups(ctx context.Context, client *Client, state []byte) []byte {
	var attrs map[string]json.RawMessage
	if err := json.Unmarshal(state, &attrs); err != nil {
		return state
	}
	if groups, ok := attrs["access_groups"]; ok && string(groups) != "null" {
		return state
	}
	var modelID string
	if err := json.Unmarshal(attrs["id"], &modelID); err != nil || modelID == "" {
		return state
	}
	groups, err := readModelAccessGroups(ctx, client, modelID)
	if err != nil {
		log.Printf("[WARN] could not read access_groups of model %s: %v", modelID, err)
		return state
	}
	encoded, err := json.Marshal(groups)
	if err != nil {
		return state
	}
	attrs["access_groups"] = encoded
	filled, err := json.Marshal(attrs)
	if err != nil {
		return state
	}
	return filled
}

func readModelAccessGroups(ctx context.Context, client *Client, modelID string) ([]string, error) {
	resp, err := makeRequestWithContext(ctx, client.withTimeout(modelAccessGroupsTimeout), "GET", fmt.Sprintf("%s?litellm_model_id=%s", endpointModelInfo, url.QueryEscape(modelID)), nil)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	model, err := handleAPIResponse(resp, nil, client)
	if err != nil {
		return nil, err
	}
	if model == nil || model.ModelInfo.ID != modelID {
		return nil, fmt.Errorf("the proxy did not return the model")
	}
	return append([]string{}, model.ModelInfo.AccessGroups...), nil
}
