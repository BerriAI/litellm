package litellm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/url"
	"sync"
	"time"

	"github.com/hashicorp/go-cty/cty/msgpack"
	"github.com/hashicorp/terraform-plugin-go/tfprotov5"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
)

const modelAccessGroupsTimeout = 60 * time.Second

type providerServer struct {
	*schema.GRPCProviderServer
	provider *schema.Provider
	// Models whose access groups could not be read, by ID. Planning one of them stops the run.
	unreadableGroups sync.Map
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
		var failed *unreadableGroupsError
		if !errors.As(err, &failed) {
			return nil, err
		}
		s.unreadableGroups.Store(failed.modelID, failed)
		return s.GRPCProviderServer.UpgradeResourceState(ctx, req)
	}
	upgraded := *req
	upgraded.RawState = &tfprotov5.RawState{JSON: state, Flatmap: req.RawState.Flatmap}
	return s.GRPCProviderServer.UpgradeResourceState(ctx, &upgraded)
}

// Only a model that is planned needs its groups, so a model that is being forgotten, or a run that plans nothing such as terraform import, goes through.
func (s *providerServer) PlanResourceChange(ctx context.Context, req *tfprotov5.PlanResourceChangeRequest) (*tfprotov5.PlanResourceChangeResponse, error) {
	if req.TypeName != "litellm_model" || req.PriorState == nil {
		return s.GRPCProviderServer.PlanResourceChange(ctx, req)
	}
	modelType := s.provider.ResourcesMap["litellm_model"].CoreConfigSchema().ImpliedType()
	prior, err := msgpack.Unmarshal(req.PriorState.MsgPack, modelType)
	if err != nil || prior.IsNull() || !prior.GetAttr("access_groups").IsNull() || !prior.GetAttr("id").IsKnown() || prior.GetAttr("id").IsNull() {
		return s.GRPCProviderServer.PlanResourceChange(ctx, req)
	}
	failed, unreadable := s.unreadableGroups.Load(prior.GetAttr("id").AsString())
	if !unreadable {
		return s.GRPCProviderServer.PlanResourceChange(ctx, req)
	}
	return &tfprotov5.PlanResourceChangeResponse{Diagnostics: []*tfprotov5.Diagnostic{{
		Severity: tfprotov5.DiagnosticSeverityError,
		Summary:  "Could not read the model's access groups",
		Detail: fmt.Sprintf("This state was written by a provider version that did not store access_groups, so the provider reads them from the proxy once. "+
			"That read failed, and planning without them could give a key or team that uses this model's access_groups access to every model. "+
			"Run Terraform again when the proxy can be reached. %v", failed),
	}}}, nil
}

type unreadableGroupsError struct {
	modelID string
	cause   error
}

func (e *unreadableGroupsError) Error() string {
	return fmt.Sprintf("could not read access_groups of model %s: %v", e.modelID, e.cause)
}

func (e *unreadableGroupsError) Unwrap() error { return e.cause }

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
		return nil, &unreadableGroupsError{modelID: modelID, cause: err}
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
