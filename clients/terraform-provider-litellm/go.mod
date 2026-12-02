module github.com/litellm/terraform-provider-litellm

// terraform-plugin-testing v1.16.0 declares `go 1.25.8`, the highest directive among the direct
// requirements, so the module cannot declare less.
go 1.25.8

// Exact versions, newest stable releases on the Go module proxy on 2026-12-02 (no pre-release):
//   terraform-plugin-framework v1.19.0 (go 1.25.0, protocol 6 server `providerserver.NewProtocol6`)
//   terraform-plugin-go        v0.31.0 (go 1.25.0, `tfprotov6` for the acceptance harness)
//   terraform-plugin-testing   v1.16.0 (go 1.25.8, acceptance harness `resource.Test`)
// `go mod tidy` adds the indirect requirements and go.sum at GO; no other direct module is used.
require (
	github.com/hashicorp/terraform-plugin-framework v1.19.0
	github.com/hashicorp/terraform-plugin-go v0.31.0
	github.com/hashicorp/terraform-plugin-testing v1.16.0
)
