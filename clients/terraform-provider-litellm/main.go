// Command terraform-provider-litellm serves the LiteLLM gateway management API as a Terraform
// provider over protocol 6.
package main

import (
	"context"
	"flag"
	"log"

	"github.com/hashicorp/terraform-plugin-framework/providerserver"

	"github.com/litellm/terraform-provider-litellm/internal/provider"
)

// version is set at release time by goreleaser (`-X main.version=...`).
var version = "dev"

func main() {
	var debug bool
	flag.BoolVar(&debug, "debug", false, "run the provider under a debugger that restarts it")
	flag.Parse()

	err := providerserver.Serve(context.Background(), provider.New(version), providerserver.ServeOpts{
		Address: "registry.terraform.io/litellm/litellm",
		Debug:   debug,
	})
	if err != nil {
		log.Fatal(err)
	}
}
