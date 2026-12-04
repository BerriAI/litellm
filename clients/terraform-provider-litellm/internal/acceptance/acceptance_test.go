// Package acceptance runs the provider against a real gateway with a real `terraform` binary.
// The tests need TF_ACC=1, LITELLM_TF_ACC_BASE_URL and LITELLM_TF_ACC_API_KEY (a ServiceAccount key
// with the admin:write scope); the Rust test `client::terraform::acceptance_against_a_real_gateway`
// starts the gateway, mints that key and passes the three variables.
package acceptance

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"testing"
	"time"

	"github.com/hashicorp/terraform-plugin-framework/providerserver"
	"github.com/hashicorp/terraform-plugin-go/tfprotov6"
	"github.com/hashicorp/terraform-plugin-testing/helper/acctest"
	"github.com/hashicorp/terraform-plugin-testing/helper/resource"
	"github.com/hashicorp/terraform-plugin-testing/terraform"

	"github.com/litellm/terraform-provider-litellm/internal/provider"
)

const (
	baseURLVariable = "LITELLM_TF_ACC_BASE_URL"
	apiKeyVariable  = "LITELLM_TF_ACC_API_KEY"
)

var providerFactories = map[string]func() (tfprotov6.ProviderServer, error){
	"litellm": providerserver.NewProtocol6WithError(provider.New("acceptance")()),
}

func preCheck(t *testing.T) {
	t.Helper()
	for _, name := range []string{baseURLVariable, apiKeyVariable} {
		if os.Getenv(name) == "" {
			t.Fatalf("%s must be set for the acceptance tests", name)
		}
	}
}

func providerBlock() string {
	return fmt.Sprintf("provider \"litellm\" {\n  endpoint = %q\n  api_key  = %q\n}\n", os.Getenv(baseURLVariable), os.Getenv(apiKeyVariable))
}

// keyConfig builds the tenancy a key needs (organization, team, service account) and the key.
func keyConfig(prefix, keyName string) string {
	return providerBlock() + fmt.Sprintf(`
resource "litellm_organization" "acc" {
  name = "%[1]s-org"
}

resource "litellm_team" "acc" {
  name   = "%[1]s-team"
  org_id = litellm_organization.acc.id
}

resource "litellm_service_account" "acc" {
  name    = "%[1]s-sa"
  role    = "member"
  team_id = litellm_team.acc.id
}

resource "litellm_key" "test" {
  team_id                  = litellm_team.acc.id
  owner_service_account_id = litellm_service_account.acc.id
  name                     = %[2]q
  scopes                   = ["inference"]
}
`, prefix, keyName)
}

// keyIsGone asks the gateway for every key of the state: a revoked key (the key route has no
// DELETE, destroy revokes) or a missing one counts as gone.
func keyIsGone(s *terraform.State) error {
	client := &http.Client{Timeout: 30 * time.Second}
	for _, rs := range s.RootModule().Resources {
		if rs.Type != "litellm_key" {
			continue
		}
		req, err := http.NewRequest(http.MethodGet, os.Getenv(baseURLVariable)+"/admin/v1/keys/"+rs.Primary.ID, nil)
		if err != nil {
			return err
		}
		req.Header.Set("Authorization", "Bearer "+os.Getenv(apiKeyVariable))
		res, err := client.Do(req)
		if err != nil {
			return err
		}
		body, _ := io.ReadAll(res.Body)
		res.Body.Close()
		if res.StatusCode == http.StatusNotFound {
			continue
		}
		var view struct {
			State   string `json:"state"`
			Deleted bool   `json:"deleted"`
		}
		if err := json.Unmarshal(body, &view); err != nil {
			return fmt.Errorf("key %s: HTTP %d without a key view", rs.Primary.ID, res.StatusCode)
		}
		if !view.Deleted && view.State != "revoked" {
			return fmt.Errorf("key %s still exists in state %q after destroy", rs.Primary.ID, view.State)
		}
	}
	return nil
}

func TestAccKeyLifecycle(t *testing.T) {
	prefix := acctest.RandomWithPrefix("tf-acc")
	resource.Test(t, resource.TestCase{
		PreCheck:                 func() { preCheck(t) },
		ProtoV6ProviderFactories: providerFactories,
		CheckDestroy:             keyIsGone,
		Steps: []resource.TestStep{
			{
				Config: keyConfig(prefix, prefix+"-key"),
				Check: resource.ComposeTestCheckFunc(
					resource.TestCheckResourceAttr("litellm_key.test", "name", prefix+"-key"),
					resource.TestCheckResourceAttrSet("litellm_key.test", "id"),
					resource.TestCheckResourceAttrSet("litellm_key.test", "version"),
				),
			},
			{
				// No drift: the key read back by the provider equals the configuration.
				Config:   keyConfig(prefix, prefix+"-key"),
				PlanOnly: true,
			},
			{
				Config: keyConfig(prefix, prefix+"-key-renamed"),
				Check: resource.ComposeTestCheckFunc(
					resource.TestCheckResourceAttr("litellm_key.test", "name", prefix+"-key-renamed"),
					resource.TestCheckResourceAttrSet("litellm_key.test", "secret"),
				),
			},
		},
	})
}

func TestAccKeyPlaintextOnlyInStateAtCreate(t *testing.T) {
	prefix := acctest.RandomWithPrefix("tf-acc")
	resource.Test(t, resource.TestCase{
		PreCheck:                 func() { preCheck(t) },
		ProtoV6ProviderFactories: providerFactories,
		CheckDestroy:             keyIsGone,
		Steps: []resource.TestStep{
			{
				Config: keyConfig(prefix, prefix+"-key"),
				Check: resource.ComposeTestCheckFunc(
					resource.TestCheckResourceAttrWith("litellm_key.test", "secret", func(value string) error {
						if value == "" {
							return fmt.Errorf("the created key's secret is not in the state")
						}
						return nil
					}),
				),
			},
			{
				// A refresh never reads the secret back, an import never has it.
				ResourceName:      "litellm_key.test",
				ImportState:       true,
				ImportStateVerify: true,
				ImportStateVerifyIgnore: []string{
					"secret", "allowed_prompts", "allowed_search_tools", "policies", "limit_policy_json",
					"expires_at", "rotation_interval_seconds", "allowed_cidrs", "allowed_routes",
				},
				ImportStateCheck: func(states []*terraform.InstanceState) error {
					for _, s := range states {
						if v := s.Attributes["secret"]; v != "" {
							return fmt.Errorf("an imported key carries a secret")
						}
					}
					return nil
				},
			},
		},
	})
}
