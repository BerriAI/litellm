package resources

// Specs lists every resource of the provider, in the order of the resource inventory.
func Specs() []*Spec {
	return []*Spec{
		organizationSpec, teamSpec, projectSpec, userSpec, membershipSpec, serviceAccountSpec,
		tagSpec, limitPolicyTemplateSpec,
		modelGroupSpec, deploymentSpec, routingDefaultsSpec, priceOverrideSpec,
		credentialSpec, keySpec, grantSpec, accessGroupSpec, jwtKeyMappingSpec,
		mcpServerSpec, searchToolSpec, sandboxProfileSpec, sandboxToolSpec, integrationSpec,
		guardrailSpec, policySpec, policyAttachmentSpec, promptSpec, agentSpec,
		alertChannelSpec, alertRouteSpec,
		routerProfileSpec, modelGroupFallbacksSpec, modelGroupRoutingPolicySpec,
		modelGroupCachePolicySpec, accessGroupMembersSpec,
	}
}

// SpecByName finds a spec by its type name.
func SpecByName(name string) (*Spec, bool) {
	for _, s := range append(Specs(), DataOnlySpecs()...) {
		if s.TypeName == name {
			return s, true
		}
	}
	return nil, false
}
