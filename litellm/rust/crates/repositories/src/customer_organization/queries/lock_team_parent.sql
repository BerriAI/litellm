SELECT 1 AS locked FROM "LiteLLM_CustomerOrganizationTable" WHERE customer_org_id = (SELECT parent_org_id FROM "LiteLLM_CustomerTeamTable" WHERE customer_team_id = $1) FOR UPDATE
