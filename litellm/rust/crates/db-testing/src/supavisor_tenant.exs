{:ok, _} = Application.ensure_all_started(:supavisor)

%{rows: [[version]]} = Supavisor.Repo.query!("select version()")
{:ok, server_version} = Supavisor.Helpers.parse_pg_version(version)

{:ok, _} =
  Supavisor.Tenants.create_tenant(%{
    "external_id" => System.fetch_env!("TENANT"),
    "db_host" => System.fetch_env!("UPSTREAM_HOST"),
    "db_port" => String.to_integer(System.fetch_env!("UPSTREAM_PORT")),
    "db_database" => System.fetch_env!("UPSTREAM_DATABASE"),
    "require_user" => true,
    "default_max_clients" => 100,
    "default_pool_size" => 5,
    "default_parameter_status" => %{"server_version" => server_version},
    "users" => [
      %{
        "db_user" => System.fetch_env!("UPSTREAM_USER"),
        "db_password" => System.fetch_env!("UPSTREAM_PASSWORD"),
        "mode_type" => "transaction",
        "pool_size" => 5,
        "is_manager" => true
      }
    ]
  })
