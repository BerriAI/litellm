# Inventory installation and rollback

Use PostgreSQL 13 or newer in a separate database owned by the discovery service. Back up the database before changes. Run each file as one transaction. The worker installs the inventory when it starts. To install manually from this directory, run `psql -X -1 -v ON_ERROR_STOP=1 -f schema.sql`. A transaction lock serializes installers. Retry a lock timeout after the other transaction finishes.

An existing unmarked discovery schema stops installation. For a prototype deployment keep the previous database and worker together until their data has been reviewed. Use a fresh database for this version. Do not mark an existing namespace as compatible by hand.

For an application rollback stop all discovery workers and preserve the database. To take the inventory offline run `psql -X -1 -v ON_ERROR_STOP=1 -f rollback.sql`. This renames the dedicated schema without dropping data, dependent views, or scheduler tables. Worker installation stops while the retained namespace exists. Restore with the workers stopped using `psql -X -1 -v ON_ERROR_STOP=1 -c 'ALTER SCHEMA discovery_retained RENAME TO discovery'`, reapply the matching installer and verify the prior source and generation before resuming traffic.
