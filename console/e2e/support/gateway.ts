/** The seeded gateway of this run, as the Rust harness describes it. */
export interface Credentials {
  email: string;
  password: string;
}

export interface Seed {
  base_url: string;
  admin: Credentials;
  member: Credentials & { team_id: string; user_id: string };
  org_admin: Credentials & { team_id: string; org_id: string; user_id: string };
  bare: Credentials;
}

export function seed(): Seed {
  const raw = process.env['LITELLM_CONSOLE_SEED'];
  if (raw === undefined || raw === '') {
    throw new Error('LITELLM_CONSOLE_SEED is not set: run these specs through the Rust harness');
  }
  return JSON.parse(raw) as Seed;
}

export const consoleUrl = (path = ''): string => `${seed().base_url}/ui${path}`;
