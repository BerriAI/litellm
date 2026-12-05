export interface PiiEntity {
  name: string;
  category: string;
}

export interface PiiEntityCategory {
  category: string;
  entities: string[];
}

export interface PiiConfigurationProps {
  entities: string[];
  actions: string[];
  selectedEntities: string[];
  selectedActions: { [key: string]: string };
  onEntitySelect: (entity: string) => void;
  onActionSelect: (entity: string, action: string) => void;
  entityCategories?: PiiEntityCategory[];
}

export type GuardrailMode =
  | string
  | string[]
  | { tags?: Record<string, string | string[]>; default?: string | string[] | null };

export interface Guardrail {
  guardrail_id: string;
  guardrail_name: string | null;
  litellm_params: {
    guardrail: string;
    mode: GuardrailMode;
    default_on: boolean;
    shadow_mode?: boolean;
    pii_entities_config?: { [key: string]: string };
    [key: string]: any;
  };
  guardrail_info: Record<string, any> | null;
  created_at?: string;
  updated_at?: string;
  guardrail_definition_location: GuardrailDefinitionLocation;
}

export enum GuardrailDefinitionLocation {
  DB = "db",
  CONFIG = "config",
}
