/**
 * Type definitions for the Tools section
 */

export interface ToolDefinition {
  type?: string;
  name?: string;
  description?: string;
  input_schema?: Record<string, unknown>;
  function?: {
    name: string;
    description?: string;
    parameters?: Record<string, any>;
  };
}

export interface ToolCall {
  id: string;
  type: string;
  function: {
    name: string;
    arguments: string;
  };
}

export interface ParsedTool {
  index: number;
  name: string;
  description: string;
  parameters: Record<string, any>;
  called: boolean | null; // null when a hosted call cannot be attributed to this row
  callData?: {
    id: string;
    name: string;
    arguments: Record<string, any>;
  };
}

export interface ParameterRow {
  key: string;
  name: string;
  type: string;
  description: string;
  required: boolean;
}
