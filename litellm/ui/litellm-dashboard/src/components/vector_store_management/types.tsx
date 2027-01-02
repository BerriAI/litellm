export interface IngestedFile {
  file_id?: string;
  filename?: string;
  file_url?: string;
  ingested_at: string;
  file_size?: number;
  content_type?: string;
}

export interface VectorStoreMetadata {
  ingested_files?: IngestedFile[];
  [key: string]: any;
}

export interface VectorStore {
  vector_store_id: string;
  custom_llm_provider: string;
  vector_store_name?: string;
  vector_store_description?: string;
  vector_store_metadata?: VectorStoreMetadata;
  litellm_credential_name?: string;
  created_at: string;
  updated_at: string;
  created_by?: string;
  updated_by?: string;
  is_config?: boolean;
}

// Document ingestion types
export interface DocumentUpload {
  uid: string;
  name: string;
  status: "uploading" | "done" | "error" | "removed";
  size?: number;
  type?: string;
  originFileObj?: File;
}

export interface RAGIngestResponse {
  id: string;
  status: "completed" | "processing" | "failed";
  vector_store_id: string;
  file_id: string;
  error?: string;
}
