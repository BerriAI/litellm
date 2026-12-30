import { describe, expect, it, vi } from "vitest";
import { mapCreateVectorStoreIngestArgs, validateCreateVectorStoreInput } from "./mapper";
import { defaultCreateVectorStoreValues } from "./schema";

vi.mock("@/components/vector_store_providers", () => ({
  getProviderSpecificFields: vi.fn((provider: string) => {
    if (provider === "s3_vectors") {
      return [
        { name: "vector_bucket_name", label: "Vector Bucket Name", required: true },
        { name: "aws_region_name", label: "AWS Region", required: true },
      ];
    }
    return [];
  }),
}));

describe("validateCreateVectorStoreInput", () => {
  it("requires at least one document", () => {
    expect(validateCreateVectorStoreInput(defaultCreateVectorStoreValues, 0, "tok")).toEqual({
      kind: "warning",
      key: "vectorStores.create.toasts.noDocuments",
    });
  });

  it("requires a provider", () => {
    expect(validateCreateVectorStoreInput({ ...defaultCreateVectorStoreValues, provider: "" }, 1, "tok")).toEqual({
      kind: "warning",
      key: "vectorStores.create.toasts.noProvider",
    });
  });

  it("requires provider-specific required fields", () => {
    expect(
      validateCreateVectorStoreInput({ ...defaultCreateVectorStoreValues, provider: "s3_vectors" }, 1, "tok"),
    ).toEqual({
      kind: "warning",
      key: "vectorStores.create.toasts.fieldRequired",
      fieldLabelKey: "Vector Bucket Name",
    });
  });

  it("validates S3 Vectors bucket and index minimum lengths", () => {
    expect(
      validateCreateVectorStoreInput(
        {
          ...defaultCreateVectorStoreValues,
          provider: "s3_vectors",
          providerParams: { vector_bucket_name: "ab", aws_region_name: "us-west-2" },
        },
        1,
        "tok",
      ),
    ).toEqual({
      kind: "warning",
      key: "vectorStores.create.toasts.bucketTooShort",
    });

    expect(
      validateCreateVectorStoreInput(
        {
          ...defaultCreateVectorStoreValues,
          provider: "s3_vectors",
          providerParams: { vector_bucket_name: "abc", aws_region_name: "us-west-2", index_name: "xy" },
        },
        1,
        "tok",
      ),
    ).toEqual({
      kind: "warning",
      key: "vectorStores.create.toasts.indexTooShort",
    });
  });

  it("requires an access token", () => {
    expect(validateCreateVectorStoreInput(defaultCreateVectorStoreValues, 1, null)).toEqual({
      kind: "error",
      key: "vectorStores.create.toasts.noAccessToken",
    });
  });

  it("returns null for valid input", () => {
    expect(validateCreateVectorStoreInput(defaultCreateVectorStoreValues, 1, "tok")).toBeNull();
  });
});

describe("mapCreateVectorStoreIngestArgs", () => {
  it("maps empty name and description to undefined", () => {
    const expected = {
      provider: "bedrock",
      vectorStoreName: undefined,
      vectorStoreDescription: undefined,
      providerParams: {},
    };
    expect(mapCreateVectorStoreIngestArgs(defaultCreateVectorStoreValues)).toEqual(expected);
  });

  it("preserves name, description, and providerParams verbatim", () => {
    const values = {
      name: "  Product Docs  ",
      description: "All the guides",
      provider: "pg_vector",
      providerParams: { api_base: "http://pg.internal:8000" },
    };
    const expected = {
      provider: "pg_vector",
      vectorStoreName: "  Product Docs  ",
      vectorStoreDescription: "All the guides",
      providerParams: { api_base: "http://pg.internal:8000" },
    };
    expect(mapCreateVectorStoreIngestArgs(values)).toEqual(expected);
  });
});
