import { describe, expect, it, vi } from "vitest";
import type { UseFormReturn } from "react-hook-form";
import { ApiError } from "@/lib/http/client";
import { applyServerErrors } from "./applyServerErrors";

interface SampleFormValues {
  name: string;
  target: string;
  timeout?: string;
}

const makeForm = () => {
  const setError = vi.fn();
  const setFocus = vi.fn();
  return {
    form: { setError, setFocus } as unknown as UseFormReturn<SampleFormValues>,
    setError,
    setFocus,
  };
};

describe("applyServerErrors", () => {
  it("maps FastAPI 422 detail entries to form fields and focuses the first invalid field", () => {
    const { form, setError, setFocus } = makeForm();
    const error = new ApiError("validation failed", 422, {
      detail: [
        { loc: ["body", "target"], msg: "Invalid target URL" },
        { loc: ["body", "timeout"], msg: "Input should be a valid number" },
      ],
    });

    const result = applyServerErrors(error, form, {
      fieldMap: { target: "target", timeout: "timeout" },
    });

    expect(result).toEqual({ fieldErrorCount: 2, mappedFields: ["target", "timeout"], rootError: null });
    expect(setError).toHaveBeenCalledWith("target", { type: "server", message: "Invalid target URL" });
    expect(setError).toHaveBeenCalledWith("timeout", { type: "server", message: "Input should be a valid number" });
    expect(setFocus).toHaveBeenCalledWith("target");
  });

  it("maps ProxyException param errors to the matching field", () => {
    const { form, setError, setFocus } = makeForm();
    const error = new ApiError("The router cannot select itself", 400, {
      error: {
        message: "The router cannot select itself",
        param: "model_name",
        type: "validation_error",
      },
    });

    const result = applyServerErrors(error, form, {
      fieldMap: { model_name: "name" },
    });

    expect(result).toEqual({ fieldErrorCount: 1, mappedFields: ["name"], rootError: null });
    expect(setError).toHaveBeenCalledWith("name", { type: "server", message: "The router cannot select itself" });
    expect(setFocus).toHaveBeenCalledWith("name");
  });

  it("places unmapped server errors in root.serverError", () => {
    const { form, setError, setFocus } = makeForm();
    const error = new ApiError("Database unavailable", 500, {
      detail: { error: "Database unavailable" },
    });

    const result = applyServerErrors(error, form, {
      fieldMap: { model_name: "name" },
      fallbackMessage: "Unable to save",
    });

    expect(result).toEqual({ fieldErrorCount: 0, mappedFields: [], rootError: "Database unavailable" });
    expect(setError).toHaveBeenCalledWith("root.serverError", {
      type: "server",
      message: "Database unavailable",
    });
    expect(setFocus).not.toHaveBeenCalled();
  });

  it("handles mixed mapped and unmapped 422 errors without dropping either", () => {
    const { form, setError, setFocus } = makeForm();
    const error = new ApiError("validation failed", 422, {
      detail: [
        { loc: ["body", "target"], msg: "Target must be HTTPS" },
        { loc: ["body", "unknown_field"], msg: "Extra inputs are not permitted" },
      ],
    });

    const result = applyServerErrors(error, form, {
      fieldMap: { target: "target" },
    });

    expect(result).toEqual({
      fieldErrorCount: 1,
      mappedFields: ["target"],
      rootError: "unknown_field: Extra inputs are not permitted",
    });
    expect(setError).toHaveBeenCalledWith("target", { type: "server", message: "Target must be HTTPS" });
    expect(setError).toHaveBeenCalledWith("root.serverError", {
      type: "server",
      message: "unknown_field: Extra inputs are not permitted",
    });
    expect(setFocus).toHaveBeenCalledWith("target");
  });
});
