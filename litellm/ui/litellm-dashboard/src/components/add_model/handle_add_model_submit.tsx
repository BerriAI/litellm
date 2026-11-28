import i18n from "@/i18n/i18n";
import { toast } from "@/lib/toast";
import { Model, modelCreateCall } from "../networking";
import { resolveLitellmProviderSlug } from "../provider_info_helpers";
import { ptuPickerToUtcIso } from "../../utils/ptuDatetime";

export const prepareModelAddRequest = async (formValues: Record<string, any>, accessToken: string, form: any) => {
  try {
    // Get model mappings and safely remove from formValues
    const modelMappings = formValues["model_mappings"] || [];
    if ("model_mappings" in formValues) {
      delete formValues["model_mappings"];
    }

    // Handle wildcard case
    if (formValues["model"] && formValues["model"].includes("all-wildcard")) {
      const customProviderKey = formValues["custom_llm_provider"] as string;
      const litellm_custom_provider = resolveLitellmProviderSlug(customProviderKey);
      const wildcardModel = litellm_custom_provider + "/*";
      formValues["model_name"] = wildcardModel;
      modelMappings.push({
        public_name: wildcardModel,
        litellm_model: wildcardModel,
      });
      formValues["model"] = wildcardModel;
    }

    // Handle pricing conversion before processing other fields
    // Use explicit checks to allow 0 (zero cost models for budget bypass)
    if (
      formValues.input_cost_per_token !== undefined &&
      formValues.input_cost_per_token !== null &&
      formValues.input_cost_per_token !== ""
    ) {
      formValues.input_cost_per_token = Number(formValues.input_cost_per_token) / 1000000;
    }
    if (
      formValues.output_cost_per_token !== undefined &&
      formValues.output_cost_per_token !== null &&
      formValues.output_cost_per_token !== ""
    ) {
      formValues.output_cost_per_token = Number(formValues.output_cost_per_token) / 1000000;
    }

    // Cache Read Cost: if blank, default to Input Cost (already token-unit converted above)
    if (
      formValues.cache_read_input_token_cost !== undefined &&
      formValues.cache_read_input_token_cost !== null &&
      formValues.cache_read_input_token_cost !== ""
    ) {
      formValues.cache_read_input_token_cost = Number(formValues.cache_read_input_token_cost) / 1000000;
    } else if (
      formValues.input_cost_per_token !== undefined &&
      formValues.input_cost_per_token !== null &&
      formValues.input_cost_per_token !== ""
    ) {
      formValues.cache_read_input_token_cost = Number(formValues.input_cost_per_token);
    } else {
      delete formValues.cache_read_input_token_cost;
    }

    // Cache Write Cost: explicit value if provided, else leave unset so the
    // backend keeps the model-level default (per-second pricing, model_prices
    // entries, etc.). Sending 0 here would overwrite that default.
    // The backend falls back to input_cost_per_token when this key is absent.
    if (
      formValues.cache_creation_input_token_cost !== undefined &&
      formValues.cache_creation_input_token_cost !== null &&
      formValues.cache_creation_input_token_cost !== ""
    ) {
      formValues.cache_creation_input_token_cost = Number(formValues.cache_creation_input_token_cost) / 1000000;
    } else {
      delete formValues.cache_creation_input_token_cost;
    }
    if (
      formValues.cache_creation_input_token_cost_above_1hr !== undefined &&
      formValues.cache_creation_input_token_cost_above_1hr !== null &&
      formValues.cache_creation_input_token_cost_above_1hr !== ""
    ) {
      formValues.cache_creation_input_token_cost_above_1hr =
        Number(formValues.cache_creation_input_token_cost_above_1hr) / 1000000;
    } else {
      delete formValues.cache_creation_input_token_cost_above_1hr;
    }
    // Keep input_cost_per_second as is, no conversion needed

    const currencyMarker =
      formValues.custom_pricing === true && formValues.pricing_currency && formValues.pricing_currency !== "USD"
        ? {
            pricing_currency: formValues.pricing_currency,
            usd_per_currency_unit: Number(formValues.usd_per_currency_unit),
          }
        : {};

    // Create a deployment for each mapping
    const deployments = [];
    for (const mapping of modelMappings) {
      const litellmParamsObj: Record<string, any> = {};
      const modelInfoObj: Record<string, any> = {};

      // Set the model name and litellm model from the mapping
      const modelName = mapping.public_name;
      litellmParamsObj["model"] = mapping.litellm_model;

      // Iterate through the key-value pairs in formValues
      litellmParamsObj["model"] = mapping.litellm_model;
      for (const [key, value] of Object.entries(formValues)) {
        if (value === "") {
          continue;
        }
        if (key === "litellm_credential_name" && value == null) {
          continue;
        }
        // Skip the custom_pricing and pricing_model fields as they're only used for UI control
        if (
          key === "custom_pricing" ||
          key === "pricing_model" ||
          key === "cache_control" ||
          key === "pricing_currency" ||
          key === "usd_per_currency_unit"
        ) {
          continue;
        }
        if (key == "model_name") {
          litellmParamsObj["model"] = value;
        } else if (key == "custom_llm_provider") {
          litellmParamsObj["custom_llm_provider"] = resolveLitellmProviderSlug(value as string);
        } else if (key == "model") {
          continue;
        }
        // Check if key is "base_model"
        else if (key === "base_model") {
          // Add key-value pair to model_info dictionary
          modelInfoObj[key] = value;
        } else if (key === "team_id") {
          modelInfoObj["team_id"] = value;
        } else if (key === "model_access_group") {
          modelInfoObj["access_groups"] = value;
        } else if (key == "mode") {
          modelInfoObj["mode"] = value;

          // remove "mode" from litellmParams
          delete litellmParamsObj["mode"];
        } else if (key === "custom_model_name") {
          litellmParamsObj["model"] = value;
        } else if (key == "litellm_extra_params") {
          let litellmExtraParams = {};
          if (value && value != undefined) {
            try {
              litellmExtraParams = JSON.parse(value);
            } catch (error) {
              toast.fromError(
                i18n.t("addModel.handleAddModelSubmit.failedToParseExtraParams", { error: String(error) }),
              );
              throw new Error("Failed to parse litellm_extra_params: " + error);
            }
            if ("litellm_credential_name" in litellmExtraParams && formValues.litellm_credential_name) {
              delete litellmExtraParams.litellm_credential_name;
            }
            for (const [key, value] of Object.entries(litellmExtraParams)) {
              litellmParamsObj[key] = value;
            }
          }
        } else if (key == "model_info_params") {
          let modelInfoParams = {};
          if (value && value != undefined) {
            try {
              modelInfoParams = JSON.parse(value);
            } catch (error) {
              toast.fromError(
                i18n.t("addModel.handleAddModelSubmit.failedToParseExtraParams", { error: String(error) }),
              );
              throw new Error("Failed to parse litellm_extra_params: " + error);
            }
            for (const [key, value] of Object.entries(modelInfoParams)) {
              modelInfoObj[key] = value;
            }
          }
        }

        // Handle the pricing fields
        else if (
          key === "input_cost_per_token" ||
          key === "output_cost_per_token" ||
          key === "input_cost_per_second" ||
          key === "cache_read_input_token_cost" ||
          key === "cache_creation_input_token_cost" ||
          key === "cache_creation_input_token_cost_above_1hr"
        ) {
          if (value !== undefined && value !== null && value !== "") {
            litellmParamsObj[key] = Number(value);
          }
          continue;
        }

        // Handle the PTU flat-cost fields (attributed to the team via model_info)
        else if (key === "ptu_count" || key === "cost_per_ptu_per_hour") {
          if (value !== undefined && value !== null && value !== "") {
            modelInfoObj[key] = Number(value);
          }
          continue;
        }

        // Handle the PTU effective window (DatePicker dayjs value -> ISO 8601 UTC string)
        else if (key === "ptu_effective_from" || key === "ptu_effective_to") {
          const iso = ptuPickerToUtcIso(value);
          if (iso !== null) {
            modelInfoObj[key] = iso;
          }
          continue;
        }

        // Check if key is any of the specified API related keys
        else {
          // Add key-value pair to litellm_params dictionary
          litellmParamsObj[key] = value;
        }
      }

      deployments.push({ litellmParamsObj: { ...litellmParamsObj, ...currencyMarker }, modelInfoObj, modelName });
    }

    return deployments;
  } catch (error) {
    toast.fromError(i18n.t("addModel.handleAddModelSubmit.failedToCreateModel", { error: String(error) }));
  }
};

export const handleAddModelSubmit = async (values: any, accessToken: string, form: any, callback?: () => void) => {
  try {
    const deployments = await prepareModelAddRequest(values, accessToken, form);

    if (!deployments || deployments.length === 0) {
      return; // Exit if preparation failed or no deployments
    }

    // Create each deployment
    for (const deployment of deployments) {
      const { litellmParamsObj, modelInfoObj, modelName } = deployment;

      const new_model: Model = {
        model_name: modelName,
        litellm_params: litellmParamsObj,
        model_info: modelInfoObj,
      };

      await modelCreateCall(accessToken, new_model);
    }

    callback && callback();
    form.resetFields();
  } catch (error) {
    toast.fromError(i18n.t("addModel.handleAddModelSubmit.failedToAddModel", { error: String(error) }));
  }
};
