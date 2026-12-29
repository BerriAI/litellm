import { useContext, useEffect, type ComponentProps, type ContextType, type ReactNode } from "react";
import { FormProvider, type UseFormReturn } from "react-hook-form";

import { MountedFormField, type MountedFormValues } from "@/components/common_components/MountedFormField";

import { LockableSection } from "./LockableSection";
import { groupOfField } from "./mcpAccess";
import { McpValidationContext } from "./schema";

export const McpFormField = (props: ComponentProps<typeof MountedFormField>) => {
  const registerValidation = useContext(McpValidationContext);
  const name = typeof props.name === "string" ? props.name : props.name.join(".");
  const { validate, ...rules } = props.rules ?? {};
  useEffect(() => (validate ? registerValidation?.(name, validate) : undefined), [name, registerValidation, validate]);
  return (
    <LockableSection group={groupOfField(name)} className={props.className}>
      <MountedFormField {...props} rules={registerValidation ? rules : props.rules} />
    </LockableSection>
  );
};

export const McpFormProvider = ({
  form,
  registerValidation,
  children,
}: {
  form: UseFormReturn<MountedFormValues>;
  registerValidation: NonNullable<ContextType<typeof McpValidationContext>>;
  children: ReactNode;
}) => (
  <McpValidationContext.Provider value={registerValidation}>
    <FormProvider {...form}>{children}</FormProvider>
  </McpValidationContext.Provider>
);
