"use client";

import * as React from "react";
import { Button } from "@/components/ui/button";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";

export interface FormSubmitButtonProps extends Omit<React.ComponentProps<typeof Button>, "type"> {
  isSubmitting: boolean;
  submittingLabel?: React.ReactNode;
}

export function FormSubmitButton({
  isSubmitting,
  submittingLabel,
  disabled,
  children,
  ...props
}: FormSubmitButtonProps) {
  return (
    <Button type="submit" disabled={isSubmitting || disabled} aria-busy={isSubmitting} {...props}>
      {isSubmitting && <UiLoadingSpinner className="size-4" />}
      {isSubmitting && submittingLabel ? submittingLabel : children}
    </Button>
  );
}
