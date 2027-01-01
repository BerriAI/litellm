"use client";

import * as React from "react";

import { cn } from "@/lib/cva.config";
import { Button } from "@/components/ui/button";
import { FormSubmitButton } from "./FormSubmitButton";

export interface FormFooterProps {
  isSubmitting: boolean;
  submitLabel: React.ReactNode;
  submittingLabel?: React.ReactNode;
  submitIcon?: React.ReactNode;
  submitDisabled?: boolean;
  submitTitle?: string;
  cancelLabel?: React.ReactNode;
  onCancel?: () => void;
  savedMessage?: React.ReactNode;
  bordered?: boolean;
  className?: string;
}

export function FormFooter({
  isSubmitting,
  submitLabel,
  submittingLabel,
  submitIcon,
  submitDisabled,
  submitTitle,
  cancelLabel,
  onCancel,
  savedMessage,
  bordered = false,
  className,
}: FormFooterProps) {
  return (
    <div
      className={cn("mt-6 flex items-center justify-end gap-2", bordered && "border-t border-border pt-4", className)}
    >
      {savedMessage && !isSubmitting ? (
        <span role="status" className="mr-auto text-sm text-muted-foreground">
          {savedMessage}
        </span>
      ) : null}
      {onCancel !== undefined && cancelLabel !== undefined ? (
        <Button type="button" variant="outline" onClick={onCancel} disabled={isSubmitting}>
          {cancelLabel}
        </Button>
      ) : null}
      <FormSubmitButton
        isSubmitting={isSubmitting}
        submittingLabel={submittingLabel}
        disabled={submitDisabled}
        title={submitTitle}
      >
        {!isSubmitting ? submitIcon : null}
        {submitLabel}
      </FormSubmitButton>
    </div>
  );
}
