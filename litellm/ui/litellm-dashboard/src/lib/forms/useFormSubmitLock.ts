"use client";

import { useCallback, useRef, useState } from "react";
import type { BaseSyntheticEvent } from "react";
import type { FieldValues, SubmitErrorHandler, SubmitHandler, UseFormReturn } from "react-hook-form";

export function useFormSubmitLock<
  TFieldValues extends FieldValues,
  TContext = unknown,
  TTransformedValues extends FieldValues = TFieldValues,
>(
  form: UseFormReturn<TFieldValues, TContext, TTransformedValues>,
  onValid: SubmitHandler<TTransformedValues>,
  onInvalid?: SubmitErrorHandler<TFieldValues>,
) {
  const lockedRef = useRef(false);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const onSubmit = useCallback(
    (event?: BaseSyntheticEvent) => {
      if (lockedRef.current) {
        event?.preventDefault();
        return;
      }
      lockedRef.current = true;
      setIsSubmitting(true);
      const submit = form.handleSubmit(onValid, onInvalid);
      return Promise.resolve(submit(event)).finally(() => {
        lockedRef.current = false;
        setIsSubmitting(false);
      });
    },
    [form, onValid, onInvalid],
  );

  return { isSubmitting, onSubmit };
}
