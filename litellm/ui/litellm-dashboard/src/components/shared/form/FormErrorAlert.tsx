"use client";

import { AlertCircle } from "lucide-react";
import { Alert, AlertDescription } from "@/components/shared/Alert";

interface FormErrorAlertProps {
  message?: string | null;
  className?: string;
}

export function FormErrorAlert({ message, className }: FormErrorAlertProps) {
  if (!message) {
    return null;
  }

  return (
    <Alert variant="destructive" className={className}>
      <AlertCircle />
      <AlertDescription>{message}</AlertDescription>
    </Alert>
  );
}
