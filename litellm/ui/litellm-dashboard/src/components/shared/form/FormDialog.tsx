"use client";

import * as React from "react";

import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";

export interface FormDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: React.ReactNode;
  description?: React.ReactNode;
  isSubmitting?: boolean;
  onReset?: () => void;
  keepFocusOnButtonPress?: boolean;
  contentClassName?: string;
  titleClassName?: string;
  children: React.ReactNode;
}

export function FormDialog({
  open,
  onOpenChange,
  title,
  description,
  isSubmitting = false,
  onReset,
  keepFocusOnButtonPress = false,
  contentClassName,
  titleClassName,
  children,
}: FormDialogProps) {
  const handleOpenChange = (nextOpen: boolean) => {
    if (!nextOpen && isSubmitting) return;
    if (!nextOpen) {
      onReset?.();
    }
    onOpenChange(nextOpen);
  };

  const handleMouseDown = (event: React.MouseEvent<HTMLElement>) => {
    if (keepFocusOnButtonPress && event.target instanceof Element && event.target.closest("button")) {
      event.preventDefault();
    }
  };

  return (
    <Dialog open={open} disablePointerDismissal={isSubmitting} onOpenChange={handleOpenChange}>
      <DialogContent showCloseButton={!isSubmitting} className={contentClassName} onMouseDown={handleMouseDown}>
        <DialogHeader>
          <DialogTitle className={titleClassName}>{title}</DialogTitle>
          {description !== undefined && <DialogDescription>{description}</DialogDescription>}
        </DialogHeader>
        {children}
      </DialogContent>
    </Dialog>
  );
}
