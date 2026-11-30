import { useEffect, useRef } from 'react';

import { Text } from './Text';

interface ConfirmDialogProps {
  open: boolean;
  title: string;
  message: string;
  confirmLabel: string;
  cancelLabel: string;
  onConfirm: () => void;
  onCancel: () => void;
}

/** A modal confirmation: focus moves in on open (to the safe choice) and returns to whatever
 * had it when the dialog closes; Escape cancels. */
export function ConfirmDialog(props: ConfirmDialogProps) {
  const { open, title, message, confirmLabel, cancelLabel, onConfirm, onCancel } = props;
  const cancelRef = useRef<HTMLButtonElement>(null);
  const trigger = useRef<Element | null>(null);

  useEffect(() => {
    if (!open) return undefined;
    trigger.current = document.activeElement;
    cancelRef.current?.focus();
    return () => {
      if (trigger.current instanceof HTMLElement) trigger.current.focus();
    };
  }, [open]);

  if (!open) return null;
  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title}
      onKeyDown={(event) => {
        if (event.key === 'Escape') onCancel();
      }}
    >
      <h2>
        <Text>{title}</Text>
      </h2>
      <p>
        <Text>{message}</Text>
      </p>
      <button type="button" ref={cancelRef} onClick={onCancel}>
        <Text>{cancelLabel}</Text>
      </button>
      <button type="button" onClick={onConfirm}>
        <Text>{confirmLabel}</Text>
      </button>
    </div>
  );
}
