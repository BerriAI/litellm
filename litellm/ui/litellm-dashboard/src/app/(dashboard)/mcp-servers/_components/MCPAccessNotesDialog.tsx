"use client";

import { useId, useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";

const MAX_NOTES_LENGTH = 4000;

export function MCPAccessNotesDialog({
  title,
  description,
  notesLabel,
  submitLabel,
  saving,
  destructive,
  children,
  onClose,
  onSubmit,
}: {
  title: string;
  description: string;
  notesLabel: string;
  submitLabel: string;
  saving: boolean;
  destructive?: boolean;
  children?: React.ReactNode;
  onClose: () => void;
  onSubmit: (notes?: string) => void;
}) {
  const { t } = useTranslation();
  const notesId = useId();
  const [notes, setNotes] = useState("");
  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open && !saving) onClose();
      }}
    >
      <DialogContent showCloseButton={false}>
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription>{description}</DialogDescription>
        </DialogHeader>
        <form
          className="space-y-4"
          onSubmit={(event) => {
            event.preventDefault();
            if (!saving) onSubmit(notes.trim() || undefined);
          }}
        >
          {children}
          <div className="space-y-2">
            <label htmlFor={notesId} className="text-sm font-medium">
              {notesLabel}
            </label>
            <Textarea
              id={notesId}
              value={notes}
              onChange={(event) => setNotes(event.target.value)}
              maxLength={MAX_NOTES_LENGTH}
              disabled={saving}
            />
          </div>
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose} disabled={saving}>
              {t("mcpServers.selfServe.cancel")}
            </Button>
            <Button type="submit" variant={destructive ? "destructive" : "default"} disabled={saving}>
              {saving ? t("mcpServers.selfServe.sending") : submitLabel}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
