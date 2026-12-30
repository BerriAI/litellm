import React, { useId, useRef } from "react";
import { Paperclip } from "lucide-react";
import { useTranslation } from "react-i18next";
import { toast } from "@/lib/toast";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { CHAT_ATTACHMENT_ACCEPT, validateChatAttachment } from "./uploadValidation";

interface ChatImageUploadProps {
  chatUploadedImage: File | null;
  chatImagePreviewUrl: string | null;
  onImageUpload: (file: File) => void;
  onRemoveImage: () => void;
  disabled?: boolean;
  size?: "icon-xs" | "icon-sm";
}

const ChatImageUpload: React.FC<ChatImageUploadProps> = ({
  chatUploadedImage,
  onImageUpload,
  disabled = false,
  size = "icon-sm",
}) => {
  const { t } = useTranslation();
  const inputRef = useRef<HTMLInputElement>(null);
  const inputId = useId();

  if (chatUploadedImage) {
    return null;
  }

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) {
      return;
    }
    const result = validateChatAttachment(file, t);
    if (!result.ok) {
      toast.error(result.error);
      return;
    }
    onImageUpload(file);
  };

  return (
    <>
      <input
        id={inputId}
        ref={inputRef}
        type="file"
        accept={CHAT_ATTACHMENT_ACCEPT}
        className="sr-only"
        tabIndex={-1}
        disabled={disabled}
        onChange={handleFileChange}
      />
      <Tooltip>
        <TooltipTrigger
          render={
            <Button
              type="button"
              variant="ghost"
              size={size}
              disabled={disabled}
              aria-label={t("playground.chatUi.chatImageUpload.attach")}
              className="text-muted-foreground hover:text-foreground"
              onClick={() => inputRef.current?.click()}
            />
          }
        >
          <Paperclip className="size-4" />
        </TooltipTrigger>
        <TooltipContent>{t("playground.chatUi.chatImageUpload.attach")}</TooltipContent>
      </Tooltip>
    </>
  );
};

export default ChatImageUpload;
