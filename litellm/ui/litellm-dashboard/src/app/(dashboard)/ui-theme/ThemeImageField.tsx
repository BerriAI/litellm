import React, { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { isUploadedThemeImage } from "@/contexts/ThemeContext";
import { toast } from "@/lib/toast";
import { readImagePreview, uploadThemeImage } from "./uploadThemeImage";

const UPLOAD_ACCEPT = "image/png,image/jpeg,image/gif,image/webp,image/x-icon,.ico";

interface ThemeImageFieldProps {
  id: string;
  label: string;
  hint: string;
  placeholder: string;
  value: string;
  accessToken: string;
  uploadsAvailable: boolean;
  disabled: boolean;
  onValueChange: (value: string, previewUrl: string | null) => void;
  onUploadingChange: (uploading: boolean) => void;
}

const ThemeImageField: React.FC<ThemeImageFieldProps> = ({
  id,
  label,
  hint,
  placeholder,
  value,
  accessToken,
  uploadsAvailable,
  disabled,
  onValueChange,
  onUploadingChange,
}) => {
  const { t } = useTranslation();
  const fileInput = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);
  const uploaded = isUploadedThemeImage(value);

  const handleFile = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    setUploading(true);
    onUploadingChange(true);
    try {
      const [reference, previewUrl] = await Promise.all([uploadThemeImage(accessToken, file), readImagePreview(file)]);
      onValueChange(reference, previewUrl);
      toast.success(t("uiTheme.settings.toasts.uploaded"));
    } catch (error) {
      toast.fromError(error);
    } finally {
      setUploading(false);
      onUploadingChange(false);
    }
  };

  return (
    <div>
      <Label htmlFor={id} className="mb-2">
        {label}
      </Label>
      <div className="flex items-center gap-2">
        {uploaded ? (
          <>
            <Input id={id} readOnly value={t("uiTheme.settings.upload.uploaded")} />
            <Button
              type="button"
              variant="outline"
              disabled={disabled || uploading}
              onClick={() => onValueChange("", null)}
            >
              {t("uiTheme.settings.upload.remove")}
            </Button>
          </>
        ) : (
          <Input
            id={id}
            placeholder={placeholder}
            value={value}
            disabled={uploading}
            onChange={(event) => onValueChange(event.target.value, event.target.value || null)}
          />
        )}
        {uploadsAvailable && (
          <>
            <input
              ref={fileInput}
              type="file"
              accept={UPLOAD_ACCEPT}
              className="hidden"
              aria-label={t("uiTheme.settings.upload.fileInputLabel", { field: label })}
              disabled={disabled || uploading}
              onChange={handleFile}
            />
            <Button
              type="button"
              variant="outline"
              disabled={disabled || uploading}
              onClick={() => fileInput.current?.click()}
            >
              {uploading && <UiLoadingSpinner className="size-4" />}
              {t("uiTheme.settings.upload.button")}
            </Button>
          </>
        )}
      </div>
      <p className="mt-1 text-xs text-muted-foreground">{hint}</p>
      {uploadsAvailable && <p className="text-xs text-muted-foreground">{t("uiTheme.settings.upload.hint")}</p>}
    </div>
  );
};

export default ThemeImageField;
