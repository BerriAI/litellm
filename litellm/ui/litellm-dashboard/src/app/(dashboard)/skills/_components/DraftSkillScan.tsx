import { useMutation } from "@tanstack/react-query";
import type { UseFormReturn } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { parseSkillImportSource, requiresBrowserRefConfirmation } from "@/components/claude_code_plugins/helpers";
import type { SkillFormValues } from "@/components/claude_code_plugins/skillForm";
import { scanDraftSkill } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { ScanReport } from "./SkillScanPanel";

export default function DraftSkillScan({
  form,
  accessToken,
}: {
  form: UseFormReturn<SkillFormValues>;
  accessToken: string;
}) {
  const { t } = useTranslation();
  const [mode, file, url, path, ref, skill, gitHost, accessTokenValue] = form.watch([
    "mode",
    "archiveFile",
    "url",
    "path",
    "ref",
    "skill",
    "gitHost",
    "accessToken",
  ]);
  const scan = useMutation({ mutationFn: (source: File | string) => scanDraftSkill(accessToken, source), gcTime: 0 });
  if (mode === "metadata") return null;
  if (mode === "register" || mode === "replace") {
    return <p className="text-sm text-muted-foreground">{t("skills.scanning.referenceHint")}</p>;
  }
  const imported = mode === "import" ? parseSkillImportSource(url, path, ref, { skill, gitHost }) : null;
  const selection =
    imported && !requiresBrowserRefConfirmation(imported.preview, ref)
      ? {
          ...imported.selection,
          ...(accessTokenValue.trim() ? { access_token: accessTokenValue.trim() } : {}),
        }
      : null;
  const source = mode === "upload" ? file : selection && JSON.stringify(selection);
  const current = Boolean(source) && scan.variables === source;
  const running = current && scan.isPending;
  return (
    <section aria-label={t("skills.scanning.title")} className="space-y-3">
      <Button
        type="button"
        variant="outline"
        disabled={!source || running}
        onClick={() => source && scan.mutate(source)}
      >
        {t(running ? "skills.scanning.running" : "skills.scanning.scan")}
      </Button>
      {current && scan.isError && (
        <p role="alert" className="text-sm text-destructive">
          {scan.error.message}
        </p>
      )}
      {current && scan.data && (
        <div aria-live="polite" className="space-y-2">
          {mode === "import" && <p className="text-xs text-muted-foreground">{t("skills.scanning.mutableSource")}</p>}
          <ScanReport report={scan.data} />
        </div>
      )}
    </section>
  );
}
