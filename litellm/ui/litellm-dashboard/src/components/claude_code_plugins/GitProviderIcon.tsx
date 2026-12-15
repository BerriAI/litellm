import React from "react";
import { cn } from "@/lib/cva.config";

export type GitProvider = "github" | "gitlab";

export const detectGitProvider = (
  rawUrl?: string | null,
  gitHost?: "github" | "gitlab" | "" | null,
): GitProvider | null => {
  if (gitHost === "github" || gitHost === "gitlab") return gitHost;
  const trimmed = rawUrl?.trim();
  if (!trimmed) return null;
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return null;
  }
  const host = parsed.hostname.toLowerCase();
  if (host === "github.com" || host === "www.github.com" || host.includes("github")) return "github";
  if (host === "gitlab.com" || host === "www.gitlab.com" || host.includes("gitlab")) return "gitlab";
  if (/\/-\/(?:tree|blob)(?:\/|$)/.test(parsed.pathname)) return "gitlab";
  return null;
};

export const gitProviderLabel = (provider: GitProvider): string => (provider === "github" ? "GitHub" : "GitLab");

export function GitProviderIcon({ provider, className }: { provider: GitProvider; className?: string }) {
  if (provider === "github") {
    return (
      <svg
        role="img"
        aria-label="GitHub"
        viewBox="0 0 24 24"
        fill="currentColor"
        className={cn("size-4 shrink-0 text-foreground", className)}
      >
        <path
          fillRule="evenodd"
          clipRule="evenodd"
          d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0 0 22 12.017C22 6.484 17.522 2 12 2Z"
        />
      </svg>
    );
  }
  return (
    <svg role="img" aria-label="GitLab" viewBox="0 0 24 24" className={cn("size-4 shrink-0", className)}>
      <path
        fill="#E24329"
        d="M22.65 14.39 12 22.13 1.35 14.39a.84.84 0 0 1-.3-.94l1.22-3.78 2.44-7.51A.42.42 0 0 1 4.82 2a.43.43 0 0 1 .58 0 .42.42 0 0 1 .11.18l2.44 7.49h8.1l2.44-7.51A.42.42 0 0 1 18.6 2a.43.43 0 0 1 .58 0 .42.42 0 0 1 .11.18l2.44 7.51L23 13.45a.84.84 0 0 1-.35.94Z"
      />
      <path fill="#FC6D26" d="m12 22.13 4.05-12.46H7.95L12 22.13Z" />
      <path fill="#FCA326" d="M12 22.13 7.95 9.67H2.27L12 22.13Zm0 0 4.05-12.46h5.68L12 22.13Z" />
    </svg>
  );
}
