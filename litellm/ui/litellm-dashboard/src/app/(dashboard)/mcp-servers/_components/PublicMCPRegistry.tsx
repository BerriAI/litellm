import { useState, type FormEvent } from "react";
import { createApiClient } from "@/lib/http/client";
import { TRANSPORT } from "@/components/mcp_tools/types";
import { useInfiniteQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";

const registry = "https://registry.modelcontextprotocol.io/v0.1/servers";
const registryClient = createApiClient({ getBaseUrl: () => registry });

interface RegistryEntry {
  name: string;
  title?: string;
  description: string;
  icons?: { src: string }[];
  remotes?: { type: string; url: string }[];
}

interface RegistryPage {
  servers: { server: RegistryEntry }[];
  metadata: { nextCursor?: string };
}

function staticHttpsUrl(value?: string) {
  if (!value || /[{}]/.test(value) || !URL.canParse(value)) return;
  const url = new URL(value);
  const hasCredentials = url.username || url.password;
  if (hasCredentials || url.search || url.hash) return;
  return url.protocol === "https:" ? value : undefined;
}

interface RegistrySearchProps {
  initialQuery: string;
  presets: readonly DiscoverableMCPServer[];
  onSelect: (server: DiscoverableMCPServer) => void;
}

export function PublicMCPRegistry({ initialQuery, presets, onSelect }: RegistrySearchProps) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button type="button" variant="link" size="sm" onClick={() => setOpen(true)}>
        {initialQuery.trim()
          ? t("mcpServers.directory.searchFor", { query: initialQuery.trim() })
          : t("mcpServers.directory.browse")}
      </Button>
      {open && (
        <Dialog open onOpenChange={setOpen}>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>{t("mcpServers.directory.name")}</DialogTitle>
            </DialogHeader>
            <RegistryResults initialQuery={initialQuery.trim()} presets={presets} onSelect={onSelect} />
          </DialogContent>
        </Dialog>
      )}
    </>
  );
}

function RegistryResults({ initialQuery, presets, onSelect }: RegistrySearchProps) {
  const { t } = useTranslation();
  const [draft, setDraft] = useState(initialQuery);
  const [search, setSearch] = useState(initialQuery);
  const registryQuery = {
    queryKey: ["public-mcp-registry", search],
    initialPageParam: "",
    queryFn: ({ pageParam, signal }: { pageParam: string; signal: AbortSignal }) => {
      const options = {
        query: { version: "latest", limit: 50, search: search || undefined, cursor: pageParam || undefined },
        signal,
        credentials: "omit",
        referrerPolicy: "no-referrer",
      } as const;
      return registryClient.get<RegistryPage>("", options);
    },
    getNextPageParam: (page: RegistryPage) => page.metadata.nextCursor || undefined,
    retry: false,
    staleTime: 300_000,
  };
  const query = useInfiniteQuery(registryQuery);
  const entries = [
    ...new Map(
      query.data?.pages.flatMap((page) => page.servers.map(({ server }) => [server.name, server] as const)),
    ).values(),
  ];
  const empty = !query.isLoading && !query.isError && entries.length === 0;
  const submit = (e: FormEvent) => {
    e.preventDefault();
    setSearch(draft.trim());
  };
  return (
    <div className="space-y-3">
      <p className="text-sm text-muted-foreground">{t("mcpServers.directory.hint")}</p>
      <form className="flex gap-2" onSubmit={submit}>
        <Input
          aria-label={t("mcpServers.directory.search")}
          placeholder={t("mcpServers.directory.search")}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
        />
        <Button type="submit" variant="outline">
          {t("mcpServers.directory.searchAction")}
        </Button>
      </form>
      <div className="max-h-[52vh] divide-y overflow-y-auto">
        {entries.map((server) => {
          const endpoint = server.remotes
            ?.filter((remote) => remote.type === "streamable-http")
            .map((remote) => staticHttpsUrl(remote.url))
            .find(Boolean);
          const name = server.name.split("/").at(-1) || server.name;
          const title = server.title || name;
          const icon = staticHttpsUrl(server.icons?.[0]?.src);
          const bundled = endpoint && presets.find((server) => server.url === endpoint);
          const preset: DiscoverableMCPServer | undefined = endpoint
            ? bundled || {
                name,
                title,
                description: server.description,
                category: "",
                transport: TRANSPORT.HTTP,
                url: endpoint,
                icon_url: icon,
              }
            : undefined;
          return (
            <div key={server.name} className="flex items-center gap-3 py-2">
              {icon ? (
                <img
                  referrerPolicy="no-referrer"
                  loading="lazy"
                  src={icon}
                  alt=""
                  className="size-6 shrink-0 object-contain"
                />
              ) : (
                <span className="size-6 shrink-0 text-center text-muted-foreground">{title.charAt(0)}</span>
              )}
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium">{title}</p>
                <p className="truncate text-xs text-muted-foreground">{server.name}</p>
                <p className="line-clamp-2 text-xs text-muted-foreground">{server.description}</p>
              </div>
              {preset ? (
                <Button size="sm" variant="outline" onClick={() => onSelect(preset)}>
                  {t("mcpServers.directory.configure")}
                </Button>
              ) : (
                <a
                  className="text-xs underline"
                  href={registry + "/" + encodeURIComponent(server.name) + "/versions/latest"}
                  target="_blank"
                  rel="noreferrer"
                >
                  {t("mcpServers.directory.metadata")}
                </a>
              )}
            </div>
          );
        })}
      </div>
      {query.isLoading && <p role="status">{t("mcpServers.servers.loading")}</p>}
      {empty && <p>{t("mcpServers.discovery.noServers")}</p>}
      {query.isError && (
        <div role="alert" className="flex items-center gap-2 text-sm">
          {t("mcpServers.directory.failed")}
          <Button
            variant="outline"
            size="sm"
            onClick={() => void (query.isFetchNextPageError ? query.fetchNextPage() : query.refetch())}
          >
            {t("mcpServers.directory.retry")}
          </Button>
        </div>
      )}
      {query.hasNextPage && !query.isFetchNextPageError && (
        <Button
          variant="outline"
          size="sm"
          disabled={query.isFetchingNextPage}
          onClick={() => void query.fetchNextPage()}
        >
          {t("mcpServers.directory.more")}
        </Button>
      )}
    </div>
  );
}
