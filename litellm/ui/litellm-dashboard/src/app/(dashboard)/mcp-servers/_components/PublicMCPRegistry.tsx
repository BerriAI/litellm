import { useState, type FormEvent } from "react";
import { createApiClient } from "@/lib/http/client";
import { TRANSPORT } from "@/components/mcp_tools/types";
import { useInfiniteQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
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
  if (url.protocol === "https:" && !url.search && !url.hash && !url.username && !url.password) return value;
}

export function PublicMCPRegistry({ onSelect }: { onSelect: (server: DiscoverableMCPServer) => void }) {
  const { t } = useTranslation();
  const [draft, setDraft] = useState("");
  const [search, setSearch] = useState("");
  const query = useInfiniteQuery({
    queryKey: ["public-mcp-registry", search],
    initialPageParam: "",
    queryFn: async ({ pageParam, signal }): Promise<RegistryPage> => {
      return registryClient.get<RegistryPage>("", {
        query: { version: "latest", limit: 50, search: search || undefined, cursor: pageParam || undefined },
        signal,
        credentials: "omit",
        referrerPolicy: "no-referrer",
      });
    },
    getNextPageParam: (page) => page.metadata.nextCursor || undefined,
    retry: false,
    staleTime: 300_000,
  });
  const entries = [
    ...new Map(
      query.data?.pages.flatMap((page) => page.servers.map(({ server }) => [server.name, server] as const)),
    ).values(),
  ];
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
              {endpoint ? (
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() =>
                    onSelect({
                      name,
                      title,
                      description: server.description,
                      category: "",
                      transport: TRANSPORT.HTTP,
                      url: endpoint,
                      icon_url: icon,
                    })
                  }
                >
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
      {!query.isLoading && !query.isError && !entries.length && <p>{t("mcpServers.discovery.noServers")}</p>}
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
