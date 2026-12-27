import React, { useState, useMemo, useEffect } from "react";
import { Search } from "lucide-react";
import type { ParseKeys } from "i18next";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/cva.config";
import { fetchDiscoverableMCPServers } from "@/components/networking";
import { DiscoverableMCPServer, DiscoverMCPServersResponse, MCPServer } from "@/components/mcp_tools/types";
import { CatalogServers } from "./CatalogInstall/CatalogServers";
import { mcpLogoImg } from "./CreateMCPServer";
import { resolveLogoSrc } from "@/lib/assetPaths";
import { PROXY_ADMIN_TRANSPORTS } from "./mcpAccess";

const ALL_CATEGORIES = "All";
const CATEGORY_LABELS = new Map<string, ParseKeys>([
  ["Developer Tools", "mcpServers.discovery.categories.developerTools"],
  ["Communication", "mcpServers.discovery.categories.communication"],
  ["Databases", "mcpServers.discovery.categories.databases"],
  ["Productivity", "mcpServers.discovery.categories.productivity"],
  ["Search", "mcpServers.discovery.categories.search"],
  ["Web & Browser", "mcpServers.discovery.categories.webAndBrowser"],
  ["Cloud", "mcpServers.discovery.categories.cloud"],
  ["System", "mcpServers.discovery.categories.system"],
  ["Finance", "mcpServers.discovery.categories.finance"],
  ["E-Commerce", "mcpServers.discovery.categories.eCommerce"],
  ["Google Workspace", "mcpServers.discovery.categories.googleWorkspace"],
  ["Other", "mcpServers.discovery.otherCategory"],
]);

interface MCPDiscoveryProps {
  isVisible: boolean;
  onClose: () => void;
  onSelectServer: (server: DiscoverableMCPServer) => void;
  onCustomServer: () => void;
  accessToken: string | null;
  canInstall: boolean;
  remoteOnly?: boolean;
  existing: MCPServer[];
  accessGroups: string[];
  onInstalled: () => Promise<{ data?: MCPServer[] } | undefined>;
  onAddClient: (client: NonNullable<DiscoverableMCPServer["oauth_client"]>) => void;
}

const INITIAL_COLORS = [
  "bg-info",
  "bg-success",
  "bg-warning",
  "bg-destructive",
  "bg-violet-500",
  "bg-pink-500",
  "bg-info",
  "bg-lime-500",
];

function getInitialAvatar(name: string) {
  const initial = name.charAt(0).toUpperCase();
  const colorIndex = name.split("").reduce((acc, ch) => acc + ch.charCodeAt(0), 0) % INITIAL_COLORS.length;
  return { initial, backgroundClass: INITIAL_COLORS[colorIndex] };
}

const ServerLogo: React.FC<{ server: DiscoverableMCPServer }> = ({ server }) => {
  const avatar = getInitialAvatar(server.title || server.name);
  return (
    <>
      {server.icon_url ? (
        <img
          src={resolveLogoSrc(server.icon_url)}
          alt={server.title}
          className="mr-3 size-5 shrink-0 object-contain"
          onError={(e) => {
            const target = e.currentTarget;
            target.style.display = "none";
            const next = target.nextElementSibling as HTMLElement;
            if (next) next.style.display = "flex";
          }}
        />
      ) : null}
      <div
        className={cn(
          "mr-3 size-5 shrink-0 items-center justify-center rounded-sm text-[11px] font-semibold text-white",
          avatar.backgroundClass,
          server.icon_url ? "hidden" : "flex",
        )}
      >
        {avatar.initial}
      </div>
    </>
  );
};

const ServerLabel: React.FC<{ server: DiscoverableMCPServer }> = ({ server }) => (
  <>
    <ServerLogo server={server} />
    <span className="flex-1 truncate text-sm">{server.title || server.name}</span>
  </>
);

const MCPDiscovery: React.FC<MCPDiscoveryProps> = ({
  isVisible,
  onClose,
  onSelectServer,
  onCustomServer,
  accessToken,
  canInstall,
  remoteOnly,
  existing,
  accessGroups,
  onInstalled,
  onAddClient,
}) => {
  const { t } = useTranslation();
  const categoryLabel = (category: string) => {
    const key = CATEGORY_LABELS.get(category);
    return key ? t(key) : category;
  };
  const [servers, setServers] = useState<DiscoverableMCPServer[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [showProxyUrlWarning, setShowProxyUrlWarning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedCategory, setSelectedCategory] = useState(ALL_CATEGORIES);

  useEffect(() => {
    if (isVisible && accessToken) {
      setLoading(true);
      setError(null);
      fetchDiscoverableMCPServers(accessToken)
        .then((data: DiscoverMCPServersResponse) => {
          const offered = (data.servers || []).filter((s) => !remoteOnly || !PROXY_ADMIN_TRANSPORTS.has(s.transport));
          const used = new Set(offered.map((s) => s.category));
          setServers(offered);
          setCategories((data.categories || []).filter((category) => !remoteOnly || used.has(category)));
          setShowProxyUrlWarning(data.proxy_base_url_configured === false);
        })
        .catch((err: Error) => {
          setError(err.message || t("mcpServers.discovery.errors.loadFailed"));
        })
        .finally(() => {
          setLoading(false);
        });
    }
  }, [isVisible, accessToken, remoteOnly, t]);

  useEffect(() => {
    if (isVisible) {
      setSearchQuery("");
      setSelectedCategory(ALL_CATEGORIES);
    }
  }, [isVisible]);

  const filteredServers = useMemo(() => {
    let result = servers;
    if (selectedCategory !== ALL_CATEGORIES) {
      result = result.filter((s) => s.category === selectedCategory);
    }
    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase();
      result = result.filter(
        (s) =>
          s.name.toLowerCase().includes(q) ||
          s.title.toLowerCase().includes(q) ||
          s.description.toLowerCase().includes(q),
      );
    }
    return result;
  }, [servers, selectedCategory, searchQuery]);

  const groupedServers = useMemo(() => {
    const groups: Record<string, DiscoverableMCPServer[]> = {};
    for (const server of filteredServers) {
      const cat = server.category || "Other";
      if (!groups[cat]) groups[cat] = [];
      groups[cat].push(server);
    }
    return groups;
  }, [filteredServers]);

  const offersInstall = canInstall && servers.some((server) => server.one_click);
  const loaded = !loading && !error;

  return (
    <Dialog open={isVisible} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-[1000px]">
        <DialogHeader>
          <div className="flex items-center justify-between border-b border-border pb-4">
            <div className="flex items-center space-x-3">
              <img
                src={resolveLogoSrc(mcpLogoImg)}
                alt={t("mcpServers.discovery.logoAlt")}
                className="mr-2 size-5 object-contain"
              />
              <DialogTitle className="text-xl font-semibold">{t("mcpServers.discovery.title")}</DialogTitle>
            </div>
            <Button variant="link" size="sm" className="mr-8" onClick={onCustomServer}>
              {t("mcpServers.discovery.customServer")}
            </Button>
          </div>
        </DialogHeader>

        <div className="max-h-[70vh] overflow-y-auto">
          {/* Filter pills */}
          <div className="mb-3 flex flex-wrap gap-1.5">
            {[ALL_CATEGORIES, ...categories].map((cat) => {
              const isSelected = selectedCategory === cat;
              return (
                <Button
                  key={cat}
                  size="sm"
                  variant={isSelected ? "default" : "outline"}
                  onClick={() => setSelectedCategory(cat)}
                >
                  {cat === ALL_CATEGORIES ? t("mcpServers.discovery.allCategories") : categoryLabel(cat)}
                </Button>
              );
            })}
          </div>

          {/* Search */}
          <InputGroup className="mb-4 w-full">
            <InputGroupAddon>
              <Search className="size-4 text-muted-foreground" />
            </InputGroupAddon>
            <InputGroupInput
              placeholder={t("mcpServers.discovery.searchPlaceholder")}
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
          </InputGroup>

          {/* Loading skeleton */}
          {loading && (
            <div className="flex flex-col gap-1">
              {Array.from({ length: 8 }).map((_, i) => (
                <Skeleton key={i} className="h-9 rounded-md" />
              ))}
            </div>
          )}

          {error && (
            <div className="py-8 text-center text-muted-foreground">
              <p className="text-sm">{t("mcpServers.discovery.loadError", { error })}</p>
            </div>
          )}

          {!loading && !error && filteredServers.length === 0 && (
            <div className="py-8 text-center text-muted-foreground">
              <p className="text-sm">
                {t("mcpServers.discovery.noServers")}{" "}
                <Button variant="link" size="sm" onClick={onCustomServer}>
                  {t("mcpServers.discovery.addCustomServer")}
                </Button>
              </p>
            </div>
          )}

          {loaded && offersInstall && (
            <CatalogServers
              accessToken={accessToken}
              servers={filteredServers}
              existing={existing}
              accessGroups={accessGroups}
              showProxyUrlWarning={showProxyUrlWarning}
              renderLogo={(server) => <ServerLogo server={server} />}
              categoryLabel={categoryLabel}
              onInstalled={onInstalled}
              onOpenForm={onSelectServer}
              onAddClient={onAddClient}
            />
          )}

          {/* Server list grouped by category — 2 columns */}
          {loaded &&
            !offersInstall &&
            Object.entries(groupedServers).map(([category, categoryServers]) => (
              <div key={category} className="mb-4">
                <div className="mb-1 border-b border-border py-1.5 text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
                  {categoryLabel(category)}
                </div>
                <div className="grid grid-cols-2 gap-x-4">
                  {categoryServers.map((server) => {
                    return (
                      <button
                        type="button"
                        aria-label={server.title || server.name}
                        key={server.name}
                        onClick={() => onSelectServer(server)}
                        className="flex min-w-0 items-center rounded-md px-2.5 py-2 text-left transition-colors hover:bg-accent"
                      >
                        <ServerLabel server={server} />
                        <span aria-hidden className="ml-2 shrink-0 text-sm text-muted-foreground">
                          &#8250;
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
        </div>
      </DialogContent>
    </Dialog>
  );
};

export default MCPDiscovery;
