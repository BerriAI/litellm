import React, { useState, useMemo, useEffect } from "react";
import { Search } from "lucide-react";
import type { ParseKeys } from "i18next";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/cva.config";
import { fetchDiscoverableMCPServers } from "@/components/networking";
import { DiscoverableMCPServer, DiscoverMCPServersResponse } from "@/components/mcp_tools/types";
import { resolveLogoSrc } from "@/lib/assetPaths";
import { CatalogInstallBar } from "./CatalogInstall/CatalogInstallBar";
import { isOneClick, toggled } from "./CatalogInstall/request";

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
  ["Other", "mcpServers.discovery.otherCategory"],
]);

interface MCPDiscoveryProps {
  isVisible: boolean;
  onClose: () => void;
  onSelectServer: (server: DiscoverableMCPServer) => void;
  onCustomServer: () => void;
  onInstalled: () => void;
  availableAccessGroups: string[];
  initialQuery?: string;
  accessToken: string | null;
  canInstall: boolean;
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

const titleId = (server: DiscoverableMCPServer) => `mcp-catalog-${server.name}`;

const ServerLabel: React.FC<{ server: DiscoverableMCPServer }> = ({ server }) => {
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
      <span id={titleId(server)} className="flex-1 truncate text-sm">
        {server.title || server.name}
      </span>
    </>
  );
};

interface CategoryToggleProps {
  category: string;
  names: string[];
  selected: ReadonlySet<string>;
  onChange: (selected: ReadonlySet<string>) => void;
}

const CategoryToggle: React.FC<CategoryToggleProps> = ({ category, names, selected, onChange }) => {
  const { t } = useTranslation();
  if (names.length === 0) return null;
  const allSelected = names.every((name) => selected.has(name));
  return (
    <Button
      variant="link"
      size="xs"
      aria-label={t(allSelected ? "mcpServers.discovery.clearCategory" : "mcpServers.discovery.selectCategory", {
        category,
      })}
      onClick={() => onChange(toggled(selected, names, !allSelected))}
    >
      {allSelected ? t("mcpServers.discovery.clear") : t("mcpServers.discovery.selectAll")}
    </Button>
  );
};

const MCPDiscovery: React.FC<MCPDiscoveryProps> = ({
  isVisible,
  onClose,
  onSelectServer,
  onCustomServer,
  onInstalled,
  availableAccessGroups,
  initialQuery = "",
  accessToken,
  canInstall,
}) => {
  const { t } = useTranslation();
  const canTick = (server: DiscoverableMCPServer) => canInstall && isOneClick(server);
  const categoryLabel = (category: string) => {
    const key = CATEGORY_LABELS.get(category);
    return key ? t(key) : category;
  };
  const [servers, setServers] = useState<DiscoverableMCPServer[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const [isAdding, setIsAdding] = useState(false);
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
          setServers(
            (data.servers || []).map((server) =>
              server.oauth_client && data.oauth_callback_url
                ? { ...server, oauth_client: { ...server.oauth_client, redirect_uri: data.oauth_callback_url } }
                : server,
            ),
          );
          setCategories(data.categories || []);
          setShowProxyUrlWarning(data.proxy_base_url_configured === false);
        })
        .catch((err: Error) => {
          setError(err.message || t("mcpServers.discovery.errors.loadFailed"));
        })
        .finally(() => {
          setLoading(false);
        });
    }
  }, [isVisible, accessToken, t]);

  useEffect(() => {
    if (isVisible) {
      setSearchQuery(initialQuery);
      setSelectedCategory(ALL_CATEGORIES);
    }
  }, [isVisible, initialQuery]);

  const filteredServers = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    return servers.filter((server) => {
      const inCategory = selectedCategory === ALL_CATEGORIES || server.category === selectedCategory;
      const matchesQuery = [server.name, server.title, server.description].some((value) =>
        value.toLowerCase().includes(query),
      );
      return inCategory && matchesQuery;
    });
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

  const handleClose = () => {
    setSelected(new Set());
    onClose();
  };

  return (
    <Dialog open={isVisible || isAdding} onOpenChange={(open) => !open && !isAdding && handleClose()}>
      <DialogContent className="flex max-h-[95vh] flex-col overflow-y-auto sm:max-w-[1000px]">
        <DialogHeader>
          <div className="flex items-center justify-between border-b border-border pb-4">
            <div className="flex items-center space-x-3">
              <DialogTitle className="text-xl font-semibold">{t("mcpServers.discovery.title")}</DialogTitle>
            </div>
            <Button variant="link" size="sm" className="mr-8" disabled={isAdding} onClick={onCustomServer}>
              {t("mcpServers.discovery.customServer")}
            </Button>
          </div>
        </DialogHeader>

        <div className="max-h-[65vh] min-h-48 overflow-y-auto" inert={isAdding}>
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

          {/* Server list grouped by category — 2 columns */}
          {!loading &&
            !error &&
            Object.entries(groupedServers).map(([category, categoryServers]) => (
              <div key={category} className="mb-4">
                <div className="mb-1 flex items-center justify-between border-b border-border py-1.5">
                  <span className="text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
                    {categoryLabel(category)}
                  </span>
                  <CategoryToggle
                    category={categoryLabel(category)}
                    names={categoryServers.filter(canTick).map((server) => server.name)}
                    selected={selected}
                    onChange={setSelected}
                  />
                </div>
                <div className="grid gap-x-4 sm:grid-cols-2">
                  {categoryServers.map((server) => {
                    const title = server.title || server.name;
                    if (!canTick(server)) {
                      return (
                        <button
                          type="button"
                          aria-label={title}
                          key={server.name}
                          onClick={() => onSelectServer(server)}
                          className="flex min-w-0 items-center rounded-md px-2.5 py-2 text-left transition-colors hover:bg-accent"
                        >
                          <ServerLabel server={server} />
                          {server.self_hosted ? (
                            <span className="ml-2 shrink-0 text-xs text-muted-foreground">
                              {t("mcpServers.discovery.needsEndpoint")}
                            </span>
                          ) : (
                            <span aria-hidden className="ml-2 shrink-0 text-sm text-muted-foreground">
                              &#8250;
                            </span>
                          )}
                        </button>
                      );
                    }
                    return (
                      <div
                        key={server.name}
                        className="flex min-w-0 items-center rounded-md px-2.5 transition-colors hover:bg-accent"
                      >
                        <label className="flex min-w-0 flex-1 cursor-pointer items-center py-2">
                          <Checkbox
                            className="mr-3"
                            aria-labelledby={titleId(server)}
                            checked={selected.has(server.name)}
                            onCheckedChange={(checked) => setSelected(toggled(selected, [server.name], checked))}
                          />
                          <ServerLabel server={server} />
                          {server.oauth_client && (
                            <span className="ml-2 shrink-0 text-xs text-muted-foreground">
                              {t("mcpServers.discovery.needsClient")}
                            </span>
                          )}
                        </label>
                        <Button
                          variant="link"
                          size="xs"
                          aria-label={t("mcpServers.discovery.configureServer", { server: title })}
                          onClick={() => onSelectServer(server)}
                        >
                          {t("mcpServers.discovery.configure")}
                        </Button>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
        </div>
        {accessToken && (
          <CatalogInstallBar
            accessToken={accessToken}
            selected={selected}
            onSelectedChange={setSelected}
            isAdding={isAdding}
            onAddingChange={setIsAdding}
            availableAccessGroups={availableAccessGroups}
            showProxyUrlWarning={showProxyUrlWarning}
            onInstalled={onInstalled}
            onClose={handleClose}
          />
        )}
      </DialogContent>
    </Dialog>
  );
};

export default MCPDiscovery;
