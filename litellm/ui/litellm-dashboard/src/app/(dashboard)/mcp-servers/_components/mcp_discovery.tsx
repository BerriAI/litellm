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
import { DiscoverableMCPServer, DiscoverMCPServersResponse } from "@/components/mcp_tools/types";
import { mcpLogoImg } from "./CreateMCPServer";
import { resolveLogoSrc } from "@/lib/assetPaths";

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
  stdioEnabled?: boolean;
  onClose: () => void;
  onSelectServer: (server: DiscoverableMCPServer) => void;
  onCustomServer: () => void;
  accessToken: string | null;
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

const MCPDiscovery: React.FC<MCPDiscoveryProps> = ({
  isVisible,
  stdioEnabled = true,
  onClose,
  onSelectServer,
  onCustomServer,
  accessToken,
}) => {
  const { t } = useTranslation();
  const categoryLabel = (category: string) => {
    const key = CATEGORY_LABELS.get(category);
    return key ? t(key) : category;
  };
  const [servers, setServers] = useState<DiscoverableMCPServer[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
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
      setSearchQuery("");
      setSelectedCategory(ALL_CATEGORIES);
    }
  }, [isVisible]);

  const visiblePresets = useMemo(() => {
    const presets = servers.map((server) =>
      !stdioEnabled && server.transport === "stdio" && server.http_setup_url
        ? { ...server, transport: "http", self_hosted: true }
        : server,
    );
    return stdioEnabled || searchQuery.trim() ? presets : presets.filter((server) => server.transport !== "stdio");
  }, [servers, stdioEnabled, searchQuery]);
  const visibleCategories = categories.filter((category) =>
    visiblePresets.some((server) => server.category === category),
  );
  const activeCategory = visibleCategories.includes(selectedCategory) ? selectedCategory : ALL_CATEGORIES;

  const filteredServers = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    return visiblePresets.filter((server) => {
      const inCategory = activeCategory === ALL_CATEGORIES || server.category === activeCategory;
      const matchesQuery = [server.name, server.title, server.description].some((value) =>
        value.toLowerCase().includes(query),
      );
      return inCategory && matchesQuery;
    });
  }, [visiblePresets, activeCategory, searchQuery]);

  const groupedServers = useMemo(() => {
    const groups: Record<string, DiscoverableMCPServer[]> = {};
    for (const server of filteredServers) {
      const cat = server.category || "Other";
      if (!groups[cat]) groups[cat] = [];
      groups[cat].push(server);
    }
    return groups;
  }, [filteredServers]);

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
            {[ALL_CATEGORIES, ...visibleCategories].map((cat) => {
              const isSelected = activeCategory === cat;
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
                <div className="mb-1 border-b border-border py-1.5 text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
                  {categoryLabel(category)}
                </div>
                <div className="grid gap-x-4 sm:grid-cols-2">
                  {categoryServers.map((server) => {
                    const unavailable = server.transport === "stdio" && !stdioEnabled;
                    const setupLabel = server.self_hosted
                      ? t("mcpServers.discovery.needsEndpoint")
                      : t("mcpServers.discovery.manualSetup");
                    const avatar = getInitialAvatar(server.title || server.name);
                    return (
                      <button
                        type="button"
                        disabled={unavailable}
                        aria-label={server.title || server.name}
                        title={unavailable ? t("mcpServers.stdioAvailability.disabledMessage") : undefined}
                        key={server.name}
                        onClick={() => onSelectServer(server)}
                        className="flex min-w-0 items-center rounded-md px-2.5 py-2 text-left transition-colors enabled:hover:bg-accent disabled:text-muted-foreground"
                      >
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
                        <span className="flex-1 truncate text-sm">{server.title || server.name}</span>
                        {unavailable || server.self_hosted || server.manual_setup ? (
                          <span className="ml-2 shrink-0 text-xs text-muted-foreground">
                            {unavailable ? t("mcpServers.discovery.requiresStdio") : setupLabel}
                          </span>
                        ) : (
                          <span aria-hidden className="ml-2 shrink-0 text-sm text-muted-foreground">
                            &#8250;
                          </span>
                        )}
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
