"use client";

import { ArrowUpRight, Layers2 } from "lucide-react";
import { useTranslation } from "react-i18next";

import type { Artifact } from "../api";
import { artifactViewerHref } from "../utils";
import { ArtifactCover } from "./ArtifactCover";
import styles from "./explore.module.css";

function ArtifactCard({ artifact, scope, lead }: { artifact: Artifact; scope: string; lead: boolean }) {
  const { t } = useTranslation();
  const owner = artifact.owner_user_email || artifact.owner_user_id;
  return (
    <a
      href={artifactViewerHref(artifact.artifact_id)}
      className={lead ? styles.lead : styles.card}
      aria-label={artifact.title}
    >
      <ArtifactCover artifact={artifact} scope={scope} collection="explore" />
      <div className={styles.caption}>
        <div>
          <h2>{artifact.title}</h2>
          <p>{owner}</p>
        </div>
        {lead && (
          <span className={styles.open}>
            {t("artifacts.browse.open")}
            <ArrowUpRight size={15} aria-hidden="true" />
          </span>
        )}
      </div>
    </a>
  );
}

export function ExploreGallery({
  artifacts,
  scope,
  loading,
  hasMore,
  searching,
}: {
  artifacts: Artifact[];
  scope: string;
  loading: boolean;
  hasMore: boolean;
  searching: boolean;
}) {
  const { t } = useTranslation();
  if (loading)
    return (
      <div className={styles.grid} aria-busy="true">
        {[0, 1, 2].map((i) => (
          <div key={i} className={styles.cover} />
        ))}
      </div>
    );
  if (!artifacts.length)
    return hasMore ? null : (
      <div role="status" className={styles.empty}>
        <Layers2 size={28} />
        <h2>{t(searching ? "artifacts.browse.noMatches" : "artifacts.browse.empty")}</h2>
        {!searching && <p>{t("artifacts.browse.emptyHint")}</p>}
      </div>
    );
  return (
    <div className={styles.grid}>
      {artifacts.map((artifact, index) => (
        <ArtifactCard key={artifact.artifact_id} artifact={artifact} scope={scope} lead={index === 0 && !searching} />
      ))}
    </div>
  );
}
