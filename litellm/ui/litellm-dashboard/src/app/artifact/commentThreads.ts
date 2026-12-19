import type { ArtifactComment } from "@/app/(dashboard)/artifacts/api";

export const MAX_COMMENT_CHARACTERS = 4000;
export const MAX_QUOTE_CHARACTERS = 2000;

export function unicodeLength(text: string): number {
  return Array.from(text).length;
}

export type CommentThread = { first: ArtifactComment; replies: ArtifactComment[] };

export function commentThreads(comments: readonly ArtifactComment[], showResolved: boolean): CommentThread[] {
  return comments
    .filter((comment) => comment.parent_id === null && (showResolved || !comment.resolved))
    .map((first) => ({ first, replies: comments.filter((reply) => reply.parent_id === first.comment_id) }));
}

export function openThreadCount(comments: readonly ArtifactComment[]): number {
  return comments.filter((comment) => comment.parent_id === null && !comment.resolved).length;
}

export function commentedPassages(comments: readonly ArtifactComment[], fingerprint: string) {
  return comments.flatMap((comment) =>
    comment.anchor && !comment.resolved && comment.anchor.content_hash === fingerprint
      ? [{ commentId: comment.comment_id, start: comment.anchor.start, end: comment.anchor.end }]
      : [],
  );
}

const AUTHOR_COLORS = ["#2563eb", "#db2777", "#16a34a", "#ea580c", "#7c3aed", "#0891b2", "#ca8a04", "#dc2626"];

export function authorColor(userId: string): string {
  let hash = 0;
  for (const character of userId) hash = (hash * 31 + character.charCodeAt(0)) >>> 0;
  return AUTHOR_COLORS[hash % AUTHOR_COLORS.length];
}

export function authorName(comment: Pick<ArtifactComment, "author_email" | "author_user_id">): string {
  return comment.author_email ?? comment.author_user_id;
}

export function initials(name: string): string {
  const words = name
    .split("@")[0]
    .split(/[^\p{L}\p{N}]+/u)
    .filter(Boolean);
  return (words.length > 1 ? words[0][0] + words[1][0] : (words[0] ?? name).slice(0, 2)).toUpperCase();
}

export function agentPrompt(url: string): string {
  return (
    `Read the open comments on the artifact at ${url} with litellm_list_artifact_comments. ` +
    "Apply them, republish the page with the same artifact_id, then resolve the threads you addressed " +
    "with litellm_resolve_artifact_comments."
  );
}
