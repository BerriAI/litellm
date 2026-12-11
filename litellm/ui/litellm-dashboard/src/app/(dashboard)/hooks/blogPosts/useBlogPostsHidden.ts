import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { useDisableBlogPosts } from "@/app/(dashboard)/hooks/useDisableBlogPosts";

export function useBlogPostsHidden(): boolean {
  const hiddenInThisBrowser = useDisableBlogPosts();
  const { data } = useUISettings({ retryOnMount: false });
  return hiddenInThisBrowser || data === undefined || data.values?.disable_blog_posts === true;
}
