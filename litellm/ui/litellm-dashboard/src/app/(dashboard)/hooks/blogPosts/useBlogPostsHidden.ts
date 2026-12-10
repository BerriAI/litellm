import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { useDisableBlogPosts } from "@/app/(dashboard)/hooks/useDisableBlogPosts";

export function useBlogPostsHidden(): boolean {
  const hiddenInThisBrowser = useDisableBlogPosts();
  const { data, isFetched } = useUISettings();
  return hiddenInThisBrowser || !isFetched || data?.values?.disable_blog_posts === true;
}
