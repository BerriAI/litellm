import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { useDisableBlogPosts } from "@/app/(dashboard)/hooks/useDisableBlogPosts";
import { useControlPlane } from "@/contexts/ControlPlaneContext";

export function useBlogPostsHidden(): boolean {
  const hiddenInThisBrowser = useDisableBlogPosts();
  const controlPlane = useControlPlane();
  const { data } = useUISettings({ retryOnMount: false });
  if (hiddenInThisBrowser) return true;
  if (controlPlane) return false;
  return data === undefined || data.values?.disable_blog_posts === true;
}
