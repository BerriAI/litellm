"""
Code coverage test to ensure all provider folders are documented.

This script validates that:
1. Every provider folder in litellm/llms/ has a corresponding entry in provider_endpoints_support.json
2. Every provider in litellm/llms/openai_like/providers.json is documented in provider_endpoints_support.json
3. Every docs.litellm.ai "url" in provider_endpoints_support.json points to a page that exists in litellm-docs
"""

import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Final, List, Mapping, Set, Tuple, TypedDict

DOCS_URL_PREFIX: Final = "https://docs.litellm.ai/docs/"
DOCS_CHECKOUT_DIR: Final = Path("docs") / "my-website" / "docs"
FRONT_MATTER_FIELD_PATTERN: Final = re.compile(r"^(slug|id):\s*(.+)$")


class ProviderEntry(TypedDict, total=False):
    display_name: str
    url: str
    endpoints: Mapping[str, bool]


class UndocumentedProviderError(Exception):
    """Raised when providers are found without documentation."""

    pass


# Special folders that should be excluded from validation
EXCLUDED_FOLDERS = {
    "__pycache__",
    "base_llm",
    "deprecated_providers",
    "custom_httpx",
    "pass_through",
    "openai_like",  # This is a generic handler, not a specific provider
    "aiohttp_openai",  # Internal implementation detail for async HTTP
    # Agent-harness configs for litellm.agent(), not LLM providers; documented under docs/harness
    "claude_code",
    "codex",
    "opencode",
    "pi",
    "deepagents",
    "tool_loop",
}


def get_repo_root() -> Path:
    """Get the repository root directory."""
    # Check if litellm directory exists in current working directory
    cwd = Path.cwd()
    if (cwd / "litellm").exists() and (cwd / "litellm").is_dir():
        # We're already at the repo root
        return cwd

    # Otherwise, navigate up from script location
    current = Path(__file__).resolve()
    # Navigate up from tests/code_coverage_tests/
    return current.parent.parent.parent


def get_llm_provider_folders() -> Set[str]:
    """Get all provider folder names from litellm/llms directory."""
    repo_root = get_repo_root()
    llms_dir = repo_root / "litellm" / "llms"

    if not llms_dir.exists():
        print(f"❌ ERROR: Could not find llms directory at {llms_dir}")
        sys.exit(1)

    folders = set()
    for item in llms_dir.iterdir():
        if item.is_dir() and item.name not in EXCLUDED_FOLDERS:
            folders.add(item.name)

    return folders


def load_provider_endpoints_file() -> Dict:
    """Load the provider_endpoints_support.json file."""
    repo_root = get_repo_root()
    file_path = repo_root / "provider_endpoints_support.json"

    if not file_path.exists():
        print(
            f"❌ ERROR: Could not find provider_endpoints_support.json at {file_path}"
        )
        sys.exit(1)

    with open(file_path, "r") as f:
        return json.load(f)


def get_openai_like_providers() -> Set[str]:
    """Get all provider names from litellm/llms/openai_like/providers.json."""
    repo_root = get_repo_root()
    providers_file = repo_root / "litellm" / "llms" / "openai_like" / "providers.json"

    if not providers_file.exists():
        print(
            f"⚠️  WARNING: Could not find openai_like/providers.json at {providers_file}"
        )
        return set()

    with open(providers_file, "r") as f:
        data = json.load(f)

    # Return all provider keys from the JSON
    return set(data.keys())


def get_documented_providers(data: Dict) -> Set[str]:
    """Get all provider slugs documented in provider_endpoints_support.json."""
    providers = data.get("providers", {})

    # Get all provider keys, including those with slashes
    documented = set()
    for provider_key in providers.keys():
        # For providers like "azure_ai/doc-intelligence", extract base name
        base_name = provider_key.split("/")[0]
        documented.add(base_name)
        # Also add the full key in case folder name matches exactly
        documented.add(provider_key)

    return documented


def _front_matter_field(line: str) -> Tuple[str, str] | None:
    match: Final = FRONT_MATTER_FIELD_PATTERN.match(line)
    if match is None:
        return None
    return match.group(1), match.group(2).strip().strip("\"'")


def _front_matter(text: str) -> Dict[str, str]:
    lines: Final = text.split("\n")
    if lines[0].strip() != "---" or "---" not in lines[1:]:
        return {}
    block: Final = lines[1 : lines.index("---", 1)]
    return dict(filter(None, map(_front_matter_field, block)))


def _doc_route(docs_dir: Path, doc: Path) -> str:
    """Return the path Docusaurus serves a doc at, relative to /docs/."""
    fields: Final = _front_matter(doc.read_text(encoding="utf-8"))
    slug: Final = fields.get("slug")
    if slug is not None and slug.startswith("/"):
        return slug.strip("/")
    parent: Final = doc.parent.relative_to(docs_dir).as_posix().strip(".")
    is_folder_page: Final = doc.stem.lower() in ("index", "readme", doc.parent.name.lower())
    name: Final = slug or ("" if is_folder_page else fields.get("id", doc.stem))
    return "/".join(filter(None, (parent, name.strip("/"))))


def get_docs_routes(docs_dir: Path) -> Set[str]:
    docs: Final = [*docs_dir.rglob("*.md"), *docs_dir.rglob("*.mdx")]
    return {_doc_route(docs_dir, doc) for doc in docs}


def _docs_page(url: str) -> str | None:
    if not url.startswith(DOCS_URL_PREFIX):
        return None
    return url[len(DOCS_URL_PREFIX) :].split("#")[0].split("?")[0].strip("/")


def get_dead_docs_urls(
    providers: Mapping[str, ProviderEntry], docs_dir: Path
) -> Dict[str, str]:
    """Return {provider_slug: url} for docs.litellm.ai urls that litellm-docs serves no page at."""
    routes: Final = get_docs_routes(docs_dir)
    urls: Final = {slug: entry.get("url", "") for slug, entry in providers.items()}
    return {
        slug: url
        for slug, url in urls.items()
        if _docs_page(url) is not None and _docs_page(url) not in routes
    }


def normalize_provider_name(folder_name: str) -> Set[str]:
    """
    Generate possible provider names that might match a folder.

    Some folders might have variations in the JSON:
    - github_copilot folder -> github_copilot provider
    - azure folder -> azure, azure_text, azure_ai providers
    """
    variations = {folder_name}

    # Add common variations
    if "_" in folder_name:
        # Try without underscores (though less common)
        variations.add(folder_name.replace("_", ""))

    return variations


def main():
    """Main function to validate provider documentation."""
    print("🔍 Checking that all providers are documented...")

    has_errors = False

    # Check 1: Provider folders in litellm/llms
    print("\n📁 Checking provider folders in litellm/llms/...")
    provider_folders = get_llm_provider_folders()
    print(f"✓ Found {len(provider_folders)} provider folders")

    # Check 2: OpenAI-like providers
    print("\n📋 Checking openai_like providers...")
    openai_like_providers = get_openai_like_providers()
    print(f"✓ Found {len(openai_like_providers)} openai_like providers")

    # Load the JSON file
    data = load_provider_endpoints_file()
    documented_providers = get_documented_providers(data)
    print(
        f"\n✓ Found {len(data.get('providers', {}))} provider entries in provider_endpoints_support.json"
    )

    # Check for undocumented folders
    undocumented_folders = []
    for folder in sorted(provider_folders):
        # Check if folder name or any variation is documented
        variations = normalize_provider_name(folder)
        if not any(var in documented_providers for var in variations):
            undocumented_folders.append(folder)

    # Check for undocumented openai_like providers
    undocumented_openai_like = []
    for provider in sorted(openai_like_providers):
        # Generate multiple possible variations of the provider name
        variations = {
            provider,  # Original name (e.g., "nano-gpt")
            provider.replace(
                "-", "_"
            ),  # Replace hyphens with underscores (e.g., "nano_gpt")
            provider.replace("-", ""),  # Remove hyphens (e.g., "nanogpt")
            provider.replace("_", ""),  # Remove underscores
        }

        # Special case mappings for known variations
        special_mappings = {
            "veniceai": "venice",
            "nano-gpt": "nanogpt",
        }
        if provider in special_mappings:
            variations.add(special_mappings[provider])

        # Check if any variation is documented
        if not any(var in documented_providers for var in variations):
            undocumented_openai_like.append(provider)

    # Collect all error messages
    error_messages: List[str] = []

    # Report errors for undocumented folders
    if undocumented_folders:
        has_errors = True
        error_msg = "\n❌ ERROR: The following provider folders are not documented:\n"
        error_msg += "=" * 70 + "\n"
        for folder in undocumented_folders:
            error_msg += f"  - litellm/llms/{folder}/\n"

        error_msg += "\n" + "=" * 70 + "\n"
        error_msg += f"\n💡 To fix: Add entries for these {len(undocumented_folders)} provider(s)\n"
        error_msg += (
            "   in the 'providers' section of provider_endpoints_support.json\n"
        )
        error_msg += "\nExample format (omit \"url\" until that docs page exists in litellm-docs):\n"
        error_msg += '  "providers": {\n'
        for folder in undocumented_folders[:3]:
            error_msg += f'    "{folder}": {{\n'
            error_msg += f'      "display_name": "{folder.replace("_", " ").title()} (`{folder}`)",\n'
            error_msg += (
                f'      "url": "https://docs.litellm.ai/docs/providers/{folder}",\n'
            )
            error_msg += '      "endpoints": {\n'
            error_msg += '        "chat_completions": true,\n'
            error_msg += '        "messages": true,\n'
            error_msg += '        "responses": true,\n'
            error_msg += '        "embeddings": false,\n'
            error_msg += "        ...\n"
            error_msg += "      }\n"
            error_msg += "    },\n"
        if len(undocumented_folders) > 3:
            error_msg += "    ...\n"
        error_msg += "  }\n"

        print(error_msg)
        error_messages.append(
            f"Found {len(undocumented_folders)} undocumented provider folders: {', '.join(undocumented_folders)}"
        )

    # Report errors for undocumented openai_like providers
    if undocumented_openai_like:
        has_errors = True
        error_msg = (
            "\n❌ ERROR: The following openai_like providers are not documented:\n"
        )
        error_msg += "=" * 70 + "\n"
        for provider in undocumented_openai_like:
            error_msg += f"  - {provider}\n"

        error_msg += "\n" + "=" * 70 + "\n"
        error_msg += f"\n💡 To fix: Add entries for these {len(undocumented_openai_like)} provider(s)\n"
        error_msg += (
            "   in the 'providers' section of provider_endpoints_support.json\n"
        )
        error_msg += "\nExample format (omit \"url\" until that docs page exists in litellm-docs):\n"
        error_msg += '  "providers": {\n'
        for provider in undocumented_openai_like[:3]:
            normalized = provider.replace("-", "_")
            error_msg += f'    "{normalized}": {{\n'
            error_msg += f'      "display_name": "{provider.replace("-", " ").replace("_", " ").title()} (`{normalized}`)",\n'
            error_msg += (
                f'      "url": "https://docs.litellm.ai/docs/providers/{normalized}",\n'
            )
            error_msg += '      "endpoints": {\n'
            error_msg += '        "chat_completions": true,\n'
            error_msg += '        "messages": true,\n'
            error_msg += '        "responses": true,\n'
            error_msg += '        "embeddings": false,\n'
            error_msg += "        ...\n"
            error_msg += "      }\n"
            error_msg += "    },\n"
        if len(undocumented_openai_like) > 3:
            error_msg += "    ...\n"
        error_msg += "  }\n"

        print(error_msg)
        error_messages.append(
            f"Found {len(undocumented_openai_like)} undocumented openai_like providers: {', '.join(undocumented_openai_like)}"
        )

    docs_dir: Final = get_repo_root() / DOCS_CHECKOUT_DIR
    if docs_dir.is_dir():
        dead_urls: Final = get_dead_docs_urls(data.get("providers", {}), docs_dir)
        if dead_urls:
            has_errors = True
            dead_lines: Final = [f"   - {slug}: {url}" for slug, url in sorted(dead_urls.items())]
            print("\nERROR: These provider urls have no page on docs.litellm.ai:")
            print("\n".join(dead_lines))
            print("\nPoint each url at an existing page, or remove the url until the page exists.")
            error_messages.append(
                f"Found {len(dead_urls)} provider urls with no docs page: {', '.join(sorted(dead_urls))}"
            )
        else:
            print("\nEvery docs.litellm.ai provider url points to an existing page")
    elif os.environ.get("CI"):
        has_errors = True
        error_messages.append(
            f"No litellm-docs checkout at {docs_dir}; check out BerriAI/litellm-docs into docs/my-website"
        )
    else:
        print(f"\nWARNING: Skipping the provider url check, no litellm-docs checkout at {docs_dir}")

    # Raise exception if there are any errors
    if has_errors:
        error_summary = " AND ".join(error_messages)
        raise UndocumentedProviderError(
            f"Provider documentation validation failed: {error_summary}"
        )

    print(f"\n✅ All {len(provider_folders)} provider folders are documented!")
    print(f"✅ All {len(openai_like_providers)} openai_like providers are documented!")
    print("\n🎉 All provider documentation checks passed!")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except UndocumentedProviderError as e:
        print(f"\n🚨 CRITICAL ERROR: {e}\n")
        sys.exit(1)
    except Exception as e:
        print(f"\n🚨 UNEXPECTED ERROR: {e}\n")
        import traceback

        traceback.print_exc()
        sys.exit(1)
