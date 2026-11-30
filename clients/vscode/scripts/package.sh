#!/bin/sh
set -eu

cd "$(dirname "$0")/.."

version="$(node -p "require('./package.json').version")"
out_dir="${LITELLM_VSIX_OUT:-../../dist}"
vsce="node_modules/.bin/vsce"

npm ci --ignore-scripts --no-audit --no-fund

if [ ! -x "$vsce" ]; then
    echo "@vscode/vsce is not installed. Add it to devDependencies with an exact version and commit the updated package-lock.json first." >&2
    exit 1
fi

npm run build
mkdir -p "$out_dir"
"$vsce" package --no-dependencies --out "$out_dir/litellm-vscode-$version.vsix"
