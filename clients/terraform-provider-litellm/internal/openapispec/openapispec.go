// Package openapispec reads the admin OpenAPI document (console/openapi/admin.json) for the tests:
// it is the one source the schema and mapping checks compare the provider against.
package openapispec

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const adminPrefix = "/admin/v1"

// Doc is a loaded OpenAPI document.
type Doc struct {
	raw map[string]any
}

// LoadAdmin finds console/openapi/admin.json above the working directory and loads it.
func LoadAdmin() (*Doc, error) {
	dir, err := os.Getwd()
	if err != nil {
		return nil, err
	}
	for {
		candidate := filepath.Join(dir, "console", "openapi", "admin.json")
		if data, err := os.ReadFile(candidate); err == nil {
			var raw map[string]any
			if err := json.Unmarshal(data, &raw); err != nil {
				return nil, fmt.Errorf("%s: %w", candidate, err)
			}
			return &Doc{raw: raw}, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return nil, fmt.Errorf("console/openapi/admin.json not found above the working directory")
		}
		dir = parent
	}
}

func (d *Doc) operation(method, path string) (map[string]any, bool) {
	paths, _ := d.raw["paths"].(map[string]any)
	item, _ := paths[adminPrefix+path].(map[string]any)
	op, ok := item[strings.ToLower(method)].(map[string]any)
	return op, ok
}

// HasOperation reports whether the document defines `method` on `path` (without /admin/v1).
func (d *Doc) HasOperation(method, path string) bool {
	_, ok := d.operation(method, path)
	return ok
}

// HasPathContaining reports whether any path contains `fragment`.
func (d *Doc) HasPathContaining(fragment string) bool {
	paths, _ := d.raw["paths"].(map[string]any)
	for p := range paths {
		if strings.Contains(p, fragment) {
			return true
		}
	}
	return false
}

func (d *Doc) resolve(schema map[string]any) map[string]any {
	for {
		ref, ok := schema["$ref"].(string)
		if !ok {
			return schema
		}
		name := ref[strings.LastIndex(ref, "/")+1:]
		components, _ := d.raw["components"].(map[string]any)
		schemas, _ := components["schemas"].(map[string]any)
		next, ok := schemas[name].(map[string]any)
		if !ok {
			return map[string]any{}
		}
		schema = next
	}
}

// RequestFields are the top-level properties of the JSON request body of an operation.
func (d *Doc) RequestFields(method, path string) (map[string]bool, error) {
	op, ok := d.operation(method, path)
	if !ok {
		return nil, fmt.Errorf("%s %s is not in the OpenAPI document", method, path)
	}
	body, _ := op["requestBody"].(map[string]any)
	content, _ := body["content"].(map[string]any)
	media, _ := content["application/json"].(map[string]any)
	schema, _ := media["schema"].(map[string]any)
	if schema == nil {
		return nil, fmt.Errorf("%s %s has no JSON request body", method, path)
	}
	props, _ := d.resolve(schema)["properties"].(map[string]any)
	out := map[string]bool{}
	for name := range props {
		out[name] = true
	}
	return out, nil
}
