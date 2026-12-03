// Package fakegateway is a small HTTP server that behaves like the management API's generic
// resource routes (If-Match versions, Idempotency-Key replays, cursor pages, the error envelope).
// The provider's unit tests use it to check what the provider sends and how it reads the answers;
// behaviour against the real gateway is the acceptance tests' job.
package fakegateway

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sort"
	"strconv"
	"strings"
	"sync"
)

// Request is one request the gateway received.
type Request struct {
	Method string
	Path   string
	Query  string
	Header http.Header
	Body   map[string]any
}

// Gateway is the fake server.
type Gateway struct {
	Server *httptest.Server

	mu       sync.Mutex
	requests []Request
	items    map[string]map[string]map[string]any
	replays  map[string]string
	next     int

	// AfterStoreFail is how many POSTs are stored and then answered 503 (a lost answer).
	AfterStoreFail int
	// FailPosts is how many POSTs are answered 503 before one is handled.
	FailPosts int
	// PageSize limits the items of a list page (0: all).
	PageSize int
	// RejectPatch maps a collection to a body field its PATCH refuses with 422 validation_failed.
	RejectPatch map[string]string
	// NoIfMatch lists collections whose updates take no version.
	NoIfMatch map[string]bool
	// Rename maps a collection to view-field renames applied to stored bodies (`wire` -> `view`).
	Rename map[string]map[string]string
	// Singleton is the stored value of /routing-defaults.
	singleton map[string]any
	singleVer int
}

// New starts a gateway; Close stops it.
func New() *Gateway {
	g := &Gateway{
		items:       map[string]map[string]map[string]any{},
		replays:     map[string]string{},
		NoIfMatch:   map[string]bool{},
		RejectPatch: map[string]string{},
		Rename:      map[string]map[string]string{},
		singleVer:   1,
	}
	g.Server = httptest.NewServer(http.HandlerFunc(g.serve))
	return g
}

// Close stops the server.
func (g *Gateway) Close() { g.Server.Close() }

// URL is the endpoint to configure (an http loopback IP literal).
func (g *Gateway) URL() string { return g.Server.URL }

// Requests returns a copy of the requests received so far.
func (g *Gateway) Requests() []Request {
	g.mu.Lock()
	defer g.mu.Unlock()
	return append([]Request(nil), g.requests...)
}

// Count is the number of stored items of a collection.
func (g *Gateway) Count(collection string) int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return len(g.items[collection])
}

// Put stores an item directly (for read and list tests).
func (g *Gateway) Put(collection, id string, view map[string]any) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.put(collection, id, view)
}

func (g *Gateway) put(collection, id string, view map[string]any) {
	if g.items[collection] == nil {
		g.items[collection] = map[string]map[string]any{}
	}
	view["id"] = id
	if _, ok := view["version"]; !ok {
		view["version"] = json.Number("1")
	}
	g.items[collection][id] = view
}

// Remove deletes an item behind the provider's back.
func (g *Gateway) Remove(collection, id string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	delete(g.items[collection], id)
}

// Bump changes the version of an item behind the provider's back.
func (g *Gateway) Bump(collection, id string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if v, ok := g.items[collection][id]; ok {
		n, _ := v["version"].(json.Number).Int64()
		v["version"] = json.Number(strconv.FormatInt(n+1, 10))
	}
}

func reply(w http.ResponseWriter, status int, body any, etag string) {
	w.Header().Set("Content-Type", "application/json")
	if etag != "" {
		w.Header().Set("ETag", `"`+etag+`"`)
	}
	w.WriteHeader(status)
	if body != nil {
		_ = json.NewEncoder(w).Encode(body)
	}
}

func fail(w http.ResponseWriter, status int, code, message string, details map[string]any) {
	if details == nil {
		details = map[string]any{}
	}
	reply(w, status, map[string]any{"error": map[string]any{"code": code, "message": message, "details": details}}, "")
}

func (g *Gateway) serve(w http.ResponseWriter, r *http.Request) {
	g.mu.Lock()
	defer g.mu.Unlock()
	var body map[string]any
	if r.Body != nil {
		dec := json.NewDecoder(r.Body)
		dec.UseNumber()
		_ = dec.Decode(&body)
	}
	g.requests = append(g.requests, Request{Method: r.Method, Path: r.URL.EscapedPath(), Query: r.URL.RawQuery, Header: r.Header.Clone(), Body: body})
	if r.Header.Get("Authorization") != "Bearer test-key" {
		fail(w, http.StatusUnauthorized, "unauthenticated", "authentication is required", nil)
		return
	}
	rest := strings.TrimPrefix(r.URL.EscapedPath(), "/admin/v1/")
	segs := strings.Split(rest, "/")
	if rest == "routing-defaults" {
		g.singletonRoute(w, r, body)
		return
	}
	if r.Method == http.MethodPost {
		if last := segs[len(segs)-1]; len(segs) >= 3 && len(segs)%2 == 1 && (last == "revoke" || last == "block" || last == "unblock") {
			g.action(w, segs, last)
			return
		}
	}
	if len(segs)%2 == 1 {
		g.collection(w, r, strings.Join(segs, "/"), body)
		return
	}
	g.item(w, r, strings.Join(segs[:len(segs)-1], "/"), segs[len(segs)-1], body)
}

func (g *Gateway) singletonRoute(w http.ResponseWriter, r *http.Request, body map[string]any) {
	if r.Method == http.MethodPut {
		g.singleton = body
		g.singleVer++
	}
	reply(w, http.StatusOK, map[string]any{"namespace": "routing", "value": g.singleton, "version": g.singleVer}, strconv.Itoa(g.singleVer))
}

func (g *Gateway) collection(w http.ResponseWriter, r *http.Request, coll string, body map[string]any) {
	switch r.Method {
	case http.MethodGet:
		ids := make([]string, 0, len(g.items[coll]))
		for id := range g.items[coll] {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		cursor := r.URL.Query().Get("cursor")
		var page []any
		var nextCursor any
		for _, id := range ids {
			if cursor != "" && id <= cursor {
				continue
			}
			if g.PageSize > 0 && len(page) == g.PageSize {
				nextCursor = page[len(page)-1].(map[string]any)["id"]
				break
			}
			page = append(page, g.items[coll][id])
		}
		reply(w, http.StatusOK, map[string]any{"items": page, "next_cursor": nextCursor}, "")
	case http.MethodPost:
		g.create(w, r, coll, body)
	default:
		fail(w, http.StatusMethodNotAllowed, "method_not_allowed", "method not allowed", nil)
	}
}

func (g *Gateway) create(w http.ResponseWriter, r *http.Request, coll string, body map[string]any) {
	if g.FailPosts > 0 {
		g.FailPosts--
		w.Header().Set("Retry-After", "0")
		fail(w, http.StatusServiceUnavailable, "persistence_unavailable", "persistence is unavailable", nil)
		return
	}
	key := r.Header.Get("Idempotency-Key")
	if key == "" {
		fail(w, http.StatusBadRequest, "idempotency_key_required", "the request needs an Idempotency-Key header", nil)
		return
	}
	if id, seen := g.replays[coll+"|"+key]; seen {
		if coll == "keys" {
			fail(w, http.StatusConflict, "secret_already_issued", "the secret was issued by an earlier request and is not shown again", map[string]any{"key_id": id})
			return
		}
		g.answerCreate(w, coll, id, false)
		return
	}
	g.next++
	id := fmt.Sprintf("id-%d", g.next)
	if key, ok := body["key"].(string); ok && coll == "price-overrides" {
		id = key
	}
	view := map[string]any{}
	for k, v := range body {
		view[k] = v
	}
	for wire, name := range g.Rename[coll] {
		if v, ok := lookup(body, wire); ok {
			view[name] = v
		}
	}
	if coll == "keys" {
		view["state"] = "active"
		view["deleted"] = false
	}
	g.put(coll, id, view)
	g.replays[coll+"|"+key] = id
	if g.AfterStoreFail > 0 {
		g.AfterStoreFail--
		fail(w, http.StatusServiceUnavailable, "persistence_unavailable", "persistence is unavailable", nil)
		return
	}
	g.answerCreate(w, coll, id, true)
}

func lookup(body map[string]any, dotted string) (any, bool) {
	var cur any = body
	for _, part := range strings.Split(dotted, ".") {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil, false
		}
		cur, ok = m[part]
		if !ok {
			return nil, false
		}
	}
	return cur, true
}

func (g *Gateway) answerCreate(w http.ResponseWriter, coll, id string, first bool) {
	status := http.StatusCreated
	if !first {
		status = http.StatusOK
	}
	switch coll {
	case "keys":
		reply(w, status, map[string]any{"key_id": id, "secret": "sk-test-secret-" + id}, "")
	case "policies":
		reply(w, status, map[string]any{"policy": map[string]any{"id": id}, "warnings": []any{}}, "")
	case "prompts":
		reply(w, status, map[string]any{"prompt": map[string]any{"id": id}}, "")
	case "price-overrides":
		reply(w, status, map[string]any{"key": id, "revision": 1}, "")
	default:
		reply(w, status, map[string]any{"id": id}, "")
	}
}

func (g *Gateway) action(w http.ResponseWriter, segs []string, action string) {
	coll, id := strings.Join(segs[:len(segs)-2], "/"), segs[len(segs)-2]
	view, ok := g.items[coll][id]
	if !ok {
		fail(w, http.StatusNotFound, "not_found", "not found", nil)
		return
	}
	switch action {
	case "revoke":
		view["state"], view["deleted"] = "revoked", true
	case "block":
		view["state"] = "blocked"
	case "unblock":
		view["state"] = "active"
	}
	reply(w, http.StatusNoContent, nil, "")
}

func (g *Gateway) item(w http.ResponseWriter, r *http.Request, coll, rawID string, body map[string]any) {
	id := rawID
	view, ok := g.items[coll][id]
	if !ok && r.Method != http.MethodPost {
		// A key such as `openai%2Fgpt-4`: stored items are looked up by the raw segment too.
		for stored := range g.items[coll] {
			if strings.ReplaceAll(stored, "/", "%2F") == rawID {
				id, view, ok = stored, g.items[coll][stored], true
			}
		}
	}
	if !ok {
		fail(w, http.StatusNotFound, "not_found", "not found", nil)
		return
	}
	switch r.Method {
	case http.MethodGet:
		reply(w, http.StatusOK, view, fmt.Sprint(view["version"]))
	case http.MethodPatch, http.MethodPut:
		if field := g.RejectPatch[coll]; field != "" {
			if _, has := body[field]; has {
				fail(w, http.StatusUnprocessableEntity, "validation_failed", "the request is not valid", map[string]any{"fields": []any{map[string]any{"path": field, "reason": "refused"}}})
				return
			}
		}
		version := fmt.Sprint(view["version"])
		if !g.NoIfMatch[coll] {
			match := r.Header.Get("If-Match")
			if match == "" {
				fail(w, http.StatusPreconditionRequired, "precondition_required", "the `If-Match` header is required", nil)
				return
			}
			if strings.Trim(match, `"`) != version {
				fail(w, http.StatusConflict, "version_conflict", "the resource changed since it was read", nil)
				return
			}
		}
		for k, v := range body {
			view[k] = v
		}
		for wire, name := range g.Rename[coll] {
			if v, ok := lookup(body, wire); ok {
				view[name] = v
			}
		}
		n, _ := view["version"].(json.Number).Int64()
		view["version"] = json.Number(strconv.FormatInt(n+1, 10))
		reply(w, http.StatusOK, map[string]any{"version": view["version"]}, fmt.Sprint(view["version"]))
	case http.MethodDelete:
		delete(g.items[coll], id)
		reply(w, http.StatusNoContent, nil, "")
	default:
		fail(w, http.StatusMethodNotAllowed, "method_not_allowed", "method not allowed", nil)
	}
}
