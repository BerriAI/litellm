// Package client is the HTTP client of the provider for the `/admin/v1` management API: bearer
// authentication, the `If-Match` / `ETag` version, `Idempotency-Key` on creates, cursor paging and
// the `{"error": {"code", "message", "details"}}` envelope.
package client

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

const (
	// AdminPrefix is the path prefix of every management route.
	AdminPrefix = "/admin/v1"

	maxResponseBytes = 8 << 20
	maxAttempts      = 5
	maxRetryDelay    = 30 * time.Second
	maxPages         = 10000
)

// APIError is a non-2xx answer carrying the management API's error envelope. It never holds the
// response body: only the code, the fixed message and the structured details.
type APIError struct {
	Status  int
	Code    string
	Message string
	Details map[string]any
}

func (e *APIError) Error() string {
	if e.Code == "" {
		return fmt.Sprintf("the gateway answered HTTP %d", e.Status)
	}
	return fmt.Sprintf("the gateway answered HTTP %d %s: %s", e.Status, e.Code, e.Message)
}

// IsNotFound reports whether err is a 404 answer.
func IsNotFound(err error) bool {
	var apiErr *APIError
	return errors.As(err, &apiErr) && apiErr.Status == http.StatusNotFound
}

// Code is the envelope code of err, or "" when err is not an API error.
func Code(err error) string {
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		return apiErr.Code
	}
	return ""
}

// Opts are the optional parts of one request.
type Opts struct {
	Query          url.Values
	Body           any
	IfMatch        string
	IdempotencyKey string
}

// Response is a 2xx answer.
type Response struct {
	Status int
	// Body is the decoded JSON object, nil when the answer has none.
	Body map[string]any
	ETag string
}

// Version is the version of the resource: the `ETag` when present, else the body's `version`.
func (r *Response) Version() (int64, bool) {
	if tag := strings.Trim(strings.TrimSpace(r.ETag), `"`); tag != "" {
		if v, err := strconv.ParseInt(tag, 10, 64); err == nil {
			return v, true
		}
	}
	if n, ok := r.Body["version"].(json.Number); ok {
		if v, err := n.Int64(); err == nil {
			return v, true
		}
	}
	return 0, false
}

// Client talks to one gateway. It is safe for concurrent use.
type Client struct {
	base      *url.URL
	apiKey    string
	http      *http.Client
	retryBase time.Duration
}

// ValidateEndpoint accepts `https://host[:port]` and `http://<loopback IP literal>[:port]`. The
// host name `localhost` is not a loopback literal and is refused (the client-wide loopback rule).
func ValidateEndpoint(raw string) (*url.URL, error) {
	u, err := url.Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("endpoint is not a URL")
	}
	if u.User != nil || u.RawQuery != "" || u.Fragment != "" || u.Host == "" {
		return nil, fmt.Errorf("endpoint must be scheme://host[:port] without credentials, query or fragment")
	}
	if u.Path != "" && u.Path != "/" {
		return nil, fmt.Errorf("endpoint must not carry a path: the provider adds %s", AdminPrefix)
	}
	switch u.Scheme {
	case "https":
		return u, nil
	case "http":
		ip := net.ParseIP(u.Hostname())
		if ip == nil || !ip.IsLoopback() {
			return nil, fmt.Errorf("an http endpoint must be a loopback IP literal such as 127.0.0.1; use https otherwise")
		}
		return u, nil
	default:
		return nil, fmt.Errorf("endpoint scheme must be https (or http on a loopback IP literal)")
	}
}

// New builds a client. `caBundleFile` (optional) adds trust anchors to the system pool; there is no
// way to skip verification.
func New(endpoint, apiKey, caBundleFile string) (*Client, error) {
	base, err := ValidateEndpoint(endpoint)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(apiKey) == "" {
		return nil, errors.New("api_key is empty")
	}
	pool, err := x509.SystemCertPool()
	if err != nil || pool == nil {
		pool = x509.NewCertPool()
	}
	if caBundleFile != "" {
		pem, err := os.ReadFile(caBundleFile)
		if err != nil {
			return nil, fmt.Errorf("ca_bundle_file cannot be read: %w", err)
		}
		if !pool.AppendCertsFromPEM(pem) {
			return nil, errors.New("ca_bundle_file holds no PEM certificate")
		}
	}
	transport := &http.Transport{
		Proxy:               http.ProxyFromEnvironment,
		TLSClientConfig:     &tls.Config{MinVersion: tls.VersionTLS12, RootCAs: pool},
		TLSHandshakeTimeout: 15 * time.Second,
		MaxIdleConnsPerHost: 4,
	}
	return &Client{
		base:   base,
		apiKey: apiKey,
		http: &http.Client{
			Transport: transport,
			Timeout:   60 * time.Second,
			// The credential never follows a redirect to another place.
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
		retryBase: 250 * time.Millisecond,
	}, nil
}

// SetRetryBackoff sets the first retry delay (tests use a few milliseconds).
func (c *Client) SetRetryBackoff(base time.Duration) { c.retryBase = base }

// NewIdempotencyKey is `tf-` plus a SHA-256 over the resource type, the canonical request body and
// a nonce drawn once per create call. One call reuses its key across retries, so a retry never
// creates twice; a later create of the same configuration (after a destroy) gets a new key and is
// not mistaken for a replay of the deleted resource.
func NewIdempotencyKey(resourceType string, body any) (string, error) {
	canonical, err := json.Marshal(body)
	if err != nil {
		return "", err
	}
	nonce := make([]byte, 16)
	if _, err := rand.Read(nonce); err != nil {
		return "", err
	}
	sum := sha256.New()
	sum.Write([]byte(resourceType))
	sum.Write([]byte{0})
	sum.Write(canonical)
	sum.Write([]byte{0})
	sum.Write(nonce)
	return "tf-" + hex.EncodeToString(sum.Sum(nil)), nil
}

// QuoteVersion is the `If-Match` form of a version: `"7"`.
func QuoteVersion(version int64) string { return `"` + strconv.FormatInt(version, 10) + `"` }

// Do sends one request under the retry policy: network errors, 429, 502, 503, 504 and
// `idempotency_in_progress` are retried up to five times with the `Retry-After` delay or an
// exponential back-off. A POST is retried only when it carries an `Idempotency-Key`.
func (c *Client) Do(ctx context.Context, method, path string, o Opts) (*Response, error) {
	var payload []byte
	if o.Body != nil {
		b, err := json.Marshal(o.Body)
		if err != nil {
			return nil, fmt.Errorf("the request body cannot be encoded: %w", err)
		}
		payload = b
	}
	retryable := method != http.MethodPost || o.IdempotencyKey != ""
	var lastErr error
	for attempt := 0; attempt < maxAttempts; attempt++ {
		resp, delay, err := c.once(ctx, method, path, o, payload)
		if err == nil {
			return resp, nil
		}
		lastErr = err
		if !retryable || delay < 0 || attempt == maxAttempts-1 {
			return nil, err
		}
		if delay == 0 {
			delay = c.retryBase << attempt
		}
		if delay > maxRetryDelay {
			delay = maxRetryDelay
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(delay):
		}
	}
	return nil, lastErr
}

// once makes one attempt. The returned delay is -1 for an error that must not be retried, 0 for
// one retried after the default back-off, else the server's Retry-After.
func (c *Client) once(ctx context.Context, method, path string, o Opts, payload []byte) (*Response, time.Duration, error) {
	if strings.Contains(path, "?") {
		return nil, -1, fmt.Errorf("query parameters go in Opts.Query")
	}
	// `path` is already percent-encoded where a segment needs it (a price override key holds `/`).
	target, err := url.Parse(strings.TrimRight(c.base.String(), "/") + AdminPrefix + path)
	if err != nil {
		return nil, -1, fmt.Errorf("the request path is not valid")
	}
	target.RawQuery = o.Query.Encode()
	var body io.Reader
	if payload != nil {
		body = bytes.NewReader(payload)
	}
	req, err := http.NewRequestWithContext(ctx, method, target.String(), body)
	if err != nil {
		return nil, -1, err
	}
	req.Header.Set("Authorization", "Bearer "+c.apiKey)
	req.Header.Set("Accept", "application/json")
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if o.IfMatch != "" {
		req.Header.Set("If-Match", o.IfMatch)
	}
	if o.IdempotencyKey != "" {
		req.Header.Set("Idempotency-Key", o.IdempotencyKey)
	}
	res, err := c.http.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, -1, ctx.Err()
		}
		// The error text of net/http carries the URL, never a header.
		return nil, 0, fmt.Errorf("the request to the gateway failed: %w", err)
	}
	defer res.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(res.Body, maxResponseBytes))
	if err != nil {
		return nil, 0, fmt.Errorf("the answer of the gateway could not be read: %w", err)
	}
	if res.StatusCode >= 200 && res.StatusCode < 300 {
		out := &Response{Status: res.StatusCode, ETag: res.Header.Get("ETag")}
		if len(bytes.TrimSpace(raw)) > 0 {
			dec := json.NewDecoder(bytes.NewReader(raw))
			dec.UseNumber()
			var obj map[string]any
			if err := dec.Decode(&obj); err == nil {
				out.Body = obj
			}
		}
		return out, 0, nil
	}
	apiErr := parseEnvelope(res.StatusCode, raw)
	switch {
	case res.StatusCode == http.StatusTooManyRequests,
		res.StatusCode == http.StatusBadGateway,
		res.StatusCode == http.StatusServiceUnavailable,
		res.StatusCode == http.StatusGatewayTimeout,
		apiErr.Code == "idempotency_in_progress":
		return nil, retryAfter(res.Header.Get("Retry-After")), apiErr
	}
	return nil, -1, apiErr
}

func retryAfter(header string) time.Duration {
	if s, err := strconv.Atoi(strings.TrimSpace(header)); err == nil && s > 0 {
		return time.Duration(s) * time.Second
	}
	return 0
}

func parseEnvelope(status int, raw []byte) *APIError {
	e := &APIError{Status: status}
	var env struct {
		Error struct {
			Code    string         `json:"code"`
			Message string         `json:"message"`
			Details map[string]any `json:"details"`
		} `json:"error"`
	}
	if json.Unmarshal(raw, &env) == nil {
		e.Code, e.Message, e.Details = env.Error.Code, env.Error.Message, env.Error.Details
	}
	return e
}

// ListAll follows `next_cursor` through every page of a collection and returns the items. The
// items are under `items` (paged) or `data` (the unpaged alert routes).
func (c *Client) ListAll(ctx context.Context, path string, query url.Values) ([]map[string]any, error) {
	var all []map[string]any
	cursor := ""
	for page := 0; page < maxPages; page++ {
		q := url.Values{}
		for k, v := range query {
			q[k] = v
		}
		if cursor != "" {
			q.Set("cursor", cursor)
		}
		res, err := c.Do(ctx, http.MethodGet, path, Opts{Query: q})
		if err != nil {
			return nil, err
		}
		key := "items"
		if _, ok := res.Body[key]; !ok {
			key = "data"
		}
		list, _ := res.Body[key].([]any)
		for _, item := range list {
			if obj, ok := item.(map[string]any); ok {
				all = append(all, obj)
			}
		}
		next, _ := res.Body["next_cursor"].(string)
		if next == "" {
			return all, nil
		}
		cursor = next
	}
	return nil, errors.New("the collection has more pages than the provider follows")
}
