package aigateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	laravel "go.laravel.com"
	"go.laravel.com/web"
)

const (
	// DefaultTimeout is the default upstream HTTP request / stream timeout.
	DefaultTimeout = 120 * time.Second

	anthropicVersion          = "2023-06-01"
	defaultAnthropicMaxTokens = 4096
)

// ErrorKind categorizes errors returned by the AI gateway.
type ErrorKind int

const (
	ErrKindUnsupportedProvider ErrorKind = iota + 1
	ErrKindMissingAPIKey
	ErrKindNoProviderConfigured
	ErrKindInvalidRequest
	ErrKindHTTP
	ErrKindProviderAPI
	ErrKindKeyResolver
)

// Sentinel errors for errors.Is checks.
var (
	ErrUnsupportedProvider  = &Error{Kind: ErrKindUnsupportedProvider, Message: "unsupported AI provider"}
	ErrMissingAPIKey        = &Error{Kind: ErrKindMissingAPIKey, Message: "missing AI provider API key"}
	ErrNoProviderConfigured = &Error{Kind: ErrKindNoProviderConfigured, Message: "no AI provider configured"}
	ErrInvalidRequest       = &Error{Kind: ErrKindInvalidRequest, Message: "invalid AI gateway request"}
	ErrHTTP                 = &Error{Kind: ErrKindHTTP, Message: "AI provider transport error"}
	ErrProviderAPI          = &Error{Kind: ErrKindProviderAPI, Message: "AI provider API error"}
	ErrKeyResolver          = &Error{Kind: ErrKindKeyResolver, Message: "failed to resolve AI provider key"}
)

// Error is a typed gateway error implementing StatusCode() int for Laravel HTTP responses.
type Error struct {
	Kind           ErrorKind
	Provider       ProviderID
	HTTPStatusCode int
	Message        string
	Err            error
}

func (e *Error) Error() string {
	if e.Message != "" {
		return e.Message
	}
	if e.Err != nil {
		return e.Err.Error()
	}
	return "aigateway error"
}

func (e *Error) Unwrap() error { return e.Err }

func (e *Error) Is(target error) bool {
	t, ok := target.(*Error)
	return ok && t.Kind == e.Kind
}

// StatusCode maps gateway error kinds to HTTP status codes matching laravel-rust-ai-gateway.
func (e *Error) StatusCode() int {
	switch e.Kind {
	case ErrKindUnsupportedProvider, ErrKindMissingAPIKey, ErrKindNoProviderConfigured:
		return http.StatusBadRequest
	case ErrKindInvalidRequest:
		return http.StatusUnprocessableEntity
	case ErrKindHTTP, ErrKindProviderAPI:
		return http.StatusBadGateway
	default:
		return http.StatusInternalServerError
	}
}

// Config configures the aigateway Laravel package and Gateway client.
type Config struct {
	OpenAIAPIKey             string
	AnthropicAPIKey          string
	GeminiAPIKey             string
	GoogleGenerativeAIAPIKey string
	MistralAPIKey            string
	GroqAPIKey               string
	VercelAPIKey             string

	OpenAIBaseURL    string
	AnthropicBaseURL string
	GeminiBaseURL    string
	MistralBaseURL   string
	GroqBaseURL      string
	VercelBaseURL    string

	DefaultProvider string
	DefaultModel    string
	Timeout         time.Duration

	// MockWhenUnconfigured enables deterministic offline mock streaming/completions whenever
	// no API key is configured for the requested provider (default: true).
	MockWhenUnconfigured bool

	// ForceMock always serves deterministic offline mock responses without hitting upstream APIs.
	ForceMock bool

	// KeyResolver optionally overrides/prepends API key resolution (e.g. BYOK usersecrets.Vault).
	KeyResolver KeyResolver

	// HTTPClient optionally overrides the underlying HTTP client.
	HTTPClient *http.Client
}

// String redacts all provider API keys so Config never leaks secrets into logs.
func (c Config) String() string {
	redact := func(s string) string {
		if strings.TrimSpace(s) == "" {
			return "<unset>"
		}
		return "[REDACTED]"
	}
	return fmt.Sprintf(
		"Config{OpenAI:%s, Anthropic:%s, Gemini:%s, Mistral:%s, Groq:%s, Vercel:%s, DefaultProvider:%q, DefaultModel:%q, MockWhenUnconfigured:%t, ForceMock:%t}",
		redact(c.OpenAIAPIKey),
		redact(c.AnthropicAPIKey),
		redact(c.EnvAPIKey(ProviderGemini)),
		redact(c.MistralAPIKey),
		redact(c.GroqAPIKey),
		redact(c.VercelAPIKey),
		c.DefaultProvider,
		c.DefaultModel,
		c.MockWhenUnconfigured,
		c.ForceMock,
	)
}

func (c Config) GoString() string { return c.String() }

// EnvAPIKey returns the configured fallback API key for provider, or "" if unset.
func (c Config) EnvAPIKey(provider ProviderID) string {
	switch provider {
	case ProviderOpenAI:
		return strings.TrimSpace(c.OpenAIAPIKey)
	case ProviderAnthropic:
		return strings.TrimSpace(c.AnthropicAPIKey)
	case ProviderGemini:
		if k := strings.TrimSpace(c.GeminiAPIKey); k != "" {
			return k
		}
		return strings.TrimSpace(c.GoogleGenerativeAIAPIKey)
	case ProviderMistral:
		return strings.TrimSpace(c.MistralAPIKey)
	case ProviderGroq:
		return strings.TrimSpace(c.GroqAPIKey)
	case ProviderVercel:
		return strings.TrimSpace(c.VercelAPIKey)
	default:
		return ""
	}
}

// BaseURL returns the configured base URL override for provider (without trailing slash)
// or the provider's canonical default base URL.
func (c Config) BaseURL(provider ProviderID) string {
	var override string
	switch provider {
	case ProviderOpenAI:
		override = c.OpenAIBaseURL
	case ProviderAnthropic:
		override = c.AnthropicBaseURL
	case ProviderGemini:
		override = c.GeminiBaseURL
	case ProviderMistral:
		override = c.MistralBaseURL
	case ProviderGroq:
		override = c.GroqBaseURL
	case ProviderVercel:
		override = c.VercelBaseURL
	}
	trimmed := strings.TrimSpace(override)
	if trimmed == "" {
		trimmed = provider.DefaultBaseURL()
	}
	return strings.TrimRight(trimmed, "/")
}

// DefaultModelFor returns the default model ID for provider, honoring DefaultModel when
// provider matches DefaultProvider.
func (c Config) DefaultModelFor(provider ProviderID) string {
	if def, err := ParseProvider(c.DefaultProvider); err == nil && def == provider {
		if m := strings.TrimSpace(c.DefaultModel); m != "" {
			return m
		}
	}
	return DefaultModel(provider)
}

func (c Config) effectiveTimeout() time.Duration {
	if c.Timeout <= 0 {
		return DefaultTimeout
	}
	return c.Timeout
}

// Role identifies a chat message role.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// ToolDefinition declares a function tool exposed to the language model.
type ToolDefinition struct {
	Name             string         `json:"name"`
	Description      string         `json:"description"`
	Parameters       map[string]any `json:"parameters"`
	RequiresApproval bool           `json:"requiresApproval,omitempty"`
}

// ToolCall represents a tool invocation emitted by the language model.
type ToolCall struct {
	ID        string         `json:"id"`
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

// Message is a single turn in a ChatRequest.
type Message struct {
	Role       Role       `json:"role"`
	Content    string     `json:"content"`
	ToolCalls  []ToolCall `json:"toolCalls,omitempty"`
	ToolCallID string     `json:"toolCallId,omitempty"`
	ToolName   string     `json:"toolName,omitempty"`
}

func SystemMessage(content string) Message    { return Message{Role: RoleSystem, Content: content} }
func UserMessage(content string) Message      { return Message{Role: RoleUser, Content: content} }
func AssistantMessage(content string) Message { return Message{Role: RoleAssistant, Content: content} }
func ToolResultMessage(toolCallID, toolName, content string) Message {
	return Message{Role: RoleTool, Content: content, ToolCallID: toolCallID, ToolName: toolName}
}

// ChatRequest is a unified chat completion / streaming request across all 6 providers.
type ChatRequest struct {
	Provider     ProviderID        `json:"provider"`
	Model        string            `json:"model"`
	Intelligence IntelligenceLevel `json:"intelligence,omitempty"`
	System       string            `json:"system,omitempty"`
	Messages     []Message         `json:"messages"`
	Tools        []ToolDefinition  `json:"tools,omitempty"`
	Temperature  *float64          `json:"temperature,omitempty"`
	MaxTokens    *uint32           `json:"maxTokens,omitempty"`

	// UserID is forwarded to the configured KeyResolver for per-user BYOK lookup.
	UserID string `json:"-"`

	// APIKey optionally supplies an explicit per-request API key, bypassing KeyResolver.
	APIKey string `json:"-"`
}

// TokenUsage reports token counts returned by the provider (or deterministic mock).
type TokenUsage struct {
	InputTokens  uint64 `json:"inputTokens"`
	OutputTokens uint64 `json:"outputTokens"`
	TotalTokens  uint64 `json:"totalTokens"`
}

// ChatResponse is a unified non-streaming chat completion result.
type ChatResponse struct {
	Provider     ProviderID  `json:"provider"`
	Model        string      `json:"model"`
	Text         string      `json:"text"`
	Reasoning    string      `json:"reasoning,omitempty"`
	ToolCalls    []ToolCall  `json:"toolCalls,omitempty"`
	FinishReason string      `json:"finishReason,omitempty"`
	Usage        *TokenUsage `json:"usage,omitempty"`
	Mocked       bool        `json:"mocked,omitempty"`
}

// StreamEventType identifies the kind of incremental event yielded by StreamChat.
type StreamEventType string

const (
	EventTextDelta      StreamEventType = "text-delta"
	EventReasoningDelta StreamEventType = "reasoning-delta"
	EventToolCall       StreamEventType = "tool-call"
	EventUsage          StreamEventType = "usage"
	EventDone           StreamEventType = "done"
	EventError          StreamEventType = "error"
)

// StreamEvent is one incremental event emitted by Gateway.StreamChat.
type StreamEvent struct {
	Type         StreamEventType
	Delta        string
	ToolCall     *ToolCall
	Usage        *TokenUsage
	FinishReason string
	Err          error
	Mocked       bool
}

// Gateway is the multi-provider AI gateway service and Laravel Package.
// Install it in laravel.Options.Packages with New(...) and access it via From(ctx).
type Gateway struct {
	configure []func(*Config)
	mu        sync.RWMutex
	cfg       Config
	resolver  KeyResolver
	client    *http.Client
}

var _ laravel.Package = (*Gateway)(nil)

// New returns an aigateway Laravel package. Each configure callback runs after reading
// environment variables during Register.
func New(configure ...func(*Config)) *Gateway {
	return &Gateway{configure: configure}
}

// NewGateway constructs a standalone Gateway without a Laravel application.
func NewGateway(cfg Config) *Gateway {
	g := &Gateway{}
	g.applyConfig(cfg)
	return g
}

func (g *Gateway) applyConfig(cfg Config) {
	resolver := cfg.KeyResolver
	if resolver == nil {
		resolver = NewEnvKeyResolver(cfg)
	}
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: cfg.effectiveTimeout()}
	}

	g.mu.Lock()
	g.cfg = cfg
	g.resolver = resolver
	g.client = client
	g.mu.Unlock()
}

// Register installs aigateway in a Laravel application, reading provider API keys,
// base URL overrides, timeout, and mock settings from app.Env().
func (g *Gateway) Register(app *laravel.Registrar) error {
	env := app.Env()
	vercelKey := env.String("AI_GATEWAY_API_KEY", "")
	if strings.TrimSpace(vercelKey) == "" {
		vercelKey = env.String("VERCEL_AI_GATEWAY_API_KEY", "")
	}
	timeoutSecs := env.Int("AI_GATEWAY_TIMEOUT_SECS", int(DefaultTimeout/time.Second))
	if timeoutSecs <= 0 {
		timeoutSecs = int(DefaultTimeout / time.Second)
	}

	cfg := Config{
		OpenAIAPIKey:             env.String("OPENAI_API_KEY", ""),
		AnthropicAPIKey:          env.String("ANTHROPIC_API_KEY", ""),
		GeminiAPIKey:             env.String("GEMINI_API_KEY", ""),
		GoogleGenerativeAIAPIKey: env.String("GOOGLE_GENERATIVE_AI_API_KEY", ""),
		MistralAPIKey:            env.String("MISTRAL_API_KEY", ""),
		GroqAPIKey:               env.String("GROQ_API_KEY", ""),
		VercelAPIKey:             vercelKey,

		OpenAIBaseURL:    env.String("OPENAI_BASE_URL", ""),
		AnthropicBaseURL: env.String("ANTHROPIC_BASE_URL", ""),
		GeminiBaseURL:    env.String("GEMINI_BASE_URL", ""),
		MistralBaseURL:   env.String("MISTRAL_BASE_URL", ""),
		GroqBaseURL:      env.String("GROQ_BASE_URL", ""),
		VercelBaseURL:    env.String("AI_GATEWAY_BASE_URL", ""),

		DefaultProvider:      env.String("AI_DEFAULT_PROVIDER", ""),
		DefaultModel:         env.String("AI_DEFAULT_MODEL", ""),
		Timeout:              time.Duration(timeoutSecs) * time.Second,
		MockWhenUnconfigured: env.Bool("AI_GATEWAY_MOCK_WHEN_UNCONFIGURED", true),
		ForceMock:            env.Bool("AI_GATEWAY_MOCK", false),
	}

	for _, change := range g.configure {
		if change != nil {
			change(&cfg)
		}
	}

	g.applyConfig(cfg)
	app.Services(g)
	return nil
}

// From returns the Gateway registered with ctx's Laravel application.
func From(ctx context.Context) *Gateway {
	return laravel.ServicesOf[*Gateway](ctx)
}

// Config returns a copy of the active Gateway configuration.
func (g *Gateway) Config() Config {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return g.cfg
}

// Resolve resolves a provider, model, clamped intelligence, and API key using the Gateway's resolver.
func (g *Gateway) Resolve(ctx context.Context, userID string, selection ProviderSelection) (ResolvedProvider, error) {
	cfg, resolver, _ := g.snapshot()
	return ResolveProvider(ctx, resolver, cfg, userID, selection)
}

func (g *Gateway) snapshot() (Config, KeyResolver, *http.Client) {
	g.mu.RLock()
	defer g.mu.RUnlock()
	cfg := g.cfg
	resolver := g.resolver
	if resolver == nil {
		resolver = NewEnvKeyResolver(cfg)
	}
	client := g.client
	if client == nil {
		client = &http.Client{Timeout: cfg.effectiveTimeout()}
	}
	return cfg, resolver, client
}

func (g *Gateway) prepareRequest(ctx context.Context, req ChatRequest) (prepared ChatRequest, apiKey string, useMock bool, err error) {
	if len(req.Messages) == 0 {
		return req, "", false, &Error{
			Kind:    ErrKindInvalidRequest,
			Message: "messages must contain at least one message",
		}
	}

	cfg, resolver, _ := g.snapshot()

	// Normalize / resolve provider.
	provider := req.Provider
	if provider == "" {
		if cfg.DefaultProvider != "" {
			if p, pErr := ParseProvider(cfg.DefaultProvider); pErr == nil {
				provider = p
			}
		}
		if provider == "" {
			// Pick first configured provider if any, else default to OpenAI for mock mode.
			if configured, lErr := ListConfiguredProviders(ctx, resolver, req.UserID); lErr == nil && len(configured) > 0 {
				provider = configured[0]
			} else {
				provider = ProviderOpenAI
			}
		}
	} else {
		p, pErr := ParseProvider(string(provider))
		if pErr != nil {
			return req, "", false, pErr
		}
		provider = p
	}
	req.Provider = provider

	if strings.TrimSpace(req.Model) == "" {
		req.Model = cfg.DefaultModelFor(provider)
	}
	req.Intelligence = ResolveIntelligence(provider, req.Model, req.Intelligence)

	if cfg.ForceMock {
		return req, "", true, nil
	}

	apiKey = strings.TrimSpace(req.APIKey)
	if apiKey == "" {
		resolvedKey, rErr := resolver.ResolveKey(ctx, req.UserID, provider)
		if rErr != nil {
			return req, "", false, &Error{
				Kind:    ErrKindKeyResolver,
				Message: "failed to resolve AI provider key: " + rErr.Error(),
				Err:     rErr,
			}
		}
		apiKey = strings.TrimSpace(resolvedKey)
	}

	if apiKey == "" {
		if cfg.MockWhenUnconfigured {
			return req, "", true, nil
		}
		return req, "", false, &Error{
			Kind:     ErrKindMissingAPIKey,
			Provider: provider,
			Message:  fmt.Sprintf("AI provider %q is missing an API key", provider),
		}
	}

	return req, apiKey, false, nil
}

// Chat executes a non-streaming chat completion against the resolved provider, or returns
// a deterministic offline mock response when no API key is configured and MockWhenUnconfigured is true.
func (g *Gateway) Chat(ctx context.Context, req ChatRequest) (*ChatResponse, error) {
	req, apiKey, useMock, err := g.prepareRequest(ctx, req)
	if err != nil {
		return nil, err
	}
	if useMock {
		return mockChatResponse(req), nil
	}

	cfg, _, client := g.snapshot()
	url := endpointURL(cfg, req.Provider, req.Model, false)
	payload := BuildProviderPayload(req, false)

	httpReq, err := buildHTTPRequest(ctx, req.Provider, url, apiKey, payload)
	if err != nil {
		return nil, &Error{Kind: ErrKindHTTP, Provider: req.Provider, Message: err.Error(), Err: err}
	}

	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, &Error{Kind: ErrKindHTTP, Provider: req.Provider, Message: "AI provider transport error: " + err.Error(), Err: err}
	}
	defer resp.Body.Close()

	bodyBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, &Error{Kind: ErrKindHTTP, Provider: req.Provider, Message: err.Error(), Err: err}
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, &Error{
			Kind:           ErrKindProviderAPI,
			Provider:       req.Provider,
			HTTPStatusCode: resp.StatusCode,
			Message:        fmt.Sprintf("AI provider %q error (HTTP %d): %s", req.Provider, resp.StatusCode, truncateBody(string(bodyBytes))),
		}
	}

	var parsed map[string]any
	if err := json.Unmarshal(bodyBytes, &parsed); err != nil {
		return nil, &Error{
			Kind:           ErrKindProviderAPI,
			Provider:       req.Provider,
			HTTPStatusCode: resp.StatusCode,
			Message:        fmt.Sprintf("invalid JSON response from %q: %v", req.Provider, err),
			Err:            err,
		}
	}

	return parseCompletionResponse(req.Provider, req.Model, parsed), nil
}

// StreamChat executes a streaming chat completion, returning a channel of normalized StreamEvents.
// The channel is always closed when the stream finishes or ctx is canceled.
// When no API key is configured and MockWhenUnconfigured is enabled, StreamChat streams
// deterministic offline token chunks and usage metrics with zero network calls.
func (g *Gateway) StreamChat(ctx context.Context, req ChatRequest) (<-chan StreamEvent, error) {
	req, apiKey, useMock, err := g.prepareRequest(ctx, req)
	if err != nil {
		return nil, err
	}
	if useMock {
		return streamMockEvents(ctx, req), nil
	}

	cfg, _, client := g.snapshot()
	url := endpointURL(cfg, req.Provider, req.Model, true)
	payload := BuildProviderPayload(req, true)

	httpReq, err := buildHTTPRequest(ctx, req.Provider, url, apiKey, payload)
	if err != nil {
		return nil, &Error{Kind: ErrKindHTTP, Provider: req.Provider, Message: err.Error(), Err: err}
	}
	httpReq.Header.Set("Accept", "text/event-stream")

	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, &Error{Kind: ErrKindHTTP, Provider: req.Provider, Message: "AI provider transport error: " + err.Error(), Err: err}
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		return nil, &Error{
			Kind:           ErrKindProviderAPI,
			Provider:       req.Provider,
			HTTPStatusCode: resp.StatusCode,
			Message:        fmt.Sprintf("AI provider %q error (HTTP %d): %s", req.Provider, resp.StatusCode, truncateBody(string(raw))),
		}
	}

	out := make(chan StreamEvent, 16)
	go func() {
		defer close(out)
		defer resp.Body.Close()

		emit := func(ev StreamEvent) bool {
			select {
			case out <- ev:
				return true
			case <-ctx.Done():
				return false
			}
		}

		openAITools := make(map[int]*partialToolCall)
		anthropicTools := make(map[int]*partialToolCall)
		var anthropicInputTokens uint64
		var lastFinishReason string

		scanner := bufio.NewScanner(resp.Body)
		// Allow large JSON chunks (up to 2 MiB) in SSE frames.
		scanner.Buffer(make([]byte, 0, 64*1024), 2*1024*1024)

		var dataLines []string
		flushEvent := func() bool {
			if len(dataLines) == 0 {
				return true
			}
			data := strings.TrimSpace(strings.Join(dataLines, "\n"))
			dataLines = dataLines[:0]
			if data == "" || data == "[DONE]" {
				return true
			}
			var value map[string]any
			if err := json.Unmarshal([]byte(data), &value); err != nil {
				return true
			}

			var deltas []StreamEvent
			switch req.Provider {
			case ProviderOpenAI, ProviderMistral, ProviderGroq, ProviderVercel:
				deltas = parseOpenAISSEChunk(value, openAITools, &lastFinishReason)
			case ProviderAnthropic:
				deltas = parseAnthropicSSEChunk(value, anthropicTools, &anthropicInputTokens, &lastFinishReason)
			case ProviderGemini:
				deltas = parseGeminiSSEChunk(value, &lastFinishReason)
			}
			for _, ev := range deltas {
				if !emit(ev) {
					return false
				}
			}
			return true
		}

		for scanner.Scan() {
			select {
			case <-ctx.Done():
				return
			default:
			}
			line := strings.TrimSuffix(scanner.Text(), "\r")
			if line == "" {
				if !flushEvent() {
					return
				}
				continue
			}
			if strings.HasPrefix(line, ":") {
				continue
			}
			if rest, ok := strings.CutPrefix(line, "data:"); ok {
				dataLines = append(dataLines, strings.TrimPrefix(rest, " "))
			}
		}
		if !flushEvent() {
			return
		}
		if err := scanner.Err(); err != nil {
			if ctx.Err() == nil {
				emit(StreamEvent{Type: EventError, Err: &Error{Kind: ErrKindHTTP, Provider: req.Provider, Message: err.Error(), Err: err}})
			}
			return
		}

		for _, idx := range sortedMapKeys(openAITools) {
			tc := openAITools[idx].finish()
			if !emit(StreamEvent{Type: EventToolCall, ToolCall: &tc}) {
				return
			}
		}
		for _, idx := range sortedMapKeys(anthropicTools) {
			tc := anthropicTools[idx].finish()
			if !emit(StreamEvent{Type: EventToolCall, ToolCall: &tc}) {
				return
			}
		}

		emit(StreamEvent{Type: EventDone, FinishReason: lastFinishReason})
	}()

	return out, nil
}

// StreamUIChunks translates StreamChat into Vercel AI SDK UIMessageChunk events
// (start, start-step, reasoning-*, text-*, tool-input-available, tool-approval-request, finish-step, finish).
func (g *Gateway) StreamUIChunks(ctx context.Context, req ChatRequest, messageID string) (<-chan UIMessageChunk, error) {
	events, err := g.StreamChat(ctx, req)
	if err != nil {
		return nil, err
	}

	approvalTools := make(map[string]bool)
	for _, t := range req.Tools {
		if t.RequiresApproval {
			approvalTools[t.Name] = true
		}
	}

	out := make(chan UIMessageChunk, 16)
	go func() {
		defer close(out)
		emit := func(c UIMessageChunk) bool {
			select {
			case out <- c:
				return true
			case <-ctx.Done():
				return false
			}
		}

		if !emit(UIMessageChunk{Type: "start", MessageID: messageID}) {
			return
		}
		if !emit(UIMessageChunk{Type: "start-step"}) {
			return
		}

		const (
			reasoningPartID = "reasoning-0"
			textPartID      = "text-0"
		)
		var (
			reasoningOpen bool
			textOpen      bool
			finishReason  string
			usageMeta     *TokenUsage
		)

		for ev := range events {
			switch ev.Type {
			case EventReasoningDelta:
				if ev.Delta == "" {
					continue
				}
				if textOpen {
					if !emit(UIMessageChunk{Type: "text-end", ID: textPartID}) {
						return
					}
					textOpen = false
				}
				if !reasoningOpen {
					if !emit(UIMessageChunk{Type: "reasoning-start", ID: reasoningPartID}) {
						return
					}
					reasoningOpen = true
				}
				if !emit(UIMessageChunk{Type: "reasoning-delta", ID: reasoningPartID, Delta: ev.Delta}) {
					return
				}
			case EventTextDelta:
				if ev.Delta == "" {
					continue
				}
				if reasoningOpen {
					if !emit(UIMessageChunk{Type: "reasoning-end", ID: reasoningPartID}) {
						return
					}
					reasoningOpen = false
				}
				if !textOpen {
					if !emit(UIMessageChunk{Type: "text-start", ID: textPartID}) {
						return
					}
					textOpen = true
				}
				if !emit(UIMessageChunk{Type: "text-delta", ID: textPartID, Delta: ev.Delta}) {
					return
				}
			case EventToolCall:
				if ev.ToolCall == nil {
					continue
				}
				if reasoningOpen {
					if !emit(UIMessageChunk{Type: "reasoning-end", ID: reasoningPartID}) {
						return
					}
					reasoningOpen = false
				}
				if textOpen {
					if !emit(UIMessageChunk{Type: "text-end", ID: textPartID}) {
						return
					}
					textOpen = false
				}
				if !emit(UIMessageChunk{
					Type:       "tool-input-available",
					ToolCallID: ev.ToolCall.ID,
					ToolName:   ev.ToolCall.Name,
					Input:      ev.ToolCall.Arguments,
				}) {
					return
				}
				if approvalTools[ev.ToolCall.Name] {
					if !emit(UIMessageChunk{
						Type:       "tool-approval-request",
						ApprovalID: "appr_" + strings.ReplaceAll(uuid.NewString(), "-", ""),
						ToolCallID: ev.ToolCall.ID,
						Reason:     fmt.Sprintf("Tool `%s` requires user approval before executing.", ev.ToolCall.Name),
					}) {
						return
					}
				}
			case EventUsage:
				if ev.Usage != nil {
					u := *ev.Usage
					usageMeta = &u
				}
			case EventDone:
				if ev.FinishReason != "" {
					finishReason = ev.FinishReason
				}
			case EventError:
				msg := "stream error"
				if ev.Err != nil {
					msg = ev.Err.Error()
				}
				if !emit(UIMessageChunk{Type: "error", ErrorText: msg}) {
					return
				}
			}
		}

		if reasoningOpen {
			if !emit(UIMessageChunk{Type: "reasoning-end", ID: reasoningPartID}) {
				return
			}
		}
		if textOpen {
			if !emit(UIMessageChunk{Type: "text-end", ID: textPartID}) {
				return
			}
		}
		if !emit(UIMessageChunk{Type: "finish-step"}) {
			return
		}
		if finishReason == "" {
			finishReason = "stop"
		}
		var meta map[string]any
		if usageMeta != nil {
			meta = map[string]any{"usage": usageMeta}
		}
		emit(UIMessageChunk{
			Type:            "finish",
			FinishReason:    finishReason,
			MessageMetadata: meta,
		})
	}()

	return out, nil
}

// StreamSSEResponse returns a Laravel *web.Response streaming StreamEvents as text/event-stream.
func (g *Gateway) StreamSSEResponse(ctx context.Context, req ChatRequest) (*web.Response, error) {
	events, err := g.StreamChat(ctx, req)
	if err != nil {
		return nil, err
	}
	return web.Stream(func(w io.Writer) error {
		for ev := range events {
			payload := sseEventWire{
				Type:         string(ev.Type),
				Delta:        ev.Delta,
				ToolCall:     ev.ToolCall,
				Usage:        ev.Usage,
				FinishReason: ev.FinishReason,
				Mocked:       ev.Mocked,
			}
			if ev.Err != nil {
				payload.Error = ev.Err.Error()
			}
			data, err := json.Marshal(payload)
			if err != nil {
				return err
			}
			if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ev.Type, data); err != nil {
				return err
			}
		}
		_, err := io.WriteString(w, UIMessageStreamDoneFrame)
		return err
	}).
		WithHeader("Content-Type", "text/event-stream; charset=utf-8").
		WithHeader("Cache-Control", "no-cache").
		WithHeader("X-Accel-Buffering", "no"), nil
}

// StreamUIResponse returns a Laravel *web.Response streaming Vercel AI SDK UIMessage frames
// with x-vercel-ai-ui-message-stream: v1 and terminal data: [DONE].
func (g *Gateway) StreamUIResponse(ctx context.Context, req ChatRequest, messageID string) (*web.Response, error) {
	chunks, err := g.StreamUIChunks(ctx, req, messageID)
	if err != nil {
		return nil, err
	}
	return web.Stream(func(w io.Writer) error {
		for chunk := range chunks {
			if _, err := io.WriteString(w, chunk.ToSSEFrame()); err != nil {
				return err
			}
		}
		_, err := io.WriteString(w, UIMessageStreamDoneFrame)
		return err
	}).
		WithHeader("Content-Type", "text/event-stream; charset=utf-8").
		WithHeader(UIMessageStreamHeader, UIMessageStreamVersion).
		WithHeader("Cache-Control", "no-cache").
		WithHeader("X-Accel-Buffering", "no"), nil
}

// Deterministic offline mock generation ----------------------------------------------------------

func mockPlan(req ChatRequest) (reasoning string, chunks []string, usage TokenUsage) {
	var lastPrompt string
	var inputWords uint64
	if strings.TrimSpace(req.System) != "" {
		inputWords += uint64(len(strings.Fields(req.System)))
	}
	for _, m := range req.Messages {
		inputWords += uint64(len(strings.Fields(m.Content)))
		if m.Role == RoleUser && strings.TrimSpace(m.Content) != "" {
			lastPrompt = strings.TrimSpace(m.Content)
		}
	}
	if lastPrompt == "" {
		lastPrompt = "your request"
	}
	if len([]rune(lastPrompt)) > 80 {
		lastPrompt = string([]rune(lastPrompt)[:77]) + "..."
	}

	if req.Intelligence != "" && req.Intelligence != IntelligenceStandard {
		if m, ok := FindModel(req.Provider, req.Model); !ok || m.SupportsThinking {
			reasoning = fmt.Sprintf("Analyzing prompt for %s (%s) at %s intelligence.", req.Model, req.Provider, req.Intelligence)
		}
	}

	chunks = []string{
		fmt.Sprintf("[mock:%s/%s] ", req.Provider, req.Model),
		"Received: ",
		fmt.Sprintf("%q. ", lastPrompt),
		"Deterministic offline response ready.",
	}

	var outputWords uint64
	if reasoning != "" {
		outputWords += uint64(len(strings.Fields(reasoning)))
	}
	for _, c := range chunks {
		outputWords += uint64(len(strings.Fields(c)))
	}
	if inputWords == 0 {
		inputWords = 1
	}
	if outputWords == 0 {
		outputWords = 1
	}
	// Deterministic token approximation (~1.3 tokens/word, minimum 4).
	inTok := inputWords*4/3 + 4
	outTok := outputWords*4/3 + 2
	usage = TokenUsage{
		InputTokens:  inTok,
		OutputTokens: outTok,
		TotalTokens:  inTok + outTok,
	}
	return reasoning, chunks, usage
}

func mockChatResponse(req ChatRequest) *ChatResponse {
	reasoning, chunks, usage := mockPlan(req)
	u := usage
	return &ChatResponse{
		Provider:     req.Provider,
		Model:        req.Model,
		Text:         strings.Join(chunks, ""),
		Reasoning:    reasoning,
		FinishReason: "stop",
		Usage:        &u,
		Mocked:       true,
	}
}

func streamMockEvents(ctx context.Context, req ChatRequest) <-chan StreamEvent {
	reasoning, chunks, usage := mockPlan(req)
	out := make(chan StreamEvent, len(chunks)+4)
	go func() {
		defer close(out)
		emit := func(ev StreamEvent) bool {
			select {
			case out <- ev:
				return true
			case <-ctx.Done():
				return false
			}
		}
		if reasoning != "" {
			if !emit(StreamEvent{Type: EventReasoningDelta, Delta: reasoning, Mocked: true}) {
				return
			}
		}
		for _, chunk := range chunks {
			if !emit(StreamEvent{Type: EventTextDelta, Delta: chunk, Mocked: true}) {
				return
			}
		}
		u := usage
		if !emit(StreamEvent{Type: EventUsage, Usage: &u, Mocked: true}) {
			return
		}
		emit(StreamEvent{Type: EventDone, FinishReason: "stop", Mocked: true})
	}()
	return out
}

// Provider HTTP payload builders & wire parsers --------------------------------------------------

func endpointURL(cfg Config, provider ProviderID, model string, stream bool) string {
	base := cfg.BaseURL(provider)
	switch provider {
	case ProviderAnthropic:
		return base + "/messages"
	case ProviderGemini:
		if stream {
			return fmt.Sprintf("%s/models/%s:streamGenerateContent?alt=sse", base, model)
		}
		return fmt.Sprintf("%s/models/%s:generateContent", base, model)
	default:
		return base + "/chat/completions"
	}
}

func buildHTTPRequest(ctx context.Context, provider ProviderID, url, apiKey string, payload map[string]any) (*http.Request, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	switch provider {
	case ProviderAnthropic:
		req.Header.Set("x-api-key", apiKey)
		req.Header.Set("anthropic-version", anthropicVersion)
	case ProviderGemini:
		// Pass Gemini key in header rather than URL query param so keys never leak into access logs.
		req.Header.Set("x-goog-api-key", apiKey)
	default:
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	return req, nil
}

// BuildProviderPayload builds the upstream JSON request body for req.Provider with
// normalized reasoning/thinking options attached.
func BuildProviderPayload(req ChatRequest, stream bool) map[string]any {
	clamped := ResolveIntelligence(req.Provider, req.Model, req.Intelligence)
	thinking := ProviderOptionsForIntelligence(req.Provider, req.Model, clamped)

	switch req.Provider {
	case ProviderAnthropic:
		return buildAnthropicPayload(req, stream, thinking)
	case ProviderGemini:
		return buildGeminiPayload(req, thinking)
	default:
		return buildOpenAIPayload(req, stream, thinking)
	}
}

func buildOpenAIPayload(req ChatRequest, stream bool, thinking *ThinkingOptions) map[string]any {
	messages := make([]map[string]any, 0, len(req.Messages)+1)
	if sys := strings.TrimSpace(req.System); sys != "" {
		messages = append(messages, map[string]any{"role": "system", "content": sys})
	}
	for _, msg := range req.Messages {
		obj := map[string]any{
			"role":    string(msg.Role),
			"content": msg.Content,
		}
		if msg.ToolCallID != "" {
			obj["tool_call_id"] = msg.ToolCallID
		}
		if len(msg.ToolCalls) > 0 {
			calls := make([]map[string]any, 0, len(msg.ToolCalls))
			for _, tc := range msg.ToolCalls {
				argsBytes, err := json.Marshal(tc.Arguments)
				if err != nil || len(argsBytes) == 0 || string(argsBytes) == "null" {
					argsBytes = []byte("{}")
				}
				calls = append(calls, map[string]any{
					"id":   tc.ID,
					"type": "function",
					"function": map[string]any{
						"name":      tc.Name,
						"arguments": string(argsBytes),
					},
				})
			}
			obj["tool_calls"] = calls
		}
		messages = append(messages, obj)
	}

	payload := map[string]any{
		"model":    req.Model,
		"messages": messages,
		"stream":   stream,
	}
	if stream {
		payload["stream_options"] = map[string]any{"include_usage": true}
	}
	if req.Temperature != nil {
		payload["temperature"] = *req.Temperature
	}
	if req.MaxTokens != nil {
		payload["max_tokens"] = *req.MaxTokens
	}
	if len(req.Tools) > 0 {
		tools := make([]map[string]any, 0, len(req.Tools))
		for _, tool := range req.Tools {
			tools = append(tools, map[string]any{
				"type": "function",
				"function": map[string]any{
					"name":        tool.Name,
					"description": tool.Description,
					"parameters":  tool.Parameters,
				},
			})
		}
		payload["tools"] = tools
	}
	if thinking != nil && (thinking.Provider == ProviderOpenAI || thinking.Provider == ProviderVercel) {
		payload["reasoning_effort"] = string(thinking.ReasoningEffort)
	}
	return payload
}

func buildAnthropicPayload(req ChatRequest, stream bool, thinking *ThinkingOptions) map[string]any {
	var systemParts []string
	if sys := strings.TrimSpace(req.System); sys != "" {
		systemParts = append(systemParts, sys)
	}

	messages := make([]map[string]any, 0, len(req.Messages))
	for _, msg := range req.Messages {
		switch msg.Role {
		case RoleSystem:
			if strings.TrimSpace(msg.Content) != "" {
				systemParts = append(systemParts, msg.Content)
			}
		case RoleUser:
			messages = append(messages, map[string]any{"role": "user", "content": msg.Content})
		case RoleAssistant:
			if len(msg.ToolCalls) == 0 {
				messages = append(messages, map[string]any{"role": "assistant", "content": msg.Content})
			} else {
				blocks := make([]map[string]any, 0, len(msg.ToolCalls)+1)
				if msg.Content != "" {
					blocks = append(blocks, map[string]any{"type": "text", "text": msg.Content})
				}
				for _, tc := range msg.ToolCalls {
					blocks = append(blocks, map[string]any{
						"type":  "tool_use",
						"id":    tc.ID,
						"name":  tc.Name,
						"input": tc.Arguments,
					})
				}
				messages = append(messages, map[string]any{"role": "assistant", "content": blocks})
			}
		case RoleTool:
			messages = append(messages, map[string]any{
				"role": "user",
				"content": []map[string]any{{
					"type":        "tool_result",
					"tool_use_id": msg.ToolCallID,
					"content":     msg.Content,
				}},
			})
		}
	}

	var budget uint32
	if thinking != nil && thinking.Provider == ProviderAnthropic {
		budget = thinking.BudgetTokens
	}
	minTokens := uint32(defaultAnthropicMaxTokens)
	if budget > 0 {
		minTokens = budget + 1024
	}
	maxTokens := minTokens
	if req.MaxTokens != nil && *req.MaxTokens > minTokens {
		maxTokens = *req.MaxTokens
	}

	payload := map[string]any{
		"model":      req.Model,
		"max_tokens": maxTokens,
		"messages":   messages,
		"stream":     stream,
	}
	if len(systemParts) > 0 {
		payload["system"] = strings.Join(systemParts, "\n\n")
	}
	if req.Temperature != nil && budget == 0 {
		payload["temperature"] = *req.Temperature
	}
	if budget > 0 {
		payload["thinking"] = map[string]any{
			"type":          "enabled",
			"budget_tokens": budget,
		}
	}
	if len(req.Tools) > 0 {
		tools := make([]map[string]any, 0, len(req.Tools))
		for _, tool := range req.Tools {
			tools = append(tools, map[string]any{
				"name":         tool.Name,
				"description":  tool.Description,
				"input_schema": tool.Parameters,
			})
		}
		payload["tools"] = tools
	}
	return payload
}

func buildGeminiPayload(req ChatRequest, thinking *ThinkingOptions) map[string]any {
	var systemParts []string
	if sys := strings.TrimSpace(req.System); sys != "" {
		systemParts = append(systemParts, sys)
	}

	contents := make([]map[string]any, 0, len(req.Messages))
	for _, msg := range req.Messages {
		switch msg.Role {
		case RoleSystem:
			if strings.TrimSpace(msg.Content) != "" {
				systemParts = append(systemParts, msg.Content)
			}
		case RoleUser:
			contents = append(contents, map[string]any{
				"role":  "user",
				"parts": []map[string]any{{"text": msg.Content}},
			})
		case RoleAssistant:
			parts := make([]map[string]any, 0, len(msg.ToolCalls)+1)
			if msg.Content != "" {
				parts = append(parts, map[string]any{"text": msg.Content})
			}
			for _, tc := range msg.ToolCalls {
				parts = append(parts, map[string]any{
					"functionCall": map[string]any{
						"name": tc.Name,
						"args": tc.Arguments,
					},
				})
			}
			contents = append(contents, map[string]any{"role": "model", "parts": parts})
		case RoleTool:
			var respVal any
			if err := json.Unmarshal([]byte(msg.Content), &respVal); err != nil {
				respVal = map[string]any{"result": msg.Content}
			}
			name := msg.ToolName
			if name == "" {
				name = "tool"
			}
			contents = append(contents, map[string]any{
				"role": "user",
				"parts": []map[string]any{{
					"functionResponse": map[string]any{
						"name":     name,
						"response": respVal,
					},
				}},
			})
		}
	}

	payload := map[string]any{"contents": contents}
	if len(systemParts) > 0 {
		payload["systemInstruction"] = map[string]any{
			"parts": []map[string]any{{"text": strings.Join(systemParts, "\n\n")}},
		}
	}

	genCfg := make(map[string]any)
	if req.Temperature != nil {
		genCfg["temperature"] = *req.Temperature
	}
	if req.MaxTokens != nil {
		genCfg["maxOutputTokens"] = *req.MaxTokens
	}
	if thinking != nil && thinking.Provider == ProviderGemini {
		genCfg["thinkingConfig"] = map[string]any{
			"includeThoughts": thinking.IncludeThoughts,
			"thinkingBudget":  thinking.BudgetTokens,
		}
	}
	if len(genCfg) > 0 {
		payload["generationConfig"] = genCfg
	}
	if len(req.Tools) > 0 {
		decls := make([]map[string]any, 0, len(req.Tools))
		for _, tool := range req.Tools {
			decls = append(decls, map[string]any{
				"name":        tool.Name,
				"description": tool.Description,
				"parameters":  tool.Parameters,
			})
		}
		payload["tools"] = []map[string]any{{"functionDeclarations": decls}}
	}
	return payload
}

type partialToolCall struct {
	id       string
	name     strings.Builder
	argsJSON strings.Builder
}

func (p *partialToolCall) finish() ToolCall {
	id := p.id
	if id == "" {
		id = "call_" + strings.ReplaceAll(uuid.NewString(), "-", "")
	}
	args := make(map[string]any)
	if raw := strings.TrimSpace(p.argsJSON.String()); raw != "" {
		_ = json.Unmarshal([]byte(raw), &args)
	}
	return ToolCall{
		ID:        id,
		Name:      p.name.String(),
		Arguments: args,
	}
}

func parseCompletionResponse(provider ProviderID, model string, body map[string]any) *ChatResponse {
	switch provider {
	case ProviderAnthropic:
		var text, reasoning strings.Builder
		var toolCalls []ToolCall
		if blocks, ok := body["content"].([]any); ok {
			for _, raw := range blocks {
				block, ok := raw.(map[string]any)
				if !ok {
					continue
				}
				switch asString(block["type"]) {
				case "text":
					text.WriteString(asString(block["text"]))
				case "thinking":
					reasoning.WriteString(asString(block["thinking"]))
				case "tool_use":
					id := asString(block["id"])
					name := asString(block["name"])
					if id != "" && name != "" {
						args, _ := block["input"].(map[string]any)
						if args == nil {
							args = map[string]any{}
						}
						toolCalls = append(toolCalls, ToolCall{ID: id, Name: name, Arguments: args})
					}
				}
			}
		}
		var usage *TokenUsage
		if u, ok := body["usage"].(map[string]any); ok {
			in := asUint64(u["input_tokens"])
			out := asUint64(u["output_tokens"])
			usage = &TokenUsage{InputTokens: in, OutputTokens: out, TotalTokens: in + out}
		}
		m := asString(body["model"])
		if m == "" {
			m = model
		}
		return &ChatResponse{
			Provider:     provider,
			Model:        m,
			Text:         text.String(),
			Reasoning:    reasoning.String(),
			ToolCalls:    toolCalls,
			FinishReason: asString(body["stop_reason"]),
			Usage:        usage,
		}

	case ProviderGemini:
		var text, reasoning strings.Builder
		var toolCalls []ToolCall
		var finishReason string
		if candidates, ok := body["candidates"].([]any); ok && len(candidates) > 0 {
			if cand, ok := candidates[0].(map[string]any); ok {
				finishReason = asString(cand["finishReason"])
				if content, ok := cand["content"].(map[string]any); ok {
					if parts, ok := content["parts"].([]any); ok {
						for _, raw := range parts {
							part, ok := raw.(map[string]any)
							if !ok {
								continue
							}
							if thought, _ := part["thought"].(bool); thought {
								reasoning.WriteString(asString(part["text"]))
							} else if t := asString(part["text"]); t != "" {
								text.WriteString(t)
							} else if fc, ok := part["functionCall"].(map[string]any); ok {
								if name := asString(fc["name"]); name != "" {
									args, _ := fc["args"].(map[string]any)
									if args == nil {
										args = map[string]any{}
									}
									toolCalls = append(toolCalls, ToolCall{
										ID:        "call_" + strings.ReplaceAll(uuid.NewString(), "-", ""),
										Name:      name,
										Arguments: args,
									})
								}
							}
						}
					}
				}
			}
		}
		var usage *TokenUsage
		if u, ok := body["usageMetadata"].(map[string]any); ok {
			in := asUint64(u["promptTokenCount"])
			out := asUint64(u["candidatesTokenCount"])
			tot := asUint64(u["totalTokenCount"])
			if tot == 0 {
				tot = in + out
			}
			usage = &TokenUsage{InputTokens: in, OutputTokens: out, TotalTokens: tot}
		}
		return &ChatResponse{
			Provider:     provider,
			Model:        model,
			Text:         text.String(),
			Reasoning:    reasoning.String(),
			ToolCalls:    toolCalls,
			FinishReason: finishReason,
			Usage:        usage,
		}

	default:
		var text, reasoning, finishReason string
		var toolCalls []ToolCall
		if choices, ok := body["choices"].([]any); ok && len(choices) > 0 {
			if ch, ok := choices[0].(map[string]any); ok {
				finishReason = asString(ch["finish_reason"])
				if msg, ok := ch["message"].(map[string]any); ok {
					text = asString(msg["content"])
					reasoning = asString(msg["reasoning_content"])
					if reasoning == "" {
						reasoning = asString(msg["reasoning"])
					}
					if calls, ok := msg["tool_calls"].([]any); ok {
						for _, raw := range calls {
							item, ok := raw.(map[string]any)
							if !ok {
								continue
							}
							id := asString(item["id"])
							fn, _ := item["function"].(map[string]any)
							name := asString(fn["name"])
							if id == "" || name == "" {
								continue
							}
							args := map[string]any{}
							if rawArgs := asString(fn["arguments"]); rawArgs != "" {
								_ = json.Unmarshal([]byte(rawArgs), &args)
							}
							toolCalls = append(toolCalls, ToolCall{ID: id, Name: name, Arguments: args})
						}
					}
				}
			}
		}
		var usage *TokenUsage
		if u, ok := body["usage"].(map[string]any); ok {
			in := asUint64(u["prompt_tokens"])
			out := asUint64(u["completion_tokens"])
			tot := asUint64(u["total_tokens"])
			if tot == 0 {
				tot = in + out
			}
			usage = &TokenUsage{InputTokens: in, OutputTokens: out, TotalTokens: tot}
		}
		m := asString(body["model"])
		if m == "" {
			m = model
		}
		return &ChatResponse{
			Provider:     provider,
			Model:        m,
			Text:         text,
			Reasoning:    reasoning,
			ToolCalls:    toolCalls,
			FinishReason: finishReason,
			Usage:        usage,
		}
	}
}

func parseOpenAISSEChunk(value map[string]any, pending map[int]*partialToolCall, lastFinishReason *string) []StreamEvent {
	var out []StreamEvent
	if u, ok := value["usage"].(map[string]any); ok {
		in := asUint64(u["prompt_tokens"])
		outTok := asUint64(u["completion_tokens"])
		tot := asUint64(u["total_tokens"])
		if tot == 0 {
			tot = in + outTok
		}
		out = append(out, StreamEvent{
			Type:  EventUsage,
			Usage: &TokenUsage{InputTokens: in, OutputTokens: outTok, TotalTokens: tot},
		})
	}

	choices, ok := value["choices"].([]any)
	if !ok || len(choices) == 0 {
		return out
	}
	choice, ok := choices[0].(map[string]any)
	if !ok {
		return out
	}
	if reason := asString(choice["finish_reason"]); reason != "" {
		*lastFinishReason = reason
	}
	delta, ok := choice["delta"].(map[string]any)
	if !ok {
		return out
	}
	reasoning := asString(delta["reasoning_content"])
	if reasoning == "" {
		reasoning = asString(delta["reasoning"])
	}
	if reasoning != "" {
		out = append(out, StreamEvent{Type: EventReasoningDelta, Delta: reasoning})
	}
	if text := asString(delta["content"]); text != "" {
		out = append(out, StreamEvent{Type: EventTextDelta, Delta: text})
	}
	if calls, ok := delta["tool_calls"].([]any); ok {
		for _, raw := range calls {
			call, ok := raw.(map[string]any)
			if !ok {
				continue
			}
			idx := int(asUint64(call["index"]))
			entry, ok := pending[idx]
			if !ok {
				entry = &partialToolCall{}
				pending[idx] = entry
			}
			if id := asString(call["id"]); id != "" {
				entry.id = id
			}
			if fn, ok := call["function"].(map[string]any); ok {
				if name := asString(fn["name"]); name != "" {
					entry.name.WriteString(name)
				}
				if args := asString(fn["arguments"]); args != "" {
					entry.argsJSON.WriteString(args)
				}
			}
		}
	}
	return out
}

func parseAnthropicSSEChunk(
	value map[string]any,
	pending map[int]*partialToolCall,
	inputTokens *uint64,
	lastFinishReason *string,
) []StreamEvent {
	var out []StreamEvent
	switch asString(value["type"]) {
	case "message_start":
		if msg, ok := value["message"].(map[string]any); ok {
			if u, ok := msg["usage"].(map[string]any); ok {
				*inputTokens = asUint64(u["input_tokens"])
			}
		}
	case "content_block_start":
		idx := int(asUint64(value["index"]))
		if block, ok := value["content_block"].(map[string]any); ok && asString(block["type"]) == "tool_use" {
			entry, ok := pending[idx]
			if !ok {
				entry = &partialToolCall{}
				pending[idx] = entry
			}
			if id := asString(block["id"]); id != "" {
				entry.id = id
			}
			if name := asString(block["name"]); name != "" {
				entry.name.Reset()
				entry.name.WriteString(name)
			}
		}
	case "content_block_delta":
		idx := int(asUint64(value["index"]))
		if delta, ok := value["delta"].(map[string]any); ok {
			switch asString(delta["type"]) {
			case "text_delta":
				if t := asString(delta["text"]); t != "" {
					out = append(out, StreamEvent{Type: EventTextDelta, Delta: t})
				}
			case "thinking_delta":
				if t := asString(delta["thinking"]); t != "" {
					out = append(out, StreamEvent{Type: EventReasoningDelta, Delta: t})
				}
			case "input_json_delta":
				if partial := asString(delta["partial_json"]); partial != "" {
					if entry, ok := pending[idx]; ok {
						entry.argsJSON.WriteString(partial)
					}
				}
			}
		}
	case "content_block_stop":
		idx := int(asUint64(value["index"]))
		if completed, ok := pending[idx]; ok {
			delete(pending, idx)
			tc := completed.finish()
			out = append(out, StreamEvent{Type: EventToolCall, ToolCall: &tc})
		}
	case "message_delta":
		if delta, ok := value["delta"].(map[string]any); ok {
			if reason := asString(delta["stop_reason"]); reason != "" {
				*lastFinishReason = reason
			}
		}
		if u, ok := value["usage"].(map[string]any); ok {
			outTok := asUint64(u["output_tokens"])
			inTok := *inputTokens
			out = append(out, StreamEvent{
				Type:  EventUsage,
				Usage: &TokenUsage{InputTokens: inTok, OutputTokens: outTok, TotalTokens: inTok + outTok},
			})
		}
	}
	return out
}

func parseGeminiSSEChunk(value map[string]any, lastFinishReason *string) []StreamEvent {
	var out []StreamEvent
	if candidates, ok := value["candidates"].([]any); ok && len(candidates) > 0 {
		if cand, ok := candidates[0].(map[string]any); ok {
			if reason := asString(cand["finishReason"]); reason != "" {
				*lastFinishReason = reason
			}
			if content, ok := cand["content"].(map[string]any); ok {
				if parts, ok := content["parts"].([]any); ok {
					for _, raw := range parts {
						part, ok := raw.(map[string]any)
						if !ok {
							continue
						}
						if thought, _ := part["thought"].(bool); thought {
							if t := asString(part["text"]); t != "" {
								out = append(out, StreamEvent{Type: EventReasoningDelta, Delta: t})
							}
						} else if t := asString(part["text"]); t != "" {
							out = append(out, StreamEvent{Type: EventTextDelta, Delta: t})
						} else if fc, ok := part["functionCall"].(map[string]any); ok {
							if name := asString(fc["name"]); name != "" {
								args, _ := fc["args"].(map[string]any)
								if args == nil {
									args = map[string]any{}
								}
								tc := ToolCall{
									ID:        "call_" + strings.ReplaceAll(uuid.NewString(), "-", ""),
									Name:      name,
									Arguments: args,
								}
								out = append(out, StreamEvent{Type: EventToolCall, ToolCall: &tc})
							}
						}
					}
				}
			}
		}
	}
	if u, ok := value["usageMetadata"].(map[string]any); ok {
		in := asUint64(u["promptTokenCount"])
		outTok := asUint64(u["candidatesTokenCount"])
		tot := asUint64(u["totalTokenCount"])
		if tot == 0 {
			tot = in + outTok
		}
		out = append(out, StreamEvent{
			Type:  EventUsage,
			Usage: &TokenUsage{InputTokens: in, OutputTokens: outTok, TotalTokens: tot},
		})
	}
	return out
}

func sortedMapKeys[V any](m map[int]V) []int {
	keys := make([]int, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	return keys
}

func asString(v any) string {
	s, _ := v.(string)
	return s
}

func asUint64(v any) uint64 {
	switch n := v.(type) {
	case float64:
		if n < 0 {
			return 0
		}
		return uint64(n)
	case int:
		if n < 0 {
			return 0
		}
		return uint64(n)
	case int64:
		if n < 0 {
			return 0
		}
		return uint64(n)
	case uint64:
		return n
	default:
		return 0
	}
}

func truncateBody(body string) string {
	trimmed := strings.TrimSpace(body)
	runes := []rune(trimmed)
	if len(runes) <= 300 {
		return trimmed
	}
	return string(runes[:300]) + "…"
}
