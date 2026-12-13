package aigateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/url"
	"sort"
	"strconv"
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

	maxResponseBodyBytes = 16 << 20 // 16 MiB cap on non-streaming provider JSON responses
	maxErrorBodyBytes    = 64 << 10 // 64 KiB cap on upstream non-2xx error bodies
	maxSSEEventBytes     = 2 << 20  // 2 MiB cap on accumulated data: lines per SSE event
	maxPendingToolCalls  = 64       // maximum concurrent in-flight tool calls in a stream
	maxPendingToolBytes  = 2 << 20  // 2 MiB cap on aggregate pending tool name+argument bytes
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
	// no API key is configured for the requested provider. Enabled by default in DefaultConfig()
	// and Laravel Register (AI_GATEWAY_MOCK_WHEN_UNCONFIGURED, default: true); a zero-value Config
	// leaves it false so standalone callers explicitly opt in or start from DefaultConfig().
	MockWhenUnconfigured bool

	// ForceMock always serves deterministic offline mock responses without hitting upstream APIs.
	ForceMock bool

	// KeyResolver optionally overrides/prepends API key resolution (e.g. BYOK usersecrets.Vault).
	KeyResolver KeyResolver

	// HTTPClient optionally overrides the underlying HTTP client.
	HTTPClient *http.Client
}

// DefaultConfig returns a Config initialized with the package defaults
// (Timeout: DefaultTimeout, MockWhenUnconfigured: true), matching Laravel Register.
func DefaultConfig() Config {
	return Config{
		Timeout:              DefaultTimeout,
		MockWhenUnconfigured: true,
	}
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

// LogValue prevents structured slog loggers (including JSONHandler) from serializing raw API keys.
func (c Config) LogValue() slog.Value { return slog.StringValue(c.String()) }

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

// ContentBlock preserves an ordered provider-native assistant content block (such as Anthropic
// signed thinking, redacted_thinking, text, or tool_use blocks) for faithful multi-turn
// continuation across extended-thinking tool loops.
type ContentBlock struct {
	Type      string         `json:"type"`
	Text      string         `json:"text,omitempty"`
	Thinking  string         `json:"thinking,omitempty"`
	Signature string         `json:"signature,omitempty"`
	Data      string         `json:"data,omitempty"`
	ID        string         `json:"id,omitempty"`
	Name      string         `json:"name,omitempty"`
	Input     map[string]any `json:"input,omitempty"`
}

// Message is a single turn in a ChatRequest.
type Message struct {
	Role          Role           `json:"role"`
	Content       string         `json:"content"`
	ToolCalls     []ToolCall     `json:"toolCalls,omitempty"`
	ToolCallID    string         `json:"toolCallId,omitempty"`
	ToolName      string         `json:"toolName,omitempty"`
	ContentBlocks []ContentBlock `json:"contentBlocks,omitempty"`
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
	Provider      ProviderID     `json:"provider"`
	Model         string         `json:"model"`
	Text          string         `json:"text"`
	Reasoning     string         `json:"reasoning,omitempty"`
	ToolCalls     []ToolCall     `json:"toolCalls,omitempty"`
	ContentBlocks []ContentBlock `json:"contentBlocks,omitempty"`
	FinishReason  string         `json:"finishReason,omitempty"`
	Usage         *TokenUsage    `json:"usage,omitempty"`
	Mocked        bool           `json:"mocked,omitempty"`
}

// AssistantMessage converts r into a RoleAssistant Message suitable for multi-turn continuation,
// preserving text, tool calls, and any provider-native ContentBlocks (e.g. signed thinking blocks).
func (r *ChatResponse) AssistantMessage() Message {
	if r == nil {
		return Message{Role: RoleAssistant}
	}
	return Message{
		Role:          RoleAssistant,
		Content:       r.Text,
		ToolCalls:     r.ToolCalls,
		ContentBlocks: r.ContentBlocks,
	}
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
	Type          StreamEventType
	Delta         string
	ToolCall      *ToolCall
	Usage         *TokenUsage
	FinishReason  string
	ContentBlocks []ContentBlock
	Err           error
	Mocked        bool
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

func newDefaultHTTPClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout: timeout,
		// Do not follow 3xx redirects automatically: forwarding Authorization / API key headers
		// to arbitrary redirect targets risks credential leakage and SSRF.
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

func (g *Gateway) applyConfig(cfg Config) {
	resolver := cfg.KeyResolver
	if resolver == nil {
		resolver = NewEnvKeyResolver(cfg)
	}
	client := cfg.HTTPClient
	if client == nil {
		client = newDefaultHTTPClient(cfg.effectiveTimeout())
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

	cfg := DefaultConfig()
	cfg.OpenAIAPIKey = env.String("OPENAI_API_KEY", "")
	cfg.AnthropicAPIKey = env.String("ANTHROPIC_API_KEY", "")
	cfg.GeminiAPIKey = env.String("GEMINI_API_KEY", "")
	cfg.GoogleGenerativeAIAPIKey = env.String("GOOGLE_GENERATIVE_AI_API_KEY", "")
	cfg.MistralAPIKey = env.String("MISTRAL_API_KEY", "")
	cfg.GroqAPIKey = env.String("GROQ_API_KEY", "")
	cfg.VercelAPIKey = vercelKey

	cfg.OpenAIBaseURL = env.String("OPENAI_BASE_URL", "")
	cfg.AnthropicBaseURL = env.String("ANTHROPIC_BASE_URL", "")
	cfg.GeminiBaseURL = env.String("GEMINI_BASE_URL", "")
	cfg.MistralBaseURL = env.String("MISTRAL_BASE_URL", "")
	cfg.GroqBaseURL = env.String("GROQ_BASE_URL", "")
	cfg.VercelBaseURL = env.String("AI_GATEWAY_BASE_URL", "")

	cfg.DefaultProvider = env.String("AI_DEFAULT_PROVIDER", "")
	cfg.DefaultModel = env.String("AI_DEFAULT_MODEL", "")
	cfg.Timeout = time.Duration(timeoutSecs) * time.Second
	cfg.MockWhenUnconfigured = env.Bool("AI_GATEWAY_MOCK_WHEN_UNCONFIGURED", cfg.MockWhenUnconfigured)
	cfg.ForceMock = env.Bool("AI_GATEWAY_MOCK", false)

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
		client = newDefaultHTTPClient(cfg.effectiveTimeout())
	}
	return cfg, resolver, client
}

func validateMaxTokens(req ChatRequest) error {
	if req.MaxTokens == nil {
		return nil
	}
	if *req.MaxTokens == 0 {
		return &Error{
			Kind:     ErrKindInvalidRequest,
			Provider: req.Provider,
			Message:  "maxTokens must be greater than 0",
		}
	}
	thinking := ProviderOptionsForIntelligence(req.Provider, req.Model, req.Intelligence)
	if thinking != nil && thinking.BudgetTokens > 0 && *req.MaxTokens <= thinking.BudgetTokens {
		return &Error{
			Kind:     ErrKindInvalidRequest,
			Provider: req.Provider,
			Message:  fmt.Sprintf("maxTokens (%d) must exceed %s thinking budget (%d) for %s intelligence", *req.MaxTokens, req.Provider, thinking.BudgetTokens, req.Intelligence),
		}
	}
	return nil
}

func selectFallbackProviderAndModel(req ChatRequest, cfg Config, explicitProvider, defaultProvider ProviderID) ChatRequest {
	provider := explicitProvider
	if provider == "" {
		if defaultProvider != "" {
			provider = defaultProvider
		} else {
			provider = ProviderOpenAI
		}
	}
	req.Provider = provider
	modelID := strings.TrimSpace(req.Model)
	if modelID == "" || (explicitProvider == "" && modelBelongsToOtherProvider(provider, modelID)) {
		modelID = cfg.DefaultModelFor(provider)
	}
	req.Model = modelID
	req.Intelligence = ResolveIntelligence(provider, req.Model, req.Intelligence)
	return req
}

func prepareRequestWithSnapshot(ctx context.Context, cfg Config, resolver KeyResolver, req ChatRequest) (prepared ChatRequest, apiKey string, useMock bool, err error) {
	if len(req.Messages) == 0 {
		return req, "", false, &Error{
			Kind:    ErrKindInvalidRequest,
			Message: "messages must contain at least one message",
		}
	}

	var explicitProvider ProviderID
	if strings.TrimSpace(string(req.Provider)) != "" {
		p, pErr := ParseProvider(string(req.Provider))
		if pErr != nil {
			return req, "", false, pErr
		}
		explicitProvider = p
	}

	var defaultProvider ProviderID
	if explicitProvider == "" && strings.TrimSpace(cfg.DefaultProvider) != "" {
		p, pErr := ParseProvider(cfg.DefaultProvider)
		if pErr != nil {
			return req, "", false, pErr
		}
		defaultProvider = p
	}

	if cfg.ForceMock {
		req = selectFallbackProviderAndModel(req, cfg, explicitProvider, defaultProvider)
		if err := validateMaxTokens(req); err != nil {
			return req, "", false, err
		}
		return req, "", true, nil
	}

	if directKey := strings.TrimSpace(req.APIKey); directKey != "" {
		req = selectFallbackProviderAndModel(req, cfg, explicitProvider, defaultProvider)
		if err := validateMaxTokens(req); err != nil {
			return req, "", false, err
		}
		return req, directKey, false, nil
	}

	resolved, rErr := ResolveProvider(ctx, resolver, cfg, req.UserID, ProviderSelection{
		Provider:     explicitProvider,
		ModelID:      req.Model,
		Intelligence: req.Intelligence,
	})
	if rErr != nil {
		if (errors.Is(rErr, ErrMissingAPIKey) || errors.Is(rErr, ErrNoProviderConfigured)) && cfg.MockWhenUnconfigured {
			req = selectFallbackProviderAndModel(req, cfg, explicitProvider, defaultProvider)
			if err := validateMaxTokens(req); err != nil {
				return req, "", false, err
			}
			return req, "", true, nil
		}
		return req, "", false, rErr
	}

	req.Provider = resolved.Provider
	req.Model = resolved.ModelID
	req.Intelligence = resolved.Intelligence
	if err := validateMaxTokens(req); err != nil {
		return req, "", false, err
	}
	return req, resolved.APIKey, false, nil
}

// Chat executes a non-streaming chat completion against the resolved provider, or returns
// a deterministic offline mock response when no API key is configured and MockWhenUnconfigured is true.
func (g *Gateway) Chat(ctx context.Context, req ChatRequest) (*ChatResponse, error) {
	cfg, resolver, client := g.snapshot()
	req, apiKey, useMock, err := prepareRequestWithSnapshot(ctx, cfg, resolver, req)
	if err != nil {
		return nil, err
	}
	if useMock {
		return mockChatResponse(req), nil
	}

	url := endpointURL(cfg, req.Provider, req.Model, false)
	payload, err := buildProviderPayloadChecked(req, false)
	if err != nil {
		return nil, err
	}

	httpReq, err := buildHTTPRequest(ctx, req.Provider, url, apiKey, payload)
	if err != nil {
		return nil, err
	}

	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, &Error{Kind: ErrKindHTTP, Provider: req.Provider, Message: "AI provider transport error: " + err.Error(), Err: err}
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodyBytes))
		return nil, &Error{
			Kind:           ErrKindProviderAPI,
			Provider:       req.Provider,
			HTTPStatusCode: resp.StatusCode,
			Message:        fmt.Sprintf("AI provider %q error (HTTP %d): %s", req.Provider, resp.StatusCode, truncateBody(string(raw))),
		}
	}

	bodyBytes, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBodyBytes+1))
	if err != nil {
		return nil, &Error{Kind: ErrKindHTTP, Provider: req.Provider, Message: err.Error(), Err: err}
	}
	if len(bodyBytes) > maxResponseBodyBytes {
		return nil, &Error{
			Kind:           ErrKindProviderAPI,
			Provider:       req.Provider,
			HTTPStatusCode: resp.StatusCode,
			Message:        fmt.Sprintf("AI provider %q response exceeded %d bytes", req.Provider, maxResponseBodyBytes),
		}
	}

	parsed, err := decodeJSONObject(bodyBytes)
	if err != nil {
		return nil, &Error{
			Kind:           ErrKindProviderAPI,
			Provider:       req.Provider,
			HTTPStatusCode: resp.StatusCode,
			Message:        fmt.Sprintf("invalid JSON response from %q: %v", req.Provider, err),
			Err:            err,
		}
	}

	return parseCompletionResponse(req.Provider, req.Model, parsed)
}

// StreamChat executes a streaming chat completion, returning a channel of normalized StreamEvents.
// The channel is always closed when the stream finishes or ctx is canceled.
// When no API key is configured and MockWhenUnconfigured is enabled, StreamChat streams
// deterministic offline token chunks and usage metrics with zero network calls.
func (g *Gateway) StreamChat(ctx context.Context, req ChatRequest) (<-chan StreamEvent, error) {
	cfg, resolver, client := g.snapshot()
	req, apiKey, useMock, err := prepareRequestWithSnapshot(ctx, cfg, resolver, req)
	if err != nil {
		return nil, err
	}
	if useMock {
		return streamMockEvents(ctx, req), nil
	}

	url := endpointURL(cfg, req.Provider, req.Model, true)
	payload, err := buildProviderPayloadChecked(req, true)
	if err != nil {
		return nil, err
	}

	httpReq, err := buildHTTPRequest(ctx, req.Provider, url, apiKey, payload)
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Accept", "text/event-stream")

	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, &Error{Kind: ErrKindHTTP, Provider: req.Provider, Message: "AI provider transport error: " + err.Error(), Err: err}
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		defer resp.Body.Close()
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodyBytes))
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
			if ctx.Err() != nil {
				return false
			}
			select {
			case out <- ev:
				return true
			case <-ctx.Done():
				return false
			}
		}

		openAITools := newToolAccumulator()
		anthropicTools := newToolAccumulator()
		anthropicBlocks := newAnthropicBlockAccumulator()
		var anthropicInputTokens uint64
		var lastFinishReason string
		var geminiTerminal bool

		scanner := bufio.NewScanner(resp.Body)
		// Allow large JSON chunks (up to 2 MiB) in SSE frames.
		scanner.Buffer(make([]byte, 0, 64*1024), maxSSEEventBytes)

		type flushResult int
		const (
			flushContinue flushResult = iota
			flushDone
			flushAbort
		)

		var dataLines []string
		var eventDataBytes int
		flushEvent := func() flushResult {
			if len(dataLines) == 0 {
				return flushContinue
			}
			data := strings.TrimSpace(strings.Join(dataLines, "\n"))
			dataLines = dataLines[:0]
			eventDataBytes = 0
			if data == "" {
				return flushContinue
			}
			if data == "[DONE]" && isOpenAICompatible(req.Provider) {
				return flushDone
			}
			value, err := decodeJSONObject([]byte(data))
			if err != nil {
				emit(StreamEvent{
					Type: EventError,
					Err: &Error{
						Kind:     ErrKindProviderAPI,
						Provider: req.Provider,
						Message:  fmt.Sprintf("AI provider %q returned malformed SSE JSON: %v", req.Provider, err),
						Err:      err,
					},
				})
				return flushAbort
			}

			var (
				deltas []StreamEvent
				isDone bool
			)
			switch req.Provider {
			case ProviderOpenAI, ProviderMistral, ProviderGroq, ProviderVercel:
				deltas, err = parseOpenAISSEChunk(req.Provider, value, openAITools, &lastFinishReason)
			case ProviderAnthropic:
				deltas, isDone, err = parseAnthropicSSEChunk(value, anthropicTools, anthropicBlocks, &anthropicInputTokens, &lastFinishReason)
			case ProviderGemini:
				var isTerminal bool
				deltas, isTerminal, err = parseGeminiSSEChunk(value, &lastFinishReason)
				if isTerminal {
					geminiTerminal = true
				}
			}
			for _, ev := range deltas {
				if !emit(ev) {
					return flushAbort
				}
			}
			if err != nil {
				emit(StreamEvent{Type: EventError, Err: err})
				return flushAbort
			}
			if isDone {
				return flushDone
			}
			return flushContinue
		}

		var sawDone bool
		for scanner.Scan() {
			if ctx.Err() != nil {
				return
			}
			line := strings.TrimSuffix(scanner.Text(), "\r")
			if line == "" {
				switch flushEvent() {
				case flushAbort:
					return
				case flushDone:
					sawDone = true
				}
				if sawDone {
					break
				}
				continue
			}
			if strings.HasPrefix(line, ":") {
				continue
			}
			if rest, ok := strings.CutPrefix(line, "data:"); ok {
				part := strings.TrimPrefix(rest, " ")
				addBytes := len(part)
				if len(dataLines) > 0 {
					addBytes++
				}
				eventDataBytes += addBytes
				if eventDataBytes > maxSSEEventBytes {
					emit(StreamEvent{
						Type: EventError,
						Err: &Error{
							Kind:     ErrKindProviderAPI,
							Provider: req.Provider,
							Message:  fmt.Sprintf("AI provider %q SSE event exceeded %d bytes", req.Provider, maxSSEEventBytes),
						},
					})
					return
				}
				dataLines = append(dataLines, part)
			}
		}
		if !sawDone {
			if err := scanner.Err(); err != nil {
				if ctx.Err() == nil {
					emit(StreamEvent{Type: EventError, Err: &Error{Kind: ErrKindHTTP, Provider: req.Provider, Message: err.Error(), Err: err}})
				}
				return
			}
			if ctx.Err() != nil {
				return
			}
			switch flushEvent() {
			case flushAbort:
				return
			case flushDone:
				sawDone = true
			}
		}
		if ctx.Err() != nil {
			return
		}

		completed := sawDone
		if req.Provider == ProviderGemini {
			completed = geminiTerminal
		}
		if !completed {
			emit(StreamEvent{
				Type: EventError,
				Err: &Error{
					Kind:     ErrKindHTTP,
					Provider: req.Provider,
					Message:  fmt.Sprintf("AI provider %q stream ended unexpectedly before completion", req.Provider),
					Err:      io.ErrUnexpectedEOF,
				},
			})
			return
		}

		for _, idx := range sortedMapKeys(openAITools.calls) {
			tc, err := openAITools.calls[idx].finish(req.Provider)
			if err != nil {
				emit(StreamEvent{Type: EventError, Err: err})
				return
			}
			if !emit(StreamEvent{Type: EventToolCall, ToolCall: &tc}) {
				return
			}
		}

		doneEv := StreamEvent{Type: EventDone, FinishReason: lastFinishReason}
		if req.Provider == ProviderAnthropic {
			doneEv.ContentBlocks = anthropicBlocks.blocks()
		}
		emit(doneEv)
	}()

	return out, nil
}

func isOpenAICompatible(provider ProviderID) bool {
	switch provider {
	case ProviderOpenAI, ProviderMistral, ProviderGroq, ProviderVercel:
		return true
	default:
		return false
	}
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
			if ctx.Err() != nil {
				return false
			}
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

		var (
			reasoningPartID string
			textPartID      string
			reasoningIndex  int
			textIndex       int
			reasoningOpen   bool
			textOpen        bool
			sawDone         bool
			sawError        bool
			finishReason    string
			usageMeta       *TokenUsage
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
					textPartID = ""
				}
				if !reasoningOpen {
					reasoningPartID = fmt.Sprintf("reasoning-%d", reasoningIndex)
					reasoningIndex++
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
					reasoningPartID = ""
				}
				if !textOpen {
					textPartID = fmt.Sprintf("text-%d", textIndex)
					textIndex++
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
					reasoningPartID = ""
				}
				if textOpen {
					if !emit(UIMessageChunk{Type: "text-end", ID: textPartID}) {
						return
					}
					textOpen = false
					textPartID = ""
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
				sawDone = true
				if ev.FinishReason != "" && !sawError {
					finishReason = normalizeUIFinishReason(ev.FinishReason)
				}
			case EventError:
				sawError = true
				finishReason = "error"
				msg := "stream error"
				if ev.Err != nil {
					msg = ev.Err.Error()
				}
				if !emit(UIMessageChunk{Type: "error", ErrorText: msg}) {
					return
				}
			}
		}

		if ctx.Err() != nil {
			return
		}
		if !sawDone && !sawError {
			sawError = true
			finishReason = "error"
			if !emit(UIMessageChunk{Type: "error", ErrorText: "stream ended unexpectedly without completion"}) {
				return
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
			if sawError {
				finishReason = "error"
			} else {
				finishReason = "stop"
			}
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

func normalizeUIFinishReason(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "":
		return ""
	case "stop", "end_turn", "stop_sequence":
		return "stop"
	case "length", "max_tokens":
		return "length"
	case "tool-calls", "tool_calls", "tool_use", "function_call":
		return "tool-calls"
	case "content-filter", "content_filter", "safety", "recitation", "blocklist", "prohibited_content", "spii", "refusal", "image_safety":
		return "content-filter"
	case "error", "malformed_function_call":
		return "error"
	default:
		return "other"
	}
}

// StreamSSEResponse returns a Laravel *web.Response streaming StreamEvents as text/event-stream.
func (g *Gateway) StreamSSEResponse(ctx context.Context, req ChatRequest) (*web.Response, error) {
	streamCtx, cancel := context.WithCancel(ctx)
	events, err := g.StreamChat(streamCtx, req)
	if err != nil {
		cancel()
		return nil, err
	}
	return web.Stream(func(w io.Writer) error {
		defer cancel()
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
	streamCtx, cancel := context.WithCancel(ctx)
	chunks, err := g.StreamUIChunks(streamCtx, req, messageID)
	if err != nil {
		cancel()
		return nil, err
	}
	return web.Stream(func(w io.Writer) error {
		defer cancel()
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
			if ctx.Err() != nil {
				return false
			}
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
		escapedModel := url.PathEscape(model)
		if stream {
			return fmt.Sprintf("%s/models/%s:streamGenerateContent?alt=sse", base, escapedModel)
		}
		return fmt.Sprintf("%s/models/%s:generateContent", base, escapedModel)
	default:
		return base + "/chat/completions"
	}
}

func buildHTTPRequest(ctx context.Context, provider ProviderID, url, apiKey string, payload map[string]any) (*http.Request, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, &Error{Kind: ErrKindInvalidRequest, Provider: provider, Message: "failed to encode AI request payload: " + err.Error(), Err: err}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, &Error{Kind: ErrKindHTTP, Provider: provider, Message: err.Error(), Err: err}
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
	payload, err := buildProviderPayloadChecked(req, stream)
	if err == nil {
		return payload
	}
	clamped := ResolveIntelligence(req.Provider, req.Model, req.Intelligence)
	thinking := ProviderOptionsForIntelligence(req.Provider, req.Model, clamped)
	switch req.Provider {
	case ProviderAnthropic:
		p, _ := buildAnthropicPayload(req, stream, thinking, false)
		return p
	case ProviderGemini:
		p, _ := buildGeminiPayload(req, thinking, false)
		return p
	default:
		p, _ := buildOpenAIPayload(req, stream, thinking, false)
		return p
	}
}

func buildProviderPayloadChecked(req ChatRequest, stream bool) (map[string]any, error) {
	clamped := ResolveIntelligence(req.Provider, req.Model, req.Intelligence)
	thinking := ProviderOptionsForIntelligence(req.Provider, req.Model, clamped)

	switch req.Provider {
	case ProviderAnthropic:
		return buildAnthropicPayload(req, stream, thinking, true)
	case ProviderGemini:
		return buildGeminiPayload(req, thinking, true)
	default:
		return buildOpenAIPayload(req, stream, thinking, true)
	}
}

func buildOpenAIPayload(req ChatRequest, stream bool, thinking *ThinkingOptions, strict bool) (map[string]any, error) {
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
				var argsBytes []byte
				if tc.Arguments == nil {
					argsBytes = []byte("{}")
				} else {
					var err error
					argsBytes, err = json.Marshal(tc.Arguments)
					if err != nil {
						if strict {
							return nil, &Error{
								Kind:     ErrKindInvalidRequest,
								Provider: req.Provider,
								Message:  fmt.Sprintf("failed to serialize arguments for tool %q: %v", tc.Name, err),
								Err:      err,
							}
						}
						argsBytes = []byte("{}")
					}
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
	isReasoning := thinking != nil && (thinking.Provider == ProviderOpenAI || thinking.Provider == ProviderVercel) && thinking.ReasoningEffort != ""
	if stream {
		payload["stream_options"] = map[string]any{"include_usage": true}
	}
	if req.Temperature != nil && !isReasoning {
		payload["temperature"] = *req.Temperature
	}
	if req.MaxTokens != nil {
		if isReasoning {
			payload["max_completion_tokens"] = *req.MaxTokens
		} else {
			payload["max_tokens"] = *req.MaxTokens
		}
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
	if isReasoning {
		payload["reasoning_effort"] = string(thinking.ReasoningEffort)
	}
	return payload, nil
}

func buildAnthropicPayload(req ChatRequest, stream bool, thinking *ThinkingOptions, strict bool) (map[string]any, error) {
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
			if len(msg.ContentBlocks) > 0 {
				blocks := make([]map[string]any, 0, len(msg.ContentBlocks))
				for _, b := range msg.ContentBlocks {
					switch b.Type {
					case "thinking":
						blk := map[string]any{
							"type":     "thinking",
							"thinking": b.Thinking,
						}
						if b.Signature != "" {
							blk["signature"] = b.Signature
						}
						blocks = append(blocks, blk)
					case "redacted_thinking":
						blocks = append(blocks, map[string]any{
							"type": "redacted_thinking",
							"data": b.Data,
						})
					case "text":
						blocks = append(blocks, map[string]any{
							"type": "text",
							"text": b.Text,
						})
					case "tool_use":
						input := b.Input
						if input == nil {
							input = map[string]any{}
						} else if strict {
							if _, err := json.Marshal(input); err != nil {
								return nil, &Error{
									Kind:     ErrKindInvalidRequest,
									Provider: ProviderAnthropic,
									Message:  fmt.Sprintf("failed to serialize arguments for tool %q: %v", b.Name, err),
									Err:      err,
								}
							}
						}
						blocks = append(blocks, map[string]any{
							"type":  "tool_use",
							"id":    b.ID,
							"name":  b.Name,
							"input": input,
						})
					}
				}
				messages = append(messages, map[string]any{"role": "assistant", "content": blocks})
			} else if len(msg.ToolCalls) == 0 {
				messages = append(messages, map[string]any{"role": "assistant", "content": msg.Content})
			} else {
				blocks := make([]map[string]any, 0, len(msg.ToolCalls)+1)
				if msg.Content != "" {
					blocks = append(blocks, map[string]any{"type": "text", "text": msg.Content})
				}
				for _, tc := range msg.ToolCalls {
					input := tc.Arguments
					if input == nil {
						input = map[string]any{}
					} else if strict {
						if _, err := json.Marshal(input); err != nil {
							return nil, &Error{
								Kind:     ErrKindInvalidRequest,
								Provider: ProviderAnthropic,
								Message:  fmt.Sprintf("failed to serialize arguments for tool %q: %v", tc.Name, err),
								Err:      err,
							}
						}
					}
					blocks = append(blocks, map[string]any{
						"type":  "tool_use",
						"id":    tc.ID,
						"name":  tc.Name,
						"input": input,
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
	var maxTokens uint32
	if req.MaxTokens != nil {
		maxTokens = *req.MaxTokens
	} else {
		maxTokens = uint32(defaultAnthropicMaxTokens)
		if budget > 0 && maxTokens <= budget {
			maxTokens = budget + 1024
		}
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
	return payload, nil
}

func buildGeminiPayload(req ChatRequest, thinking *ThinkingOptions, strict bool) (map[string]any, error) {
	var systemParts []string
	if sys := strings.TrimSpace(req.System); sys != "" {
		systemParts = append(systemParts, sys)
	}

	contents := make([]map[string]any, 0, len(req.Messages))
	toolCallNames := make(map[string]string)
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
				if tc.ID != "" && tc.Name != "" {
					toolCallNames[tc.ID] = tc.Name
				}
				args := tc.Arguments
				if args == nil {
					args = map[string]any{}
				} else if strict {
					if _, err := json.Marshal(args); err != nil {
						return nil, &Error{
							Kind:     ErrKindInvalidRequest,
							Provider: ProviderGemini,
							Message:  fmt.Sprintf("failed to serialize arguments for tool %q: %v", tc.Name, err),
							Err:      err,
						}
					}
				}
				parts = append(parts, map[string]any{
					"functionCall": map[string]any{
						"name": tc.Name,
						"args": args,
					},
				})
			}
			if len(parts) > 0 {
				contents = append(contents, map[string]any{"role": "model", "parts": parts})
			}
		case RoleTool:
			var respVal any
			if err := decodeJSONValue([]byte(msg.Content), &respVal); err != nil {
				respVal = map[string]any{"result": msg.Content}
			} else if _, isObj := respVal.(map[string]any); !isObj {
				respVal = map[string]any{"result": respVal}
			}
			name := strings.TrimSpace(msg.ToolName)
			if name == "" && msg.ToolCallID != "" {
				name = toolCallNames[msg.ToolCallID]
			}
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
	return payload, nil
}

type anthropicBlockState struct {
	blockType string
	text      strings.Builder
	thinking  strings.Builder
	signature strings.Builder
	data      string
	toolCall  *ToolCall
}

type anthropicBlockAccumulator struct {
	blocksByIndex map[int]*anthropicBlockState
	totalBytes    int
}

func newAnthropicBlockAccumulator() *anthropicBlockAccumulator {
	return &anthropicBlockAccumulator{blocksByIndex: make(map[int]*anthropicBlockState)}
}

func (a *anthropicBlockAccumulator) getOrCreate(idx int, blockType string) *anthropicBlockState {
	if b, ok := a.blocksByIndex[idx]; ok {
		if b.blockType == "" {
			b.blockType = blockType
		}
		return b
	}
	b := &anthropicBlockState{blockType: blockType}
	a.blocksByIndex[idx] = b
	return b
}

func (a *anthropicBlockAccumulator) addBytes(n int) error {
	if n <= 0 {
		return nil
	}
	a.totalBytes += n
	if a.totalBytes > maxResponseBodyBytes {
		return &Error{
			Kind:     ErrKindProviderAPI,
			Provider: ProviderAnthropic,
			Message:  fmt.Sprintf("AI provider %q stream content exceeded %d bytes", ProviderAnthropic, maxResponseBodyBytes),
		}
	}
	return nil
}

func (a *anthropicBlockAccumulator) blocks() []ContentBlock {
	if len(a.blocksByIndex) == 0 {
		return nil
	}
	indices := sortedMapKeys(a.blocksByIndex)
	out := make([]ContentBlock, 0, len(indices))
	for _, idx := range indices {
		b := a.blocksByIndex[idx]
		switch b.blockType {
		case "thinking":
			out = append(out, ContentBlock{
				Type:      "thinking",
				Thinking:  b.thinking.String(),
				Signature: b.signature.String(),
			})
		case "redacted_thinking":
			out = append(out, ContentBlock{
				Type: "redacted_thinking",
				Data: b.data,
			})
		case "text":
			out = append(out, ContentBlock{
				Type: "text",
				Text: b.text.String(),
			})
		case "tool_use":
			if b.toolCall != nil {
				out = append(out, ContentBlock{
					Type:  "tool_use",
					ID:    b.toolCall.ID,
					Name:  b.toolCall.Name,
					Input: b.toolCall.Arguments,
				})
			}
		}
	}
	return out
}

type toolAccumulator struct {
	calls      map[int]*partialToolCall
	totalBytes int
}

func newToolAccumulator() *toolAccumulator {
	return &toolAccumulator{calls: make(map[int]*partialToolCall)}
}

func (a *toolAccumulator) getOrCreate(provider ProviderID, idx int) (*partialToolCall, error) {
	if entry, ok := a.calls[idx]; ok {
		return entry, nil
	}
	if len(a.calls) >= maxPendingToolCalls {
		return nil, &Error{
			Kind:     ErrKindProviderAPI,
			Provider: provider,
			Message:  fmt.Sprintf("AI provider %q exceeded %d pending tool calls", provider, maxPendingToolCalls),
		}
	}
	entry := &partialToolCall{}
	a.calls[idx] = entry
	return entry, nil
}

func (a *toolAccumulator) addBytes(provider ProviderID, n int) error {
	if n <= 0 {
		return nil
	}
	a.totalBytes += n
	if a.totalBytes > maxPendingToolBytes {
		return &Error{
			Kind:     ErrKindProviderAPI,
			Provider: provider,
			Message:  fmt.Sprintf("AI provider %q pending tool call payload exceeded %d bytes", provider, maxPendingToolBytes),
		}
	}
	return nil
}

func (a *toolAccumulator) take(idx int) (*partialToolCall, bool) {
	entry, ok := a.calls[idx]
	if !ok {
		return nil, false
	}
	delete(a.calls, idx)
	released := len(entry.id) + entry.name.Len() + entry.argsJSON.Len()
	if released >= a.totalBytes {
		a.totalBytes = 0
	} else {
		a.totalBytes -= released
	}
	return entry, true
}

type partialToolCall struct {
	id            string
	name          strings.Builder
	argsJSON      strings.Builder
	startInput    map[string]any
	hasStartInput bool
}

func decodeJSONValue(raw []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		if err == nil {
			return errors.New("unexpected trailing JSON token")
		}
		return err
	}
	return nil
}

func decodeJSONObject(raw []byte) (map[string]any, error) {
	var obj map[string]any
	if err := decodeJSONValue(raw, &obj); err != nil {
		return nil, err
	}
	if obj == nil {
		return nil, errors.New("expected JSON object, got null")
	}
	return obj, nil
}

func parseToolArgumentsJSON(provider ProviderID, toolName, raw string) (map[string]any, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, &Error{
			Kind:     ErrKindProviderAPI,
			Provider: provider,
			Message:  fmt.Sprintf("AI provider %q returned empty JSON arguments for tool %q", provider, toolName),
		}
	}
	args, err := decodeJSONObject([]byte(trimmed))
	if err != nil {
		return nil, &Error{
			Kind:     ErrKindProviderAPI,
			Provider: provider,
			Message:  fmt.Sprintf("AI provider %q returned malformed JSON arguments for tool %q: %v", provider, toolName, err),
			Err:      err,
		}
	}
	return args, nil
}

func (p *partialToolCall) finish(provider ProviderID) (ToolCall, error) {
	name := strings.TrimSpace(p.name.String())
	if name == "" {
		return ToolCall{}, &Error{
			Kind:     ErrKindProviderAPI,
			Provider: provider,
			Message:  fmt.Sprintf("AI provider %q returned tool call with empty name", provider),
		}
	}
	id := p.id
	if id == "" {
		id = "call_" + strings.ReplaceAll(uuid.NewString(), "-", "")
	}
	rawArgs := strings.TrimSpace(p.argsJSON.String())
	var (
		args map[string]any
		err  error
	)
	if rawArgs == "" && provider == ProviderAnthropic && p.hasStartInput {
		args = p.startInput
	} else {
		args, err = parseToolArgumentsJSON(provider, name, rawArgs)
		if err != nil {
			return ToolCall{}, err
		}
	}
	return ToolCall{
		ID:        id,
		Name:      name,
		Arguments: args,
	}, nil
}

func extractProviderError(provider ProviderID, errVal any, stream bool) error {
	var msg string
	var status int
	switch v := errVal.(type) {
	case string:
		msg = strings.TrimSpace(v)
	case map[string]any:
		msg = strings.TrimSpace(asString(v["message"]))
		if msg == "" {
			if t := strings.TrimSpace(asString(v["type"])); t != "" {
				msg = t
			}
		}
		if code := asUint64(v["code"]); code > 0 && code < 1000 {
			status = int(code)
		}
		if msg == "" {
			if raw, err := json.Marshal(v); err == nil {
				msg = truncateBody(string(raw))
			}
		}
	default:
		msg = truncateBody(fmt.Sprint(v))
	}
	if msg == "" {
		if stream {
			msg = "upstream stream error"
		} else {
			msg = "upstream provider error"
		}
	}
	prefix := "error"
	if stream {
		prefix = "stream error"
	}
	return &Error{
		Kind:           ErrKindProviderAPI,
		Provider:       provider,
		HTTPStatusCode: status,
		Message:        fmt.Sprintf("AI provider %q %s: %s", provider, prefix, msg),
	}
}

func parseGeminiFunctionCall(fc map[string]any) (ToolCall, error) {
	name := strings.TrimSpace(asString(fc["name"]))
	if name == "" {
		return ToolCall{}, &Error{
			Kind:     ErrKindProviderAPI,
			Provider: ProviderGemini,
			Message:  `AI provider "gemini" returned functionCall with empty name`,
		}
	}
	var args map[string]any
	if rawArgs, hasArgs := fc["args"]; hasArgs {
		m, ok := rawArgs.(map[string]any)
		if !ok || m == nil {
			return ToolCall{}, &Error{
				Kind:     ErrKindProviderAPI,
				Provider: ProviderGemini,
				Message:  fmt.Sprintf("AI provider \"gemini\" returned non-object args for functionCall %q", name),
			}
		}
		args = m
	} else {
		args = map[string]any{}
	}
	return ToolCall{
		ID:        "call_" + strings.ReplaceAll(uuid.NewString(), "-", ""),
		Name:      name,
		Arguments: args,
	}, nil
}

func parseCompletionResponse(provider ProviderID, model string, body map[string]any) (*ChatResponse, error) {
	if body == nil {
		return nil, &Error{
			Kind:     ErrKindProviderAPI,
			Provider: provider,
			Message:  fmt.Sprintf("AI provider %q returned empty response envelope", provider),
		}
	}

	switch provider {
	case ProviderAnthropic:
		if asString(body["type"]) == "error" || body["error"] != nil {
			errVal := body["error"]
			if errVal == nil {
				errVal = body
			}
			return nil, extractProviderError(ProviderAnthropic, errVal, false)
		}
		rawContent, hasContent := body["content"]
		if !hasContent {
			return nil, &Error{
				Kind:     ErrKindProviderAPI,
				Provider: ProviderAnthropic,
				Message:  `AI provider "anthropic" response missing content array`,
			}
		}
		blocks, ok := rawContent.([]any)
		if !ok {
			return nil, &Error{
				Kind:     ErrKindProviderAPI,
				Provider: ProviderAnthropic,
				Message:  `AI provider "anthropic" response has non-array content field`,
			}
		}
		var text, reasoning strings.Builder
		var toolCalls []ToolCall
		contentBlocks := make([]ContentBlock, 0, len(blocks))
		for _, raw := range blocks {
			block, ok := raw.(map[string]any)
			if !ok {
				return nil, &Error{
					Kind:     ErrKindProviderAPI,
					Provider: ProviderAnthropic,
					Message:  `AI provider "anthropic" content array contains non-object block`,
				}
			}
			switch asString(block["type"]) {
			case "text":
				t := asString(block["text"])
				text.WriteString(t)
				contentBlocks = append(contentBlocks, ContentBlock{Type: "text", Text: t})
			case "thinking":
				t := asString(block["thinking"])
				sig := asString(block["signature"])
				reasoning.WriteString(t)
				contentBlocks = append(contentBlocks, ContentBlock{Type: "thinking", Thinking: t, Signature: sig})
			case "redacted_thinking":
				contentBlocks = append(contentBlocks, ContentBlock{Type: "redacted_thinking", Data: asString(block["data"])})
			case "tool_use":
				id := strings.TrimSpace(asString(block["id"]))
				name := strings.TrimSpace(asString(block["name"]))
				if id == "" || name == "" {
					return nil, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: ProviderAnthropic,
						Message:  `AI provider "anthropic" returned tool_use block missing id or name`,
					}
				}
				rawInput, hasInput := block["input"]
				if !hasInput {
					return nil, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: ProviderAnthropic,
						Message:  fmt.Sprintf("AI provider \"anthropic\" returned tool_use %q missing input object", name),
					}
				}
				args, ok := rawInput.(map[string]any)
				if !ok || args == nil {
					return nil, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: ProviderAnthropic,
						Message:  fmt.Sprintf("AI provider \"anthropic\" returned non-object input for tool_use %q", name),
					}
				}
				toolCalls = append(toolCalls, ToolCall{ID: id, Name: name, Arguments: args})
				contentBlocks = append(contentBlocks, ContentBlock{Type: "tool_use", ID: id, Name: name, Input: args})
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
			Provider:      provider,
			Model:         m,
			Text:          text.String(),
			Reasoning:     reasoning.String(),
			ToolCalls:     toolCalls,
			ContentBlocks: contentBlocks,
			FinishReason:  asString(body["stop_reason"]),
			Usage:         usage,
		}, nil

	case ProviderGemini:
		if errVal, ok := body["error"]; ok && errVal != nil {
			return nil, extractProviderError(ProviderGemini, errVal, false)
		}
		var blockReason string
		if rawPF, hasPF := body["promptFeedback"]; hasPF && rawPF != nil {
			pf, ok := rawPF.(map[string]any)
			if !ok {
				return nil, &Error{
					Kind:     ErrKindProviderAPI,
					Provider: ProviderGemini,
					Message:  `AI provider "gemini" returned non-object promptFeedback`,
				}
			}
			blockReason = strings.TrimSpace(asString(pf["blockReason"]))
		}

		var text, reasoning strings.Builder
		var toolCalls []ToolCall
		var finishReason string
		var hasCandidates bool

		if rawCands, exists := body["candidates"]; exists && rawCands != nil {
			candidates, ok := rawCands.([]any)
			if !ok {
				return nil, &Error{
					Kind:     ErrKindProviderAPI,
					Provider: ProviderGemini,
					Message:  `AI provider "gemini" returned non-array candidates`,
				}
			}
			if len(candidates) > 0 {
				hasCandidates = true
				cand, ok := candidates[0].(map[string]any)
				if !ok {
					return nil, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: ProviderGemini,
						Message:  `AI provider "gemini" returned non-object candidate`,
					}
				}
				finishReason = asString(cand["finishReason"])
				if rawContent, hasContent := cand["content"]; hasContent && rawContent != nil {
					content, ok := rawContent.(map[string]any)
					if !ok {
						return nil, &Error{
							Kind:     ErrKindProviderAPI,
							Provider: ProviderGemini,
							Message:  `AI provider "gemini" returned non-object candidate content`,
						}
					}
					if rawParts, hasParts := content["parts"]; hasParts && rawParts != nil {
						parts, ok := rawParts.([]any)
						if !ok {
							return nil, &Error{
								Kind:     ErrKindProviderAPI,
								Provider: ProviderGemini,
								Message:  `AI provider "gemini" returned non-array content parts`,
							}
						}
						for _, raw := range parts {
							part, ok := raw.(map[string]any)
							if !ok {
								return nil, &Error{
									Kind:     ErrKindProviderAPI,
									Provider: ProviderGemini,
									Message:  `AI provider "gemini" content parts contains non-object item`,
								}
							}
							if thought, _ := part["thought"].(bool); thought {
								reasoning.WriteString(asString(part["text"]))
							} else if t := asString(part["text"]); t != "" {
								text.WriteString(t)
							} else if rawFC, hasFC := part["functionCall"]; hasFC && rawFC != nil {
								fc, ok := rawFC.(map[string]any)
								if !ok {
									return nil, &Error{
										Kind:     ErrKindProviderAPI,
										Provider: ProviderGemini,
										Message:  `AI provider "gemini" returned non-object functionCall`,
									}
								}
								tc, err := parseGeminiFunctionCall(fc)
								if err != nil {
									return nil, err
								}
								toolCalls = append(toolCalls, tc)
							}
						}
					}
				}
			}
		}

		if !hasCandidates {
			if blockReason == "" {
				return nil, &Error{
					Kind:     ErrKindProviderAPI,
					Provider: ProviderGemini,
					Message:  `AI provider "gemini" response missing candidates and promptFeedback.blockReason`,
				}
			}
			finishReason = blockReason
		} else if finishReason == "" && blockReason != "" {
			finishReason = blockReason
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
		}, nil

	default:
		if errVal, ok := body["error"]; ok && errVal != nil {
			return nil, extractProviderError(provider, errVal, false)
		}
		rawChoices, hasChoices := body["choices"]
		if !hasChoices {
			return nil, &Error{
				Kind:     ErrKindProviderAPI,
				Provider: provider,
				Message:  fmt.Sprintf("AI provider %q response missing choices array", provider),
			}
		}
		choices, ok := rawChoices.([]any)
		if !ok || len(choices) == 0 {
			return nil, &Error{
				Kind:     ErrKindProviderAPI,
				Provider: provider,
				Message:  fmt.Sprintf("AI provider %q response has empty or non-array choices", provider),
			}
		}
		ch, ok := choices[0].(map[string]any)
		if !ok {
			return nil, &Error{
				Kind:     ErrKindProviderAPI,
				Provider: provider,
				Message:  fmt.Sprintf("AI provider %q response has non-object choice", provider),
			}
		}
		msg, ok := ch["message"].(map[string]any)
		if !ok {
			return nil, &Error{
				Kind:     ErrKindProviderAPI,
				Provider: provider,
				Message:  fmt.Sprintf("AI provider %q response choice missing message object", provider),
			}
		}

		var text, reasoning string
		var toolCalls []ToolCall
		finishReason := asString(ch["finish_reason"])
		if rawContent, hasContent := msg["content"]; hasContent && rawContent != nil {
			s, ok := rawContent.(string)
			if !ok {
				return nil, &Error{
					Kind:     ErrKindProviderAPI,
					Provider: provider,
					Message:  fmt.Sprintf("AI provider %q response message has non-string content", provider),
				}
			}
			text = s
		}
		reasoning = asString(msg["reasoning_content"])
		if reasoning == "" {
			reasoning = asString(msg["reasoning"])
		}
		if rawCalls, hasCalls := msg["tool_calls"]; hasCalls && rawCalls != nil {
			calls, ok := rawCalls.([]any)
			if !ok {
				return nil, &Error{
					Kind:     ErrKindProviderAPI,
					Provider: provider,
					Message:  fmt.Sprintf("AI provider %q response message has non-array tool_calls", provider),
				}
			}
			for _, raw := range calls {
				item, ok := raw.(map[string]any)
				if !ok {
					return nil, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: provider,
						Message:  fmt.Sprintf("AI provider %q tool_calls contains non-object item", provider),
					}
				}
				id := strings.TrimSpace(asString(item["id"]))
				fn, ok := item["function"].(map[string]any)
				if !ok {
					return nil, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: provider,
						Message:  fmt.Sprintf("AI provider %q tool call missing function object", provider),
					}
				}
				name := strings.TrimSpace(asString(fn["name"]))
				if id == "" || name == "" {
					return nil, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: provider,
						Message:  fmt.Sprintf("AI provider %q tool call missing id or function name", provider),
					}
				}
				rawArgs, hasArgs := fn["arguments"]
				if !hasArgs {
					return nil, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: provider,
						Message:  fmt.Sprintf("AI provider %q tool call %q missing arguments string", provider, name),
					}
				}
				argStr, ok := rawArgs.(string)
				if !ok {
					return nil, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: provider,
						Message:  fmt.Sprintf("AI provider %q tool call %q has non-string arguments", provider, name),
					}
				}
				args, err := parseToolArgumentsJSON(provider, name, argStr)
				if err != nil {
					return nil, err
				}
				toolCalls = append(toolCalls, ToolCall{ID: id, Name: name, Arguments: args})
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
		}, nil
	}
}

func parseOpenAISSEChunk(provider ProviderID, value map[string]any, pending *toolAccumulator, lastFinishReason *string) ([]StreamEvent, error) {
	if errVal, ok := value["error"]; ok && errVal != nil {
		return nil, extractProviderError(provider, errVal, true)
	}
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
		return out, nil
	}
	choice, ok := choices[0].(map[string]any)
	if !ok {
		return out, nil
	}
	if reason := asString(choice["finish_reason"]); reason != "" {
		*lastFinishReason = reason
	}
	delta, ok := choice["delta"].(map[string]any)
	if !ok {
		return out, nil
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
	if rawCalls, hasCalls := delta["tool_calls"]; hasCalls && rawCalls != nil {
		calls, ok := rawCalls.([]any)
		if !ok {
			return out, &Error{
				Kind:     ErrKindProviderAPI,
				Provider: provider,
				Message:  fmt.Sprintf("AI provider %q stream delta has non-array tool_calls", provider),
			}
		}
		for _, raw := range calls {
			call, ok := raw.(map[string]any)
			if !ok {
				return out, &Error{
					Kind:     ErrKindProviderAPI,
					Provider: provider,
					Message:  fmt.Sprintf("AI provider %q stream tool_calls contains non-object item", provider),
				}
			}
			var callID string
			if rawID, hasID := call["id"]; hasID && rawID != nil {
				s, ok := rawID.(string)
				if !ok {
					return out, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: provider,
						Message:  fmt.Sprintf("AI provider %q stream tool_call has non-string id", provider),
					}
				}
				callID = s
			}
			var idx int
			if rawIdx, hasIdx := call["index"]; hasIdx && rawIdx != nil {
				parsedIdx, ok := parseNonNegativeInt(rawIdx)
				if !ok {
					return out, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: provider,
						Message:  fmt.Sprintf("AI provider %q stream tool_call has invalid index", provider),
					}
				}
				idx = parsedIdx
			} else if callID != "" {
				idx = -1
				for k, existing := range pending.calls {
					if existing.id == callID {
						idx = k
						break
					}
				}
				if idx < 0 {
					idx = 0
					for {
						if _, exists := pending.calls[idx]; !exists {
							break
						}
						idx++
					}
				}
			} else {
				switch len(pending.calls) {
				case 0:
					idx = 0
				case 1:
					for k := range pending.calls {
						idx = k
					}
				default:
					return out, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: provider,
						Message:  fmt.Sprintf("AI provider %q returned ambiguous tool_call fragment missing both index and id with %d pending calls", provider, len(pending.calls)),
					}
				}
			}
			entry, err := pending.getOrCreate(provider, idx)
			if err != nil {
				return out, err
			}
			if callID != "" {
				if diff := len(callID) - len(entry.id); diff > 0 {
					if err := pending.addBytes(provider, diff); err != nil {
						return out, err
					}
				}
				entry.id = callID
			}
			if rawFn, hasFn := call["function"]; hasFn && rawFn != nil {
				fn, ok := rawFn.(map[string]any)
				if !ok {
					return out, &Error{
						Kind:     ErrKindProviderAPI,
						Provider: provider,
						Message:  fmt.Sprintf("AI provider %q stream tool_call has non-object function", provider),
					}
				}
				if rawName, hasName := fn["name"]; hasName && rawName != nil {
					name, ok := rawName.(string)
					if !ok {
						return out, &Error{
							Kind:     ErrKindProviderAPI,
							Provider: provider,
							Message:  fmt.Sprintf("AI provider %q stream tool_call has non-string function name", provider),
						}
					}
					if name != "" {
						if err := pending.addBytes(provider, len(name)); err != nil {
							return out, err
						}
						entry.name.WriteString(name)
					}
				}
				if rawArgs, hasArgs := fn["arguments"]; hasArgs && rawArgs != nil {
					args, ok := rawArgs.(string)
					if !ok {
						return out, &Error{
							Kind:     ErrKindProviderAPI,
							Provider: provider,
							Message:  fmt.Sprintf("AI provider %q stream tool_call has non-string function arguments", provider),
						}
					}
					if args != "" {
						if err := pending.addBytes(provider, len(args)); err != nil {
							return out, err
						}
						entry.argsJSON.WriteString(args)
					}
				}
			}
		}
	}
	return out, nil
}

func parseAnthropicSSEChunk(
	value map[string]any,
	pending *toolAccumulator,
	blocks *anthropicBlockAccumulator,
	inputTokens *uint64,
	lastFinishReason *string,
) ([]StreamEvent, bool, error) {
	var out []StreamEvent
	switch asString(value["type"]) {
	case "error":
		errVal := value["error"]
		if errVal == nil {
			errVal = value
		}
		return nil, false, extractProviderError(ProviderAnthropic, errVal, true)
	case "message_start":
		if msg, ok := value["message"].(map[string]any); ok {
			if u, ok := msg["usage"].(map[string]any); ok {
				*inputTokens = asUint64(u["input_tokens"])
			}
		}
	case "content_block_start":
		idx := int(asUint64(value["index"]))
		if block, ok := value["content_block"].(map[string]any); ok {
			switch asString(block["type"]) {
			case "thinking":
				st := blocks.getOrCreate(idx, "thinking")
				if t := asString(block["thinking"]); t != "" {
					if err := blocks.addBytes(len(t)); err != nil {
						return out, false, err
					}
					st.thinking.WriteString(t)
					out = append(out, StreamEvent{Type: EventReasoningDelta, Delta: t})
				}
				if sig := asString(block["signature"]); sig != "" {
					if err := blocks.addBytes(len(sig)); err != nil {
						return out, false, err
					}
					st.signature.WriteString(sig)
				}
			case "redacted_thinking":
				st := blocks.getOrCreate(idx, "redacted_thinking")
				data := asString(block["data"])
				if err := blocks.addBytes(len(data)); err != nil {
					return out, false, err
				}
				st.data = data
			case "text":
				st := blocks.getOrCreate(idx, "text")
				if t := asString(block["text"]); t != "" {
					if err := blocks.addBytes(len(t)); err != nil {
						return out, false, err
					}
					st.text.WriteString(t)
					out = append(out, StreamEvent{Type: EventTextDelta, Delta: t})
				}
			case "tool_use":
				blocks.getOrCreate(idx, "tool_use")
				entry, err := pending.getOrCreate(ProviderAnthropic, idx)
				if err != nil {
					return out, false, err
				}
				if id := asString(block["id"]); id != "" {
					if diff := len(id) - len(entry.id); diff > 0 {
						if err := pending.addBytes(ProviderAnthropic, diff); err != nil {
							return out, false, err
						}
					}
					entry.id = id
				}
				if name := asString(block["name"]); name != "" {
					if diff := len(name) - entry.name.Len(); diff > 0 {
						if err := pending.addBytes(ProviderAnthropic, diff); err != nil {
							return out, false, err
						}
					}
					entry.name.Reset()
					entry.name.WriteString(name)
				}
				if rawInput, hasInput := block["input"]; hasInput {
					inp, ok := rawInput.(map[string]any)
					if !ok || inp == nil {
						return out, false, &Error{
							Kind:     ErrKindProviderAPI,
							Provider: ProviderAnthropic,
							Message:  `AI provider "anthropic" content_block_start tool_use has non-object input`,
						}
					}
					entry.startInput = inp
					entry.hasStartInput = true
				}
			}
		}
	case "content_block_delta":
		idx := int(asUint64(value["index"]))
		if delta, ok := value["delta"].(map[string]any); ok {
			switch asString(delta["type"]) {
			case "text_delta":
				if t := asString(delta["text"]); t != "" {
					st := blocks.getOrCreate(idx, "text")
					if err := blocks.addBytes(len(t)); err != nil {
						return out, false, err
					}
					st.text.WriteString(t)
					out = append(out, StreamEvent{Type: EventTextDelta, Delta: t})
				}
			case "thinking_delta":
				if t := asString(delta["thinking"]); t != "" {
					st := blocks.getOrCreate(idx, "thinking")
					if err := blocks.addBytes(len(t)); err != nil {
						return out, false, err
					}
					st.thinking.WriteString(t)
					out = append(out, StreamEvent{Type: EventReasoningDelta, Delta: t})
				}
			case "signature_delta":
				if sig := asString(delta["signature"]); sig != "" {
					st := blocks.getOrCreate(idx, "thinking")
					if err := blocks.addBytes(len(sig)); err != nil {
						return out, false, err
					}
					st.signature.WriteString(sig)
				}
			case "input_json_delta":
				if rawPartial, hasPartial := delta["partial_json"]; hasPartial && rawPartial != nil {
					partial, ok := rawPartial.(string)
					if !ok {
						return out, false, &Error{
							Kind:     ErrKindProviderAPI,
							Provider: ProviderAnthropic,
							Message:  `AI provider "anthropic" input_json_delta has non-string partial_json`,
						}
					}
					if partial != "" {
						if entry, ok := pending.calls[idx]; ok {
							if err := pending.addBytes(ProviderAnthropic, len(partial)); err != nil {
								return out, false, err
							}
							entry.argsJSON.WriteString(partial)
						}
					}
				}
			}
		}
	case "content_block_stop":
		idx := int(asUint64(value["index"]))
		if completed, ok := pending.take(idx); ok {
			tc, err := completed.finish(ProviderAnthropic)
			if err != nil {
				return out, false, err
			}
			st := blocks.getOrCreate(idx, "tool_use")
			tcCopy := tc
			st.toolCall = &tcCopy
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
	case "message_stop":
		if len(pending.calls) > 0 {
			return out, false, &Error{
				Kind:     ErrKindProviderAPI,
				Provider: ProviderAnthropic,
				Message:  `AI provider "anthropic" received message_stop with unclosed tool_use block`,
			}
		}
		return out, true, nil
	}
	return out, false, nil
}

func parseGeminiSSEChunk(value map[string]any, lastFinishReason *string) ([]StreamEvent, bool, error) {
	if errVal, ok := value["error"]; ok && errVal != nil {
		return nil, false, extractProviderError(ProviderGemini, errVal, true)
	}
	var out []StreamEvent
	var terminal bool

	if rawPF, hasPF := value["promptFeedback"]; hasPF && rawPF != nil {
		pf, ok := rawPF.(map[string]any)
		if !ok {
			return out, false, &Error{
				Kind:     ErrKindProviderAPI,
				Provider: ProviderGemini,
				Message:  `AI provider "gemini" stream chunk has non-object promptFeedback`,
			}
		}
		if reason := strings.TrimSpace(asString(pf["blockReason"])); reason != "" {
			*lastFinishReason = reason
			terminal = true
		}
	}

	if rawCands, hasCands := value["candidates"]; hasCands && rawCands != nil {
		candidates, ok := rawCands.([]any)
		if !ok {
			return out, false, &Error{
				Kind:     ErrKindProviderAPI,
				Provider: ProviderGemini,
				Message:  `AI provider "gemini" stream chunk has non-array candidates`,
			}
		}
		if len(candidates) > 0 {
			cand, ok := candidates[0].(map[string]any)
			if !ok {
				return out, false, &Error{
					Kind:     ErrKindProviderAPI,
					Provider: ProviderGemini,
					Message:  `AI provider "gemini" stream chunk has non-object candidate`,
				}
			}
			if reason := strings.TrimSpace(asString(cand["finishReason"])); reason != "" {
				*lastFinishReason = reason
				terminal = true
			}
			if content, ok := cand["content"].(map[string]any); ok {
				if parts, ok := content["parts"].([]any); ok {
					for _, raw := range parts {
						part, ok := raw.(map[string]any)
						if !ok {
							return out, false, &Error{
								Kind:     ErrKindProviderAPI,
								Provider: ProviderGemini,
								Message:  `AI provider "gemini" stream chunk has non-object part`,
							}
						}
						if thought, _ := part["thought"].(bool); thought {
							if t := asString(part["text"]); t != "" {
								out = append(out, StreamEvent{Type: EventReasoningDelta, Delta: t})
							}
						} else if t := asString(part["text"]); t != "" {
							out = append(out, StreamEvent{Type: EventTextDelta, Delta: t})
						} else if rawFC, hasFC := part["functionCall"]; hasFC && rawFC != nil {
							fc, ok := rawFC.(map[string]any)
							if !ok {
								return out, false, &Error{
									Kind:     ErrKindProviderAPI,
									Provider: ProviderGemini,
									Message:  `AI provider "gemini" stream chunk has non-object functionCall`,
								}
							}
							tc, err := parseGeminiFunctionCall(fc)
							if err != nil {
								return out, false, err
							}
							out = append(out, StreamEvent{Type: EventToolCall, ToolCall: &tc})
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
	return out, terminal, nil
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

func parseNonNegativeInt(v any) (int, bool) {
	switch n := v.(type) {
	case json.Number:
		i, err := strconv.ParseInt(n.String(), 10, 64)
		if err != nil || i < 0 {
			return 0, false
		}
		return int(i), true
	case int:
		if n < 0 {
			return 0, false
		}
		return n, true
	case int64:
		if n < 0 {
			return 0, false
		}
		return int(n), true
	case uint64:
		if n > math.MaxInt {
			return 0, false
		}
		return int(n), true
	case float64:
		if n < 0 || math.IsNaN(n) || math.IsInf(n, 0) || math.Trunc(n) != n {
			return 0, false
		}
		return int(n), true
	default:
		return 0, false
	}
}

func asUint64(v any) uint64 {
	switch n := v.(type) {
	case json.Number:
		if u, err := strconv.ParseUint(n.String(), 10, 64); err == nil {
			return u
		}
		if f, err := n.Float64(); err == nil && f >= 0 && !math.IsNaN(f) && !math.IsInf(f, 0) {
			return uint64(f)
		}
		return 0
	case float64:
		if n < 0 || math.IsNaN(n) || math.IsInf(n, 0) {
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
