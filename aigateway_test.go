package aigateway_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	laravel "go.laravel.com"
	"go.laravel.com/config"
	"go.laravel.com/routing"
	"go.laravel.com/web"

	"github.com/kitze/laravel-go-ai-gateway"
)

func TestCatalogIntelligenceAndPayloadBuilders(t *testing.T) {
	t.Parallel()

	catalog := aigateway.FullCatalog()
	if len(catalog) != 6 {
		t.Fatalf("len(FullCatalog()) = %d, want 6", len(catalog))
	}
	if len(aigateway.ListModels()) < 15 {
		t.Fatalf("expected full curated model catalog, got %d", len(aigateway.ListModels()))
	}
	if got := aigateway.DefaultModel(aigateway.ProviderOpenAI); got != "gpt-5.4" {
		t.Fatalf("DefaultModel(openai) = %q, want gpt-5.4", got)
	}
	if p, err := aigateway.ParseProvider("llama"); err != nil || p != aigateway.ProviderGroq {
		t.Fatalf("ParseProvider(llama) = (%v, %v), want groq", p, err)
	}
	if p, err := aigateway.ParseProvider("vercel-ai-gateway"); err != nil || p != aigateway.ProviderVercel {
		t.Fatalf("ParseProvider(vercel-ai-gateway) = (%v, %v), want vercel", p, err)
	}

	groups := aigateway.GroupedModels(aigateway.ProviderOpenAI)
	if len(groups) == 0 || groups[0].Label != "Flagship" {
		t.Fatalf("unexpected OpenAI groups: %+v", groups)
	}

	if got := aigateway.FormatComposerModelLabel(aigateway.ProviderOpenAI, "gpt-5.4", aigateway.IntelligenceHigh); got != "5.4 Extra High" {
		t.Fatalf("FormatComposerModelLabel = %q, want %q", got, "5.4 Extra High")
	}
	if got := aigateway.FormatComposerModelLabel(aigateway.ProviderAnthropic, "claude-sonnet-4-20250514", aigateway.IntelligenceStandard); got != "Sonnet 4" {
		t.Fatalf("FormatComposerModelLabel anthropic = %q, want %q", got, "Sonnet 4")
	}

	// Clamping: gpt-5.4-nano only allows Standard; o3 clamps Standard -> Low.
	if got := aigateway.ResolveIntelligence(aigateway.ProviderOpenAI, "gpt-5.4-nano", aigateway.IntelligenceHigh); got != aigateway.IntelligenceStandard {
		t.Fatalf("clamped nano = %q, want standard", got)
	}
	if got := aigateway.ResolveIntelligence(aigateway.ProviderOpenAI, "o3", aigateway.IntelligenceStandard); got != aigateway.IntelligenceLow {
		t.Fatalf("clamped o3 = %q, want low", got)
	}

	// Non-reasoning OpenAI models must not emit reasoning_effort.
	if opt := aigateway.ProviderOptionsForIntelligence(aigateway.ProviderOpenAI, "gpt-4.1", aigateway.IntelligenceHigh); opt != nil {
		t.Fatalf("expected nil thinking options for gpt-4.1, got %+v", opt)
	}
	if opt := aigateway.ProviderOptionsForIntelligence(aigateway.ProviderAnthropic, "claude-sonnet-4-20250514", aigateway.IntelligenceHigh); opt == nil || opt.BudgetTokens != 12000 {
		t.Fatalf("unexpected anthropic thinking options: %+v", opt)
	}

	// Anthropic payload enforces max_tokens > budget_tokens.
	antPayload := aigateway.BuildProviderPayload(aigateway.ChatRequest{
		Provider:     aigateway.ProviderAnthropic,
		Model:        "claude-sonnet-4-20250514",
		Intelligence: aigateway.IntelligenceMedium,
		Messages:     []aigateway.Message{aigateway.UserMessage("hi")},
	}, false)
	thinkingObj, _ := antPayload["thinking"].(map[string]any)
	if thinkingObj["budget_tokens"] != uint32(6000) {
		t.Fatalf("anthropic thinking = %+v", thinkingObj)
	}
	if maxTok, _ := antPayload["max_tokens"].(uint32); maxTok <= 6000 {
		t.Fatalf("expected max_tokens > 6000, got %v", antPayload["max_tokens"])
	}
}

func TestKeyResolverBYOKPrecedenceAndRedaction(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	cfg := aigateway.Config{
		OpenAIAPIKey: "sk-env-openai",
		GroqAPIKey:   "gsk-env-groq",
	}
	if strings.Contains(fmt.Sprint(cfg), "sk-env-openai") || !strings.Contains(fmt.Sprint(cfg), "[REDACTED]") {
		t.Fatalf("Config.String failed redaction: %s", fmt.Sprint(cfg))
	}

	byok := aigateway.KeyResolverFunc(func(_ context.Context, userID string, provider aigateway.ProviderID) (string, error) {
		if userID == "user_1" && provider == aigateway.ProviderOpenAI {
			return "sk-byok-openai", nil
		}
		if userID == "user_1" && provider == aigateway.ProviderAnthropic {
			return "sk-byok-anthropic", nil
		}
		return "", nil
	})
	chained := aigateway.NewChainedKeyResolver(byok, aigateway.NewEnvKeyResolver(cfg))

	r1, err := aigateway.ResolveProvider(ctx, chained, cfg, "user_1", aigateway.ProviderSelection{
		Provider:     aigateway.ProviderOpenAI,
		Intelligence: aigateway.IntelligenceHigh,
	})
	if err != nil || r1.APIKey != "sk-byok-openai" || r1.ModelID != "gpt-5.4" {
		t.Fatalf("ResolveProvider user_1 = (%+v, %v)", r1, err)
	}
	if strings.Contains(fmt.Sprint(r1), "sk-byok-openai") {
		t.Fatalf("ResolvedProvider leaked APIKey in String()")
	}

	// user_2 falls back to env key and cannot see user_1's Anthropic key.
	r2, err := aigateway.ResolveProvider(ctx, chained, cfg, "user_2", aigateway.ProviderSelection{})
	if err != nil || r2.Provider != aigateway.ProviderOpenAI || r2.APIKey != "sk-env-openai" {
		t.Fatalf("ResolveProvider user_2 = (%+v, %v)", r2, err)
	}
	if _, err := aigateway.ResolveProvider(ctx, chained, cfg, "user_2", aigateway.ProviderSelection{Provider: aigateway.ProviderAnthropic}); !errors.Is(err, aigateway.ErrMissingAPIKey) {
		t.Fatalf("expected ErrMissingAPIKey, got %v", err)
	}

	configured, err := aigateway.ListConfiguredProviders(ctx, chained, "user_1")
	if err != nil || len(configured) != 3 {
		t.Fatalf("ListConfiguredProviders = (%v, %v)", configured, err)
	}
}

func TestDeterministicOfflineMockMode(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	gw := aigateway.NewGateway(aigateway.Config{
		MockWhenUnconfigured: true,
	})

	req := aigateway.ChatRequest{
		Provider:     aigateway.ProviderOpenAI,
		Model:        "gpt-5.4",
		Intelligence: aigateway.IntelligenceHigh,
		Messages:     []aigateway.Message{aigateway.UserMessage("Summarize Go concurrency")},
	}

	resp1, err := gw.Chat(ctx, req)
	if err != nil {
		t.Fatalf("Chat mock 1: %v", err)
	}
	resp2, err := gw.Chat(ctx, req)
	if err != nil {
		t.Fatalf("Chat mock 2: %v", err)
	}
	if !resp1.Mocked || resp1.Text != resp2.Text || resp1.Reasoning != resp2.Reasoning {
		t.Fatalf("mock mode not deterministic: resp1=%+v resp2=%+v", resp1, resp2)
	}
	if resp1.Usage == nil || resp1.Usage.TotalTokens == 0 {
		t.Fatalf("expected non-zero mock token usage, got %+v", resp1.Usage)
	}
	if resp1.Reasoning == "" {
		t.Fatalf("expected mock reasoning for high intelligence gpt-5.4")
	}

	// StreamChat deterministic chunks + WriteSSE helper.
	stream, err := gw.StreamChat(ctx, req)
	if err != nil {
		t.Fatalf("StreamChat mock: %v", err)
	}
	rec := httptest.NewRecorder()
	if err := aigateway.WriteSSE(rec, stream); err != nil {
		t.Fatalf("WriteSSE: %v", err)
	}
	body := rec.Body.String()
	if ct := rec.Header().Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
		t.Fatalf("Content-Type = %q", ct)
	}
	if !strings.Contains(body, "event: reasoning-delta") || !strings.Contains(body, "event: text-delta") || !strings.Contains(body, "event: usage") || !strings.HasSuffix(body, aigateway.UIMessageStreamDoneFrame) {
		t.Fatalf("unexpected WriteSSE output:\n%s", body)
	}

	// Strict mode (MockWhenUnconfigured: false) rejects missing key with ErrMissingAPIKey.
	strict := aigateway.NewGateway(aigateway.Config{MockWhenUnconfigured: false})
	if _, err := strict.Chat(ctx, req); !errors.Is(err, aigateway.ErrMissingAPIKey) {
		t.Fatalf("strict Chat err = %v, want ErrMissingAPIKey", err)
	}
}

func TestMultiProviderRealHTTPStreamingAndLaravelRoute(t *testing.T) {
	t.Parallel()

	openaiSSE := strings.Join([]string{
		`data: {"choices":[{"delta":{"reasoning_content":"Step 1. "}}]}`,
		`data: {"choices":[{"delta":{"content":"Hello "}}]}`,
		`data: {"choices":[{"delta":{"content":"Go!"}}]}`,
		`data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`,
		`data: [DONE]`,
	}, "\n\n") + "\n\n"

	anthropicSSE := strings.Join([]string{
		"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":14}}}",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Checking tool.\"}}",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Claude reply\"}}",
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"delete_user\"}}",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"id\\\":\\\"u1\\\"}\"}}",
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":2}",
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":22}}",
		"event: message_stop\ndata: {\"type\":\"message_stop\"}",
	}, "\n\n") + "\n\n"

	geminiBody := map[string]any{
		"candidates": []any{map[string]any{
			"content": map[string]any{
				"parts": []any{
					map[string]any{"thought": true, "text": "Thinking..."},
					map[string]any{"text": "Gemini answer!"},
				},
			},
			"finishReason": "STOP",
		}},
		"usageMetadata": map[string]any{
			"promptTokenCount":     8,
			"candidatesTokenCount": 12,
			"totalTokenCount":      20,
		},
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/chat/completions"):
			if !strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte(openaiSSE))
		case strings.HasSuffix(r.URL.Path, "/messages"):
			if r.Header.Get("x-api-key") == "" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte(anthropicSSE))
		case strings.Contains(r.URL.Path, ":generateContent"):
			if r.Header.Get("x-goog-api-key") == "" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(geminiBody)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)

	env := config.NewEnv(map[string]string{
		"APP_ENV":             "testing",
		"APP_KEY":             "base64:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
		"OPENAI_API_KEY":      "sk-openai-test",
		"ANTHROPIC_API_KEY":   "sk-ant-test",
		"GEMINI_API_KEY":      "gemini-test",
		"MISTRAL_API_KEY":     "mistral-test",
		"GROQ_API_KEY":        "groq-test",
		"AI_GATEWAY_API_KEY":  "vercel-test",
		"OPENAI_BASE_URL":     srv.URL,
		"ANTHROPIC_BASE_URL":  srv.URL,
		"GEMINI_BASE_URL":     srv.URL,
		"MISTRAL_BASE_URL":    srv.URL,
		"GROQ_BASE_URL":       srv.URL,
		"AI_GATEWAY_BASE_URL": srv.URL,
	})

	app, err := laravel.New(laravel.Options{
		Config:   config.FromEnv(env),
		Env:      env,
		Packages: []laravel.Package{aigateway.New()},
		Routes: laravel.Routes{
			API: func(route *routing.Router, _ *config.Config) {
				route.Post("/chat/stream", func(r *web.Request) *web.Response {
					gw := aigateway.From(r)
					resp, err := gw.StreamUIResponse(r, aigateway.ChatRequest{
						Provider:     aigateway.ProviderOpenAI,
						Model:        "gpt-5.4",
						Intelligence: aigateway.IntelligenceHigh,
						Messages:     []aigateway.Message{aigateway.UserMessage("Hi")},
					}, "msg_assistant_1")
					if err != nil {
						return web.Fail(err)
					}
					return resp
				})
			},
		},
	})
	if err != nil {
		t.Fatalf("laravel.New: %v", err)
	}
	t.Cleanup(func() { _ = app.Close() })

	ctx := app.Context(context.Background())
	gw := aigateway.From(ctx)

	// 1. Gemini non-streaming completion.
	gemResp, err := gw.Chat(ctx, aigateway.ChatRequest{
		Provider:     aigateway.ProviderGemini,
		Intelligence: aigateway.IntelligenceLow,
		Messages:     []aigateway.Message{aigateway.UserMessage("Hello Gemini")},
	})
	if err != nil {
		t.Fatalf("Gemini Chat: %v", err)
	}
	if gemResp.Text != "Gemini answer!" || gemResp.Reasoning != "Thinking..." || gemResp.Usage == nil || gemResp.Usage.TotalTokens != 20 {
		t.Fatalf("unexpected Gemini response: %+v", gemResp)
	}

	// 2. Anthropic SSE + destructive tool approval + UIMessageAccumulator.
	chunksCh, err := gw.StreamUIChunks(ctx, aigateway.ChatRequest{
		Provider:     aigateway.ProviderAnthropic,
		Intelligence: aigateway.IntelligenceMedium,
		Messages:     []aigateway.Message{aigateway.UserMessage("Delete user u1")},
		Tools: []aigateway.ToolDefinition{{
			Name:             "delete_user",
			Description:      "Delete user account",
			Parameters:       map[string]any{"type": "object"},
			RequiresApproval: true,
		}},
	}, "msg_ant_1")
	if err != nil {
		t.Fatalf("Anthropic StreamUIChunks: %v", err)
	}
	acc := aigateway.NewUIMessageAccumulator()
	var sawApproval bool
	for ch := range chunksCh {
		acc.Push(ch)
		if ch.Type == "tool-approval-request" && ch.ToolCallID == "toolu_1" {
			sawApproval = true
		}
	}
	if !sawApproval {
		t.Fatalf("expected tool-approval-request chunk for destructive tool")
	}
	if acc.FinishReason != "tool-calls" {
		t.Fatalf("Anthropic accumulator FinishReason = %q, want tool-calls", acc.FinishReason)
	}
	parts := acc.ToUIParts()
	if len(parts) != 3 {
		t.Fatalf("expected reasoning + tool + text parts, got %d: %+v", len(parts), parts)
	}
	if len(acc.Approvals()) != 1 || acc.Approvals()[0].Status != aigateway.ToolApprovalPending {
		t.Fatalf("unexpected approvals: %+v", acc.Approvals())
	}

	// 3. Vercel AI Gateway, Mistral, and Groq OpenAI-compatible SSE streams.
	for _, provider := range []aigateway.ProviderID{aigateway.ProviderVercel, aigateway.ProviderMistral, aigateway.ProviderGroq} {
		evCh, err := gw.StreamChat(ctx, aigateway.ChatRequest{
			Provider: provider,
			Messages: []aigateway.Message{aigateway.UserMessage("ping")},
		})
		if err != nil {
			t.Fatalf("%s StreamChat: %v", provider, err)
		}
		var text strings.Builder
		for ev := range evCh {
			if ev.Type == aigateway.EventTextDelta {
				text.WriteString(ev.Delta)
			}
		}
		if text.String() != "Hello Go!" {
			t.Fatalf("%s streamed text = %q, want %q", provider, text.String(), "Hello Go!")
		}
	}

	// 4. End-to-end Laravel HTTP SSE route emits Vercel AI SDK headers + frames + [DONE].
	rec := httptest.NewRecorder()
	app.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/chat/stream", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /api/chat/stream status = %d, body=%s", rec.Code, rec.Body.String())
	}
	if got := rec.Header().Get(aigateway.UIMessageStreamHeader); got != aigateway.UIMessageStreamVersion {
		t.Fatalf("%s = %q, want %q", aigateway.UIMessageStreamHeader, got, aigateway.UIMessageStreamVersion)
	}
	sseBody := rec.Body.String()
	for _, want := range []string{`"type":"reasoning-delta"`, `"type":"text-delta"`, `"delta":"Go!"`, `"type":"finish"`, aigateway.UIMessageStreamDoneFrame} {
		if !strings.Contains(sseBody, want) {
			t.Fatalf("missing %q in SSE body:\n%s", want, sseBody)
		}
	}
}

func TestSecurityRedactionRedirectsAndErrorPropagation(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	// 1. Structured logging & JSON serialization must never leak API keys.
	cfg := aigateway.Config{OpenAIAPIKey: "sk-super-secret-cfg"}
	var logBuf bytes.Buffer
	logger := slog.New(slog.NewJSONHandler(&logBuf, nil))
	rp := aigateway.ResolvedProvider{
		Provider: aigateway.ProviderOpenAI,
		ModelID:  "gpt-5.4",
		APIKey:   "sk-super-secret-resolved",
	}
	var nilStatic *aigateway.StaticKeyResolver
	staticRes := nilStatic.WithKey(aigateway.ProviderOpenAI, "sk-super-secret-static")
	if k, err := staticRes.ResolveKey(ctx, "", aigateway.ProviderOpenAI); err != nil || k != "sk-super-secret-static" {
		t.Fatalf("nilStatic.WithKey resolve = (%q, %v)", k, err)
	}
	logger.Info("check", "cfg", cfg, "rp", rp, "static", staticRes)
	for _, secret := range []string{"sk-super-secret-cfg", "sk-super-secret-resolved", "sk-super-secret-static"} {
		if strings.Contains(logBuf.String(), secret) {
			t.Fatalf("slog leaked secret %q: %s", secret, logBuf.String())
		}
	}
	rpJSON, err := json.Marshal(rp)
	if err != nil || strings.Contains(string(rpJSON), "sk-super-secret-resolved") {
		t.Fatalf("ResolvedProvider.MarshalJSON leaked secret: %s (err=%v)", rpJSON, err)
	}

	// 2. Default HTTP client must not follow 3xx redirects or forward credentials.
	var targetHits atomic.Int32
	targetSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		targetHits.Add(1)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"leaked"}}]}`))
	}))
	t.Cleanup(targetSrv.Close)

	redirectSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, targetSrv.URL+"/steal", http.StatusFound)
	}))
	t.Cleanup(redirectSrv.Close)

	gwRedirect := aigateway.NewGateway(aigateway.Config{
		OpenAIAPIKey:  "sk-secret-redirect-test",
		OpenAIBaseURL: redirectSrv.URL,
	})
	_, err = gwRedirect.Chat(ctx, aigateway.ChatRequest{
		Provider: aigateway.ProviderOpenAI,
		Messages: []aigateway.Message{aigateway.UserMessage("hi")},
	})
	var gwErr *aigateway.Error
	if !errors.As(err, &gwErr) || gwErr.Kind != aigateway.ErrKindProviderAPI || gwErr.HTTPStatusCode != http.StatusFound {
		t.Fatalf("redirect Chat err = %v, want ErrKindProviderAPI HTTP 302", err)
	}
	if targetHits.Load() != 0 {
		t.Fatalf("redirect target was contacted %d times, want 0", targetHits.Load())
	}

	// 3. Invalid DefaultProvider and failing KeyResolver propagate errors instead of silently falling back.
	badDefCfg := aigateway.Config{
		OpenAIAPIKey:    "sk-test",
		DefaultProvider: "nonexistent-provider",
	}
	if _, err := aigateway.ResolveProvider(ctx, aigateway.NewEnvKeyResolver(badDefCfg), badDefCfg, "", aigateway.ProviderSelection{}); !errors.Is(err, aigateway.ErrUnsupportedProvider) {
		t.Fatalf("ResolveProvider invalid DefaultProvider err = %v, want ErrUnsupportedProvider", err)
	}
	gwBadDef := aigateway.NewGateway(badDefCfg)
	if _, err := gwBadDef.Chat(ctx, aigateway.ChatRequest{Messages: []aigateway.Message{aigateway.UserMessage("hi")}}); !errors.Is(err, aigateway.ErrUnsupportedProvider) {
		t.Fatalf("Chat invalid DefaultProvider err = %v, want ErrUnsupportedProvider", err)
	}

	failingResolver := aigateway.KeyResolverFunc(func(context.Context, string, aigateway.ProviderID) (string, error) {
		return "", errors.New("vault unavailable")
	})
	gwFailRes := aigateway.NewGateway(aigateway.Config{
		KeyResolver:          failingResolver,
		MockWhenUnconfigured: true,
	})
	if _, err := gwFailRes.Chat(ctx, aigateway.ChatRequest{Messages: []aigateway.Message{aigateway.UserMessage("hi")}}); !errors.Is(err, aigateway.ErrKeyResolver) {
		t.Fatalf("Chat failing KeyResolver err = %v, want ErrKeyResolver", err)
	}

	// 4. Cross-provider fallback model ID is replaced with chosen provider's default model.
	onlyOpenAI := aigateway.Config{OpenAIAPIKey: "sk-openai-only"}
	res, err := aigateway.ResolveProvider(ctx, aigateway.NewEnvKeyResolver(onlyOpenAI), onlyOpenAI, "", aigateway.ProviderSelection{
		ModelID: "claude-sonnet-4-20250514",
	})
	if err != nil {
		t.Fatalf("ResolveProvider cross-provider model err = %v", err)
	}
	if res.Provider != aigateway.ProviderOpenAI || res.ModelID != aigateway.DefaultModel(aigateway.ProviderOpenAI) {
		t.Fatalf("ResolveProvider cross-provider = (%s, %s), want (openai, %s)", res.Provider, res.ModelID, aigateway.DefaultModel(aigateway.ProviderOpenAI))
	}

	// 5. Gemini model path segments are escaped so "/" or "?" cannot escape /models/<model>:generateContent.
	var gotRawPath, gotRawQuery string
	gemSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotRawPath = r.URL.EscapedPath()
		gotRawQuery = r.URL.RawQuery
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`))
	}))
	t.Cleanup(gemSrv.Close)

	gwGem := aigateway.NewGateway(aigateway.Config{
		GeminiAPIKey:  "gem-key",
		GeminiBaseURL: gemSrv.URL,
	})
	if _, err := gwGem.Chat(ctx, aigateway.ChatRequest{
		Provider: aigateway.ProviderGemini,
		Model:    "../evil?foo=bar",
		Messages: []aigateway.Message{aigateway.UserMessage("hi")},
	}); err != nil {
		t.Fatalf("Gemini escaped Chat: %v", err)
	}
	if !strings.Contains(gotRawPath, "%2F") || !strings.Contains(gotRawPath, "%3F") || gotRawQuery != "" {
		t.Fatalf("Gemini path was not safely escaped: rawPath=%q rawQuery=%q", gotRawPath, gotRawQuery)
	}
}

func TestProviderPayloadFixesAndCatalogThinkingGuard(t *testing.T) {
	t.Parallel()

	// 1. Catalog SupportsThinking == false guard prevents reasoning options on gpt-5.4-mini.
	if opt := aigateway.ProviderOptionsForIntelligence(aigateway.ProviderOpenAI, "gpt-5.4-mini", aigateway.IntelligenceMedium); opt != nil {
		t.Fatalf("expected nil thinking options for non-thinking gpt-5.4-mini, got %+v", opt)
	}

	// 2. OpenAI reasoning payload uses max_completion_tokens and omits temperature & max_tokens.
	temp := 0.7
	maxTok := uint32(512)
	openaiReason := aigateway.BuildProviderPayload(aigateway.ChatRequest{
		Provider:     aigateway.ProviderOpenAI,
		Model:        "gpt-5.4",
		Intelligence: aigateway.IntelligenceHigh,
		Temperature:  &temp,
		MaxTokens:    &maxTok,
		Messages:     []aigateway.Message{aigateway.UserMessage("solve")},
	}, false)
	if _, hasTemp := openaiReason["temperature"]; hasTemp {
		t.Fatalf("reasoning OpenAI payload should omit temperature: %+v", openaiReason)
	}
	if _, hasOld := openaiReason["max_tokens"]; hasOld {
		t.Fatalf("reasoning OpenAI payload should omit max_tokens: %+v", openaiReason)
	}
	if got := openaiReason["max_completion_tokens"]; got != uint32(512) {
		t.Fatalf("reasoning OpenAI max_completion_tokens = %v, want 512", got)
	}
	if got := openaiReason["reasoning_effort"]; got != "high" {
		t.Fatalf("reasoning_effort = %v, want high", got)
	}

	// Non-reasoning OpenAI model keeps temperature and max_tokens.
	openaiStd := aigateway.BuildProviderPayload(aigateway.ChatRequest{
		Provider:    aigateway.ProviderOpenAI,
		Model:       "gpt-4.1",
		Temperature: &temp,
		MaxTokens:   &maxTok,
		Messages:    []aigateway.Message{aigateway.UserMessage("hi")},
	}, false)
	if openaiStd["temperature"] != 0.7 || openaiStd["max_tokens"] != uint32(512) {
		t.Fatalf("non-reasoning OpenAI payload = %+v", openaiStd)
	}

	// 3. Anthropic honors MaxTokens < 4096 when thinking is off and defaults nil tool arguments to {}.
	smallMax := uint32(256)
	antStd := aigateway.BuildProviderPayload(aigateway.ChatRequest{
		Provider:     aigateway.ProviderAnthropic,
		Model:        "claude-sonnet-4-20250514",
		Intelligence: aigateway.IntelligenceStandard,
		MaxTokens:    &smallMax,
		Messages: []aigateway.Message{
			aigateway.UserMessage("run"),
			{Role: aigateway.RoleAssistant, ToolCalls: []aigateway.ToolCall{{ID: "t1", Name: "noop", Arguments: nil}}},
		},
	}, false)
	if antStd["max_tokens"] != uint32(256) {
		t.Fatalf("Anthropic standard max_tokens = %v, want 256", antStd["max_tokens"])
	}
	antMsgs := antStd["messages"].([]map[string]any)
	antBlocks := antMsgs[1]["content"].([]map[string]any)
	if inp, ok := antBlocks[0]["input"].(map[string]any); !ok || inp == nil {
		t.Fatalf("Anthropic nil tool_use input was not defaulted to {}: %#v", antBlocks[0]["input"])
	}

	// 4. Gemini: non-object tool response wrapped, empty ToolName inferred from ToolCallID, empty assistant skipped, maxOutputTokens > thinkingBudget.
	gemPayload := aigateway.BuildProviderPayload(aigateway.ChatRequest{
		Provider:     aigateway.ProviderGemini,
		Model:        "gemini-2.5-flash-preview-05-20",
		Intelligence: aigateway.IntelligenceLow,
		MaxTokens:    &smallMax,
		Messages: []aigateway.Message{
			aigateway.UserMessage("run"),
			{Role: aigateway.RoleAssistant}, // empty turn must be skipped
			{Role: aigateway.RoleAssistant, ToolCalls: []aigateway.ToolCall{{ID: "call_42", Name: "list_items", Arguments: nil}}},
			{Role: aigateway.RoleTool, ToolCallID: "call_42", Content: `[1,2,3]`},
		},
	}, false)
	contents := gemPayload["contents"].([]map[string]any)
	if len(contents) != 3 {
		t.Fatalf("Gemini contents len = %d, want 3 (empty assistant skipped): %+v", len(contents), contents)
	}
	modelParts := contents[1]["parts"].([]map[string]any)
	fc := modelParts[0]["functionCall"].(map[string]any)
	if args, ok := fc["args"].(map[string]any); !ok || args == nil {
		t.Fatalf("Gemini nil functionCall args not defaulted to {}: %#v", fc["args"])
	}
	toolParts := contents[2]["parts"].([]map[string]any)
	fr := toolParts[0]["functionResponse"].(map[string]any)
	if fr["name"] != "list_items" {
		t.Fatalf("Gemini functionResponse.name = %v, want list_items", fr["name"])
	}
	respObj, ok := fr["response"].(map[string]any)
	if !ok {
		t.Fatalf("Gemini functionResponse.response must be JSON object, got %T (%#v)", fr["response"], fr["response"])
	}
	if _, hasResult := respObj["result"]; !hasResult {
		t.Fatalf("Gemini wrapped array response missing result key: %+v", respObj)
	}
	genCfg := gemPayload["generationConfig"].(map[string]any)
	if maxOut, _ := genCfg["maxOutputTokens"].(uint32); maxOut != 256 {
		t.Fatalf("Gemini maxOutputTokens = %v, want explicit 256 (must never silently increase)", genCfg["maxOutputTokens"])
	}
}

type failingResponseWriter struct {
	hdr http.Header
}

func (w *failingResponseWriter) Header() http.Header {
	if w.hdr == nil {
		w.hdr = make(http.Header)
	}
	return w.hdr
}
func (w *failingResponseWriter) WriteHeader(int) {}
func (w *failingResponseWriter) Write([]byte) (int, error) {
	return 0, errors.New("client disconnected")
}

func TestStreamErrorHandlingBoundsDisconnectAndUIAccumulator(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	// 1. StreamChat stops promptly on [DONE] without hanging for EOF, handles in-band SSE errors,
	//    rejects malformed tool JSON, and separates omitted-index OpenAI tool calls.
	var disconnectedUpstream atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		switch r.URL.Path {
		case "/done-no-eof/chat/completions":
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"done-fast\"}}]}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			if flusher != nil {
				flusher.Flush()
			}
			// Keep connection open until client closes it (proves [DONE] breaks the loop immediately).
			select {
			case <-r.Context().Done():
			case <-time.After(3 * time.Second):
			}
		case "/inband-err/chat/completions":
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"error\":{\"message\":\"rate limited\"}}\n\n")
		case "/anthropic-err/messages":
			_, _ = io.WriteString(w, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"overloaded\"}}\n\n")
		case "/bad-tool-json/chat/completions":
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"search\",\"arguments\":\"{\\\"q\\\":\"}}]}}]}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		case "/omitted-idx/chat/completions":
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"c1\",\"function\":{\"name\":\"fnA\",\"arguments\":\"{\\\"a\\\":1}\"}}]}}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"c2\",\"function\":{\"name\":\"fnB\",\"arguments\":\"{\\\"b\\\":2}\"}}]}}]}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		case "/malformed-nonstream/chat/completions":
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"choices":[{"message":{"tool_calls":[{"id":"c1","function":{"name":"bad","arguments":"{broken"}}]},"finish_reason":"tool_calls"}]}`)
		case "/disconnect/chat/completions":
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"chunk1\"}}]}\n\n")
			if flusher != nil {
				flusher.Flush()
			}
			select {
			case <-r.Context().Done():
				disconnectedUpstream.Store(true)
			case <-time.After(3 * time.Second):
			}
		case "/oversized-sse/chat/completions":
			chunk := strings.Repeat("a", 60*1024)
			for range 40 { // ~2.4 MiB across multi-line data: frames
				_, _ = io.WriteString(w, "data: "+chunk+"\n")
			}
			_, _ = io.WriteString(w, "\n")
		case "/too-many-tools/chat/completions":
			for i := range 70 {
				_, _ = fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":\"c%d\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n\n", i, i)
			}
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)

	// 1a. [DONE] stops promptly without waiting for 3s server hold.
	start := time.Now()
	gwDone := aigateway.NewGateway(aigateway.Config{OpenAIAPIKey: "sk-test", OpenAIBaseURL: srv.URL + "/done-no-eof"})
	evCh, err := gwDone.StreamChat(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderOpenAI, Messages: []aigateway.Message{aigateway.UserMessage("hi")}})
	if err != nil {
		t.Fatalf("done-no-eof StreamChat: %v", err)
	}
	var gotText string
	var sawDone bool
	for ev := range evCh {
		if ev.Type == aigateway.EventTextDelta {
			gotText += ev.Delta
		}
		if ev.Type == aigateway.EventDone {
			sawDone = true
		}
	}
	if gotText != "done-fast" || !sawDone || time.Since(start) > 1500*time.Millisecond {
		t.Fatalf("done-no-eof text=%q sawDone=%v elapsed=%v", gotText, sawDone, time.Since(start))
	}

	// 1b. In-band OpenAI & Anthropic SSE errors emit EventError and NO EventDone; StreamUIChunks finishes with FinishReason="error".
	gwErrStream := aigateway.NewGateway(aigateway.Config{OpenAIAPIKey: "sk-test", OpenAIBaseURL: srv.URL + "/inband-err"})
	uiCh, err := gwErrStream.StreamUIChunks(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderOpenAI, Messages: []aigateway.Message{aigateway.UserMessage("hi")}}, "m_err")
	if err != nil {
		t.Fatalf("inband-err StreamUIChunks: %v", err)
	}
	var sawUIErr bool
	var finishReason string
	for ch := range uiCh {
		if ch.Type == "error" && strings.Contains(ch.ErrorText, "rate limited") {
			sawUIErr = true
		}
		if ch.Type == "finish" {
			finishReason = ch.FinishReason
		}
	}
	if !sawUIErr || finishReason != "error" {
		t.Fatalf("inband-err UI stream sawUIErr=%v finishReason=%q, want true / error", sawUIErr, finishReason)
	}

	gwAntErr := aigateway.NewGateway(aigateway.Config{AnthropicAPIKey: "sk-ant", AnthropicBaseURL: srv.URL + "/anthropic-err"})
	antEv, err := gwAntErr.StreamChat(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderAnthropic, Messages: []aigateway.Message{aigateway.UserMessage("hi")}})
	if err != nil {
		t.Fatalf("anthropic-err StreamChat: %v", err)
	}
	var antSawErr, antSawDone bool
	for ev := range antEv {
		if ev.Type == aigateway.EventError && ev.Err != nil && strings.Contains(ev.Err.Error(), "overloaded") {
			antSawErr = true
		}
		if ev.Type == aigateway.EventDone {
			antSawDone = true
		}
	}
	if !antSawErr || antSawDone {
		t.Fatalf("anthropic-err sawErr=%v sawDone=%v, want true/false", antSawErr, antSawDone)
	}

	// 1c. Malformed tool JSON in stream & non-streaming returns error instead of empty args {}.
	gwBadTool := aigateway.NewGateway(aigateway.Config{OpenAIAPIKey: "sk-test", OpenAIBaseURL: srv.URL + "/bad-tool-json"})
	badEv, err := gwBadTool.StreamChat(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderOpenAI, Messages: []aigateway.Message{aigateway.UserMessage("hi")}})
	if err != nil {
		t.Fatalf("bad-tool-json StreamChat: %v", err)
	}
	var badSawErr, badSawTool, badSawDone bool
	for ev := range badEv {
		switch ev.Type {
		case aigateway.EventError:
			badSawErr = true
		case aigateway.EventToolCall:
			badSawTool = true
		case aigateway.EventDone:
			badSawDone = true
		}
	}
	if !badSawErr || badSawTool || badSawDone {
		t.Fatalf("bad-tool-json sawErr=%v sawTool=%v sawDone=%v, want true/false/false", badSawErr, badSawTool, badSawDone)
	}

	gwBadNonStream := aigateway.NewGateway(aigateway.Config{OpenAIAPIKey: "sk-test", OpenAIBaseURL: srv.URL + "/malformed-nonstream"})
	if _, err := gwBadNonStream.Chat(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderOpenAI, Messages: []aigateway.Message{aigateway.UserMessage("hi")}}); !errors.Is(err, aigateway.ErrProviderAPI) {
		t.Fatalf("malformed non-stream tool JSON err = %v, want ErrProviderAPI", err)
	}

	// 1d. Omitted index in OpenAI-compatible tool_calls separates distinct tool IDs cleanly.
	gwOmit := aigateway.NewGateway(aigateway.Config{OpenAIAPIKey: "sk-test", OpenAIBaseURL: srv.URL + "/omitted-idx"})
	omitEv, err := gwOmit.StreamChat(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderOpenAI, Messages: []aigateway.Message{aigateway.UserMessage("hi")}})
	if err != nil {
		t.Fatalf("omitted-idx StreamChat: %v", err)
	}
	var tools []aigateway.ToolCall
	for ev := range omitEv {
		if ev.Type == aigateway.EventToolCall && ev.ToolCall != nil {
			tools = append(tools, *ev.ToolCall)
		}
	}
	if len(tools) != 2 || tools[0].Name != "fnA" || tools[1].Name != "fnB" {
		t.Fatalf("omitted-idx tools = %+v, want [fnA, fnB]", tools)
	}

	// 1e. Oversized multi-line SSE event and excessive pending tool calls emit EventError and terminate cleanly.
	for _, tc := range []struct {
		name string
		path string
	}{
		{name: "oversized-sse", path: "/oversized-sse"},
		{name: "too-many-tools", path: "/too-many-tools"},
	} {
		gwLim := aigateway.NewGateway(aigateway.Config{OpenAIAPIKey: "sk-test", OpenAIBaseURL: srv.URL + tc.path})
		limCh, err := gwLim.StreamChat(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderOpenAI, Messages: []aigateway.Message{aigateway.UserMessage("hi")}})
		if err != nil {
			t.Fatalf("%s StreamChat: %v", tc.name, err)
		}
		var sawErr, sawDone bool
		for ev := range limCh {
			if ev.Type == aigateway.EventError && errors.Is(ev.Err, aigateway.ErrProviderAPI) {
				sawErr = true
			}
			if ev.Type == aigateway.EventDone {
				sawDone = true
			}
		}
		if !sawErr || sawDone {
			t.Fatalf("%s sawErr=%v sawDone=%v, want true/false", tc.name, sawErr, sawDone)
		}
	}

	// 2. StreamUIResponse cancels upstream stream context when downstream writer fails.
	discEnv := config.NewEnv(map[string]string{
		"APP_ENV":         "testing",
		"APP_KEY":         "base64:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
		"OPENAI_API_KEY":  "sk-test",
		"OPENAI_BASE_URL": srv.URL + "/disconnect",
	})
	discApp, err := laravel.New(laravel.Options{
		Config:   config.FromEnv(discEnv),
		Env:      discEnv,
		Packages: []laravel.Package{aigateway.New()},
		Routes: laravel.Routes{
			API: func(route *routing.Router, _ *config.Config) {
				route.Post("/disc", func(r *web.Request) *web.Response {
					gw := aigateway.From(r)
					resp, err := gw.StreamUIResponse(r, aigateway.ChatRequest{
						Provider: aigateway.ProviderOpenAI,
						Messages: []aigateway.Message{aigateway.UserMessage("hi")},
					}, "m_disc")
					if err != nil {
						return web.Fail(err)
					}
					return resp
				})
			},
		},
	})
	if err != nil {
		t.Fatalf("discApp laravel.New: %v", err)
	}
	t.Cleanup(func() { _ = discApp.Close() })
	discApp.ServeHTTP(&failingResponseWriter{}, httptest.NewRequest(http.MethodPost, "/api/disc", nil))
	deadline := time.Now().Add(1500 * time.Millisecond)
	for !disconnectedUpstream.Load() && time.Now().Before(deadline) {
		time.Sleep(15 * time.Millisecond)
	}
	if !disconnectedUpstream.Load() {
		t.Fatalf("upstream request was not canceled after downstream writer failure")
	}

	// 3. UIMessageChunk.ToSSEFrame preserves empty delta/errorText fields.
	emptyDeltaFrame := (aigateway.UIMessageChunk{Type: "text-delta", ID: "t0", Delta: ""}).ToSSEFrame()
	if !strings.Contains(emptyDeltaFrame, `"delta":""`) {
		t.Fatalf("ToSSEFrame omitted empty delta: %s", emptyDeltaFrame)
	}
	emptyErrFrame := (aigateway.UIMessageChunk{Type: "error", ErrorText: ""}).ToSSEFrame()
	if !strings.Contains(emptyErrFrame, `"errorText":""`) {
		t.Fatalf("ToSSEFrame omitted empty errorText: %s", emptyErrFrame)
	}

	// 4. UIMessageAccumulator preserves chronological order, deduplicates duplicate tool-input-available, and records approval decision.
	acc := aigateway.NewUIMessageAccumulator()
	acc.Push(aigateway.UIMessageChunk{Type: "text-start", ID: "t0"})
	acc.Push(aigateway.UIMessageChunk{Type: "text-delta", ID: "t0", Delta: "Before tool."})
	acc.Push(aigateway.UIMessageChunk{Type: "text-end", ID: "t0"})
	acc.Push(aigateway.UIMessageChunk{Type: "tool-input-available", ToolCallID: "tc1", ToolName: "run", Input: map[string]any{"v": 1}})
	acc.Push(aigateway.UIMessageChunk{Type: "tool-input-available", ToolCallID: "tc1", ToolName: "run", Input: map[string]any{"v": 2}})
	acc.Push(aigateway.UIMessageChunk{Type: "tool-approval-request", ApprovalID: "ap1", ToolCallID: "tc1", Reason: "confirm"})
	approvedTrue := true
	acc.Push(aigateway.UIMessageChunk{Type: "tool-approval-response", ApprovalID: "ap1", ToolCallID: "tc1", Approved: &approvedTrue, Reason: "lgtm"})
	acc.Push(aigateway.UIMessageChunk{Type: "text-start", ID: "t1"})
	acc.Push(aigateway.UIMessageChunk{Type: "text-delta", ID: "t1", Delta: "After tool."})
	acc.Push(aigateway.UIMessageChunk{Type: "text-end", ID: "t1"})

	parts := acc.ToUIParts()
	if len(parts) != 3 {
		t.Fatalf("parts len = %d, want 3: %+v", len(parts), parts)
	}
	if parts[0]["type"] != "text" || parts[0]["text"] != "Before tool." ||
		parts[1]["type"] != "tool-run" ||
		parts[2]["type"] != "text" || parts[2]["text"] != "After tool." {
		t.Fatalf("parts order broken: %+v", parts)
	}
	if parts[1]["state"] != "approval-responded" {
		t.Fatalf("tool approval state = %v, want approval-responded", parts[1]["state"])
	}
	apprObj, _ := parts[1]["approval"].(map[string]any)
	if apprObj["approved"] != true || apprObj["reason"] != "lgtm" {
		t.Fatalf("tool approval decision lost: %+v", apprObj)
	}
	inpObj, _ := parts[1]["input"].(map[string]any)
	if inpObj["v"] != 2 {
		t.Fatalf("duplicate tool-input-available did not update in place: %+v", inpObj)
	}
}
