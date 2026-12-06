// Package aigateway provides a multi-provider AI gateway for Laravel Go applications.
//
// It supports OpenAI, Anthropic, Google Gemini, Mistral, Groq, and the Vercel AI Gateway
// with unified chat completion and SSE streaming, a curated model catalog, normalized
// reasoning/intelligence levels, pluggable BYOK key resolution, deterministic offline mock
// mode when no API key is configured, and Vercel AI SDK UIMessage SSE formatting.
package aigateway

import (
	"fmt"
	"slices"
	"strings"
)

// ProviderID identifies a supported AI model provider.
type ProviderID string

const (
	ProviderOpenAI    ProviderID = "openai"
	ProviderAnthropic ProviderID = "anthropic"
	ProviderGemini    ProviderID = "gemini"
	ProviderMistral   ProviderID = "mistral"
	ProviderGroq      ProviderID = "groq"
	ProviderVercel    ProviderID = "vercel"
)

// AllProviders lists all supported providers in canonical priority order.
var AllProviders = []ProviderID{
	ProviderOpenAI,
	ProviderAnthropic,
	ProviderGemini,
	ProviderMistral,
	ProviderGroq,
	ProviderVercel,
}

// ParseProvider parses a provider identifier (including ZTS aliases like "google", "llama",
// and "vercel-ai-gateway" / "ai-gateway").
func ParseProvider(raw string) (ProviderID, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "openai":
		return ProviderOpenAI, nil
	case "anthropic":
		return ProviderAnthropic, nil
	case "gemini", "google":
		return ProviderGemini, nil
	case "mistral":
		return ProviderMistral, nil
	case "groq", "llama":
		return ProviderGroq, nil
	case "vercel", "vercel-ai-gateway", "ai-gateway":
		return ProviderVercel, nil
	default:
		return "", &Error{
			Kind:    ErrKindUnsupportedProvider,
			Message: fmt.Sprintf("unsupported AI provider %q", strings.TrimSpace(raw)),
		}
	}
}

func (p ProviderID) String() string { return string(p) }

// DisplayName returns the human-readable provider display name.
func (p ProviderID) DisplayName() string {
	switch p {
	case ProviderOpenAI:
		return "OpenAI"
	case ProviderAnthropic:
		return "Anthropic"
	case ProviderGemini:
		return "Google Gemini"
	case ProviderMistral:
		return "Mistral AI"
	case ProviderGroq:
		return "Groq"
	case ProviderVercel:
		return "Vercel AI Gateway"
	default:
		return string(p)
	}
}

// SecretKind returns the canonical usersecrets.SecretRecord.Kind for BYOK integration.
func (p ProviderID) SecretKind() string {
	return "ai-provider:" + string(p)
}

// LegacySecretKind returns an optional legacy ZTS secret kind alias (e.g. "ai-provider:llama" for Groq).
func (p ProviderID) LegacySecretKind() string {
	if p == ProviderGroq {
		return "ai-provider:llama"
	}
	return ""
}

// EnvVarName returns the primary environment variable holding the server fallback API key.
func (p ProviderID) EnvVarName() string {
	switch p {
	case ProviderOpenAI:
		return "OPENAI_API_KEY"
	case ProviderAnthropic:
		return "ANTHROPIC_API_KEY"
	case ProviderGemini:
		return "GEMINI_API_KEY"
	case ProviderMistral:
		return "MISTRAL_API_KEY"
	case ProviderGroq:
		return "GROQ_API_KEY"
	case ProviderVercel:
		return "AI_GATEWAY_API_KEY"
	default:
		return ""
	}
}

// DefaultBaseURL returns the default upstream REST API base URL without trailing slash.
func (p ProviderID) DefaultBaseURL() string {
	switch p {
	case ProviderOpenAI:
		return "https://api.openai.com/v1"
	case ProviderAnthropic:
		return "https://api.anthropic.com/v1"
	case ProviderGemini:
		return "https://generativelanguage.googleapis.com/v1beta"
	case ProviderMistral:
		return "https://api.mistral.ai/v1"
	case ProviderGroq:
		return "https://api.groq.com/openai/v1"
	case ProviderVercel:
		return "https://ai-gateway.vercel.sh/v1"
	default:
		return ""
	}
}

// Capability represents a capability supported by an AI provider or model.
type Capability string

const (
	CapabilityImageInput       Capability = "image-input"
	CapabilityImageGeneration  Capability = "image-generation"
	CapabilityObjectGeneration Capability = "object-generation"
	CapabilityToolUsage        Capability = "tool-usage"
	CapabilityToolStreaming    Capability = "tool-streaming"
	CapabilityCodeGeneration   Capability = "code-generation"
	CapabilityFunctionCalling  Capability = "function-calling"
	CapabilityVisionAnalysis   Capability = "vision-analysis"
	CapabilityReasoning        Capability = "reasoning"
)

// Capabilities returns the high-level capabilities supported by this provider.
func (p ProviderID) Capabilities() []Capability {
	switch p {
	case ProviderOpenAI:
		return []Capability{
			CapabilityImageInput, CapabilityImageGeneration, CapabilityObjectGeneration,
			CapabilityToolUsage, CapabilityToolStreaming, CapabilityCodeGeneration,
			CapabilityFunctionCalling, CapabilityVisionAnalysis, CapabilityReasoning,
		}
	case ProviderAnthropic:
		return []Capability{
			CapabilityImageInput, CapabilityObjectGeneration, CapabilityToolUsage,
			CapabilityToolStreaming, CapabilityCodeGeneration, CapabilityFunctionCalling,
			CapabilityVisionAnalysis, CapabilityReasoning,
		}
	case ProviderGemini:
		return []Capability{
			CapabilityImageInput, CapabilityImageGeneration, CapabilityObjectGeneration,
			CapabilityToolUsage, CapabilityToolStreaming, CapabilityVisionAnalysis,
			CapabilityReasoning,
		}
	case ProviderMistral, ProviderGroq:
		return []Capability{
			CapabilityObjectGeneration, CapabilityToolUsage, CapabilityToolStreaming,
			CapabilityCodeGeneration, CapabilityFunctionCalling,
		}
	case ProviderVercel:
		return []Capability{
			CapabilityImageInput, CapabilityObjectGeneration, CapabilityToolUsage,
			CapabilityToolStreaming, CapabilityCodeGeneration, CapabilityFunctionCalling,
			CapabilityVisionAnalysis, CapabilityReasoning,
		}
	default:
		return nil
	}
}

// IntelligenceLevel normalizes reasoning/thinking intensity across OpenAI, Anthropic, and Gemini.
type IntelligenceLevel string

const (
	IntelligenceStandard IntelligenceLevel = "standard"
	IntelligenceLow      IntelligenceLevel = "low"
	IntelligenceMedium   IntelligenceLevel = "medium"
	IntelligenceHigh     IntelligenceLevel = "high"
)

// ParseIntelligenceLevel parses an intelligence level string.
func ParseIntelligenceLevel(raw string) (IntelligenceLevel, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "standard":
		return IntelligenceStandard, nil
	case "low":
		return IntelligenceLow, nil
	case "medium":
		return IntelligenceMedium, nil
	case "high":
		return IntelligenceHigh, nil
	default:
		return "", fmt.Errorf("invalid intelligence level %q", raw)
	}
}

func (l IntelligenceLevel) normalized() IntelligenceLevel {
	if l == "" {
		return IntelligenceStandard
	}
	return l
}

// Label returns the human-readable level label ("Standard", "Low", "Medium", "High").
func (l IntelligenceLevel) Label() string {
	switch l.normalized() {
	case IntelligenceLow:
		return "Low"
	case IntelligenceMedium:
		return "Medium"
	case IntelligenceHigh:
		return "High"
	default:
		return "Standard"
	}
}

// ComposerLabel returns the compact chat composer label matching ZTS
// ("Standard", "Low", "High", "Extra High").
func (l IntelligenceLevel) ComposerLabel() string {
	switch l.normalized() {
	case IntelligenceLow:
		return "Low"
	case IntelligenceMedium:
		return "High"
	case IntelligenceHigh:
		return "Extra High"
	default:
		return "Standard"
	}
}

// ThinkingBudgetTokens returns the token budget used for Anthropic thinking.budget_tokens
// and Gemini thinkingConfig.thinkingBudget.
func (l IntelligenceLevel) ThinkingBudgetTokens() uint32 {
	switch l.normalized() {
	case IntelligenceLow:
		return 2000
	case IntelligenceMedium:
		return 6000
	case IntelligenceHigh:
		return 12000
	default:
		return 0
	}
}

// Model describes a curated model in the catalog.
type Model struct {
	ID                 string              `json:"id"`
	Provider           ProviderID          `json:"provider"`
	Label              string              `json:"label"`
	Group              string              `json:"group"`
	Description        string              `json:"description,omitempty"`
	SupportsThinking   bool                `json:"supportsThinking"`
	IntelligenceLevels []IntelligenceLevel `json:"intelligenceLevels"`
}

// ModelGroup groups curated models by tier ("Flagship", "Fast", "Reasoning", "Legacy").
type ModelGroup struct {
	Label  string  `json:"label"`
	Models []Model `json:"models"`
}

// ProviderCatalogEntry bundles provider metadata, default model, capabilities, and curated models.
type ProviderCatalogEntry struct {
	ID             ProviderID   `json:"id"`
	Name           string       `json:"name"`
	DefaultModelID string       `json:"defaultModelId"`
	Capabilities   []Capability `json:"capabilities"`
	Models         []Model      `json:"models"`
}

// ThinkingOptions holds provider-specific wire options derived from an IntelligenceLevel.
type ThinkingOptions struct {
	Provider         ProviderID        `json:"provider"`
	ReasoningEffort  IntelligenceLevel `json:"reasoningEffort,omitempty"`
	ReasoningSummary string            `json:"reasoningSummary,omitempty"`
	BudgetTokens     uint32            `json:"budgetTokens,omitempty"`
	IncludeThoughts  bool              `json:"includeThoughts,omitempty"`
}

// ToProviderJSON returns the provider-native JSON snippet attached to upstream API payloads.
func (o *ThinkingOptions) ToProviderJSON() map[string]any {
	if o == nil {
		return nil
	}
	switch o.Provider {
	case ProviderOpenAI, ProviderVercel:
		return map[string]any{
			"reasoning_effort": string(o.ReasoningEffort),
			"reasoning": map[string]any{
				"effort":  string(o.ReasoningEffort),
				"summary": o.ReasoningSummary,
			},
		}
	case ProviderAnthropic:
		return map[string]any{
			"thinking": map[string]any{
				"type":          "enabled",
				"budget_tokens": o.BudgetTokens,
			},
		}
	case ProviderGemini:
		return map[string]any{
			"thinkingConfig": map[string]any{
				"includeThoughts": o.IncludeThoughts,
				"thinkingBudget":  o.BudgetTokens,
			},
		}
	default:
		return nil
	}
}

// DefaultModel returns the curated default model ID for provider.
func DefaultModel(provider ProviderID) string {
	switch provider {
	case ProviderOpenAI:
		return "gpt-5.4"
	case ProviderAnthropic:
		return "claude-sonnet-4-20250514"
	case ProviderGemini:
		return "gemini-2.5-flash-preview-05-20"
	case ProviderMistral:
		return "mistral-small-latest"
	case ProviderGroq:
		return "llama-3.3-70b-versatile"
	case ProviderVercel:
		return "openai/gpt-5.4"
	default:
		return ""
	}
}

func modelDef(provider ProviderID, group, id, label string, thinking bool, levels ...IntelligenceLevel) Model {
	return Model{
		ID:                 id,
		Provider:           provider,
		Label:              label,
		Group:              group,
		SupportsThinking:   thinking,
		IntelligenceLevels: levels,
	}
}

// ModelsForProvider returns the curated model catalog for a single provider.
func ModelsForProvider(provider ProviderID) []Model {
	std := IntelligenceStandard
	low := IntelligenceLow
	med := IntelligenceMedium
	high := IntelligenceHigh

	switch provider {
	case ProviderOpenAI:
		return []Model{
			modelDef(provider, "Flagship", "gpt-5.5", "GPT-5.5", true, std, med, high),
			modelDef(provider, "Flagship", "gpt-5.4", "GPT-5.4", true, std, med, high),
			modelDef(provider, "Fast", "gpt-5.4-mini", "GPT-5.4 Mini", false, std, low, med),
			modelDef(provider, "Fast", "gpt-5.4-nano", "GPT-5.4 Nano", false, std),
			modelDef(provider, "Fast", "gpt-4.1-mini", "GPT-4.1 Mini", false, std),
			modelDef(provider, "Reasoning", "o3", "o3", true, low, med, high),
			modelDef(provider, "Reasoning", "o4-mini", "o4-mini", true, low, med, high),
			modelDef(provider, "Reasoning", "o3-mini", "o3-mini", true, low, med, high),
			modelDef(provider, "Legacy", "gpt-4.1", "GPT-4.1", false, std, med, high),
			modelDef(provider, "Legacy", "gpt-4o", "GPT-4o", false, std, med, high),
		}
	case ProviderAnthropic:
		return []Model{
			modelDef(provider, "Flagship", "claude-sonnet-4-20250514", "Claude Sonnet 4", true, std, low, med, high),
			modelDef(provider, "Fast", "claude-3-5-haiku-20241022", "Claude 3.5 Haiku", false, std),
		}
	case ProviderGemini:
		return []Model{
			modelDef(provider, "Flagship", "gemini-2.5-pro-preview-05-06", "Gemini 2.5 Pro", true, std, med, high),
			modelDef(provider, "Fast", "gemini-2.5-flash-preview-05-20", "Gemini 2.5 Flash", true, std, low, med, high),
			modelDef(provider, "Legacy", "gemini-2.0-flash", "Gemini 2.0 Flash", false, std, low, med, high),
		}
	case ProviderMistral:
		return []Model{
			modelDef(provider, "Flagship", "mistral-large-latest", "Mistral Large", false, std, med, high),
			modelDef(provider, "Fast", "mistral-small-latest", "Mistral Small", false, std),
		}
	case ProviderGroq:
		return []Model{
			modelDef(provider, "Flagship", "llama-3.3-70b-versatile", "Llama 3.3 70B", false, std),
			modelDef(provider, "Fast", "llama-3.1-8b-instant", "Llama 3.1 8B Instant", false, std),
		}
	case ProviderVercel:
		return []Model{
			modelDef(provider, "Flagship", "openai/gpt-5.4", "GPT-5.4 (Gateway)", true, std, med, high),
			modelDef(provider, "Flagship", "anthropic/claude-sonnet-4", "Claude Sonnet 4 (Gateway)", true, std, low, med, high),
			modelDef(provider, "Fast", "google/gemini-2.5-flash", "Gemini 2.5 Flash (Gateway)", true, std, low, med, high),
		}
	default:
		return nil
	}
}

// ListModels returns curated models for the specified providers, or across all providers if none given.
func ListModels(providers ...ProviderID) []Model {
	targets := providers
	if len(targets) == 0 {
		targets = AllProviders
	}
	var out []Model
	for _, p := range targets {
		out = append(out, ModelsForProvider(p)...)
	}
	return out
}

// GroupedModels returns curated models for provider grouped by tier in display order.
func GroupedModels(provider ProviderID) []ModelGroup {
	var groups []ModelGroup
	index := make(map[string]int)
	for _, m := range ModelsForProvider(provider) {
		if idx, ok := index[m.Group]; ok {
			groups[idx].Models = append(groups[idx].Models, m)
		} else {
			index[m.Group] = len(groups)
			groups = append(groups, ModelGroup{
				Label:  m.Group,
				Models: []Model{m},
			})
		}
	}
	return groups
}

// FullCatalog returns the complete multi-provider catalog ready for UI hydration.
func FullCatalog() []ProviderCatalogEntry {
	out := make([]ProviderCatalogEntry, 0, len(AllProviders))
	for _, id := range AllProviders {
		out = append(out, ProviderCatalogEntry{
			ID:             id,
			Name:           id.DisplayName(),
			DefaultModelID: DefaultModel(id),
			Capabilities:   id.Capabilities(),
			Models:         ModelsForProvider(id),
		})
	}
	return out
}

// FindModel looks up a curated model definition by provider and model ID.
func FindModel(provider ProviderID, modelID string) (Model, bool) {
	for _, m := range ModelsForProvider(provider) {
		if m.ID == modelID {
			return m, true
		}
	}
	return Model{}, false
}

// IntelligenceLevelsForModel returns the allowed IntelligenceLevel values for (provider, modelID).
func IntelligenceLevelsForModel(provider ProviderID, modelID string) []IntelligenceLevel {
	if m, ok := FindModel(provider, modelID); ok && len(m.IntelligenceLevels) > 0 {
		return slices.Clone(m.IntelligenceLevels)
	}
	return []IntelligenceLevel{IntelligenceStandard}
}

// ResolveIntelligence clamps requested to the allowed levels for (provider, modelID),
// falling back to Standard (or the first allowed level if Standard isn't supported, e.g. o3).
func ResolveIntelligence(provider ProviderID, modelID string, requested IntelligenceLevel) IntelligenceLevel {
	req := requested.normalized()
	allowed := IntelligenceLevelsForModel(provider, modelID)
	if slices.Contains(allowed, req) {
		return req
	}
	if slices.Contains(allowed, IntelligenceStandard) {
		return IntelligenceStandard
	}
	if len(allowed) > 0 {
		return allowed[0]
	}
	return IntelligenceStandard
}

// ProviderOptionsForIntelligence maps (provider, modelID, level) to provider-native
// reasoning/thinking options, matching laravel-rust-ai-gateway and ZTS provider-options.ts.
func ProviderOptionsForIntelligence(provider ProviderID, modelID string, level IntelligenceLevel) *ThinkingOptions {
	lvl := level.normalized()
	if lvl == IntelligenceStandard {
		return nil
	}
	if m, ok := FindModel(provider, modelID); ok && !m.SupportsThinking {
		return nil
	}

	switch provider {
	case ProviderOpenAI:
		if !strings.HasPrefix(modelID, "o") && !strings.HasPrefix(modelID, "gpt-5") {
			return nil
		}
		return &ThinkingOptions{
			Provider:         ProviderOpenAI,
			ReasoningEffort:  lvl,
			ReasoningSummary: "auto",
		}
	case ProviderVercel:
		// Vercel AI Gateway accepts reasoning_effort for OpenAI reasoning models routed through it.
		_, suffix, hasSlash := strings.Cut(modelID, "/")
		if !hasSlash {
			suffix = modelID
		}
		if strings.HasPrefix(suffix, "o") || strings.HasPrefix(suffix, "gpt-5") {
			return &ThinkingOptions{
				Provider:         ProviderVercel,
				ReasoningEffort:  lvl,
				ReasoningSummary: "auto",
			}
		}
		return nil
	case ProviderAnthropic:
		budget := lvl.ThinkingBudgetTokens()
		if budget == 0 {
			return nil
		}
		return &ThinkingOptions{
			Provider:     ProviderAnthropic,
			BudgetTokens: budget,
		}
	case ProviderGemini:
		budget := lvl.ThinkingBudgetTokens()
		if budget == 0 {
			return nil
		}
		return &ThinkingOptions{
			Provider:        ProviderGemini,
			BudgetTokens:    budget,
			IncludeThoughts: true,
		}
	default:
		return nil
	}
}

// ModelShortLabel formats a compact model label for chat composer pills.
func ModelShortLabel(provider ProviderID, modelID string) string {
	m, ok := FindModel(provider, modelID)
	if !ok {
		return modelID
	}
	if provider == ProviderOpenAI {
		switch {
		case strings.HasPrefix(m.ID, "gpt-5.5"):
			return "5.5"
		case strings.HasPrefix(m.ID, "gpt-5.4-mini"):
			return "5.4 Mini"
		case strings.HasPrefix(m.ID, "gpt-5.4-nano"):
			return "5.4 Nano"
		case strings.HasPrefix(m.ID, "gpt-5.4"):
			return "5.4"
		}
	}
	if s, trimmed := strings.CutPrefix(m.Label, "GPT-"); trimmed {
		return s
	}
	if s, trimmed := strings.CutPrefix(m.Label, "Claude "); trimmed {
		return s
	}
	return m.Label
}

// FormatComposerModelLabel formats the chat composer pill label including intelligence suffix
// (e.g. "5.4 Extra High").
func FormatComposerModelLabel(provider ProviderID, modelID string, level IntelligenceLevel) string {
	short := ModelShortLabel(provider, modelID)
	lvl := level.normalized()
	if lvl == IntelligenceStandard {
		return short
	}
	return short + " " + lvl.ComposerLabel()
}
