# laravel-go-ai-gateway

[![Go Reference](https://pkg.go.dev/badge/github.com/kitze/laravel-go-ai-gateway.svg)](https://pkg.go.dev/github.com/kitze/laravel-go-ai-gateway)
[![Go](https://img.shields.io/badge/Go-1.27+-00ADD8?logo=go&logoColor=white)](https://go.dev)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Multi-provider AI chat gateway for Laravel for Go: OpenAI, Anthropic, Gemini, Mistral & Groq streaming, BYOK key resolution, and UIMessage SSE.

Built for [Laravel for Go (`go.laravel.com`)](https://go.laravel.com).

## Installation

```bash
go get github.com/kitze/laravel-go-ai-gateway
```

## Key Features

- Curated multi-provider catalog spanning OpenAI, Anthropic, Gemini, Mistral, Groq, and Vercel AI Gateway.
- Normalized reasoning/thinking options, tool-call handling, and token usage accounting across providers.
- Pluggable BYOK key resolution (`NewEnvKeyResolver`, `NewStaticKeyResolver`, `NewChainedKeyResolver`).
- Vercel AI SDK `UIMessage` SSE streaming formatter plus deterministic offline mock mode for tests.

## Quick Start

Register the package in your Laravel for Go `bootstrap/app.go`:

```go
package bootstrap

import (
	"github.com/kitze/laravel-go-ai-gateway"
	laravel "go.laravel.com"
)

func Options() laravel.Options {
	return laravel.Options{
		Packages: []laravel.Package{
			aigateway.New(),
		},
	}
}

// Retrieve inside any handler:
// gw := aigateway.From(r)
```

## Verification

```bash
go vet ./...
go test -race -count=1 ./...
```

## License

MIT — see [LICENSE](LICENSE).
