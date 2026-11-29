# Security policy

## Supported versions

Security fixes are applied to the latest released version.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use the repository's private "Report a vulnerability"
form (Security tab) and include a description, the affected version and, if possible, a minimal reproduction.
You can expect an acknowledgement within a few days.

## API keys and data

- The optional assistant reads provider keys only from environment variables (`OPENAI_API_KEY`,
  `ANTHROPIC_API_KEY`, `XAI_API_KEY`); keys are never written to disk and are redacted from logs and transcripts.
- No test, notebook or documentation build contacts the network or needs a key.
- Snippets produced by the assistant are never executed automatically outside the restricted sandbox.
