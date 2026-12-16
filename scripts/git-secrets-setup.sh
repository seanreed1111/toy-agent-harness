#!/usr/bin/env bash
# Registers this repo's git-secrets patterns in the local git config.
# CI runs it on every pull request and push to main; run it once in your own clone too.
# Patterns are POSIX extended regexes with no spaces (git-secrets splits patterns on whitespace).
set -euo pipefail

git secrets --register-aws >/dev/null

patterns=(
  'BEGIN[[:upper:][:space:]]*PRIVATE[[:space:]]KEY'   # PEM private keys (RSA, EC, OPENSSH, ...)
  'gh[pousr]_[A-Za-z0-9]{36,}'                        # GitHub tokens
  'github_pat_[A-Za-z0-9_]{22,}'                      # GitHub fine-grained tokens
  'sk-[A-Za-z0-9_-]{20,}'                             # Anthropic, OpenAI and Langfuse secret keys
  'xox[abposr]-[A-Za-z0-9-]{10,}'                     # Slack tokens
  'AIza[0-9A-Za-z_-]{35}'                             # Google API keys
  # Add the project's own token formats here.
)

for p in "${patterns[@]}"; do
  if ! git config --get-all secrets.patterns | grep -qxF -- "$p"; then
    git config --add secrets.patterns "$p"
  fi
done
