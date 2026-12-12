# handoff-meter for Codex

Port of [handoff-meter](https://github.com/janvier-s/handoff-meter) (Claude Code) to Codex hooks. A `UserPromptSubmit`
hook that holds a prompt once when handing off to a fresh agent (via the `orca` CLI) would be cheaper over the next
few turns.

## Differences from the Claude Code mod
- Codex hooks cannot ask a question, so the first send is **blocked with the figures**; send again to carry on, or send `hm: handoff` to launch a fresh Codex agent (`orca agent launch --agent codex`).
- Commands are prompts: `hm: status`, `hm: handoff [msg]`, `hm: horizon N`, `hm: mute`, `hm: unmute`.
- Context size comes from the rollout's `token_count` events (`last_token_usage.input_tokens`), which Codex says is not a stable interface.
- Costs are in dollars for GPT-6 Astra (input $10, cached $1, cache write $12.50 per 1M; past 272K input tokens the whole request is billed at 2x input and cache rates, 1.5x output, which is ignored; source: OpenAI's model page, Dec 2026). Other models have no price, so figures are cached-token equivalents (`HANDOFF_METER_FRESH_RATIO`, default 10). Add a model to `PRICES` in `hooks/handoff_meter.py`.
- Not ported: "hand off, close this agent", and the repo-state section of the handoff prompt.

## Install
Copy or symlink this folder as a Codex plugin, or add the hook to `~/.codex/hooks.json`, then review and trust it with `/hooks`.

## Test
`python3 -m pytest -q tests`
