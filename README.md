# handoff-meter for Codex

Port of [handoff-meter](https://github.com/janvier-s/handoff-meter) (Claude Code) to Codex hooks. A `UserPromptSubmit`
hook that holds a prompt once when handing off to a fresh agent (via the `orca` CLI) would be cheaper over the next
few turns.

## Differences from the Claude Code mod
- Codex hooks cannot ask a question, so the first send is **blocked with the figures**; send again to carry on, or send `hm: handoff` to launch a fresh Codex agent (`orca agent launch --agent codex`).
- Commands are prompts: `hm: status`, `hm: handoff [msg]`, `hm: horizon N`, `hm: mute`, `hm: unmute`.
- Context size comes from the rollout's `token_count` events (`last_token_usage.input_tokens`), which Codex says is not a stable interface.
- Costs are in cached-input-token equivalents (an uncached token = `HANDOFF_METER_FRESH_RATIO`, default 10, cached reads). OpenAI has no cache-write premium. Set `HANDOFF_METER_PRICE` ($ per million cached tokens) to show dollars.
- Not ported: "hand off, close this agent", and the repo-state section of the handoff prompt.

## Install
Copy or symlink this folder as a Codex plugin, or add the hook to `~/.codex/hooks.json`, then review and trust it with `/hooks`.

## Test
`python3 -m pytest -q tests`
