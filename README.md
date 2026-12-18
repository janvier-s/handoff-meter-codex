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

## When it never holds a prompt
- **Orca orchestration workers and coordinators**: a session that shows a dispatched worker's prompt, agent mail ("You have 1 orchestration message", "──── From: ORCA_SESSION_ID:") or an `orca orchestration` command. A held prompt stalls an unattended worker, and a handoff agent is not the Orca worker (its `worker_done` is refused; a handed-off coordinator competes for the run). `hm: handoff` refuses there; `hm: handoff --force` overrides. Mute the meter for orchestration runs anyway: the detection is a safety net.
- **Wrap-up prompts and near-done sessions**: explicit wrap-up prompts (checkpoint, restart request, `progress.md`, `worker_done`, `/exit`, "wrap up", "hand off") are skipped immediately. If the latest turn finished every step in `update_plan`, it also skips immediately. Otherwise, before blocking, it runs an ephemeral `codex exec` side check (`gpt-6-luna`, low reasoning, configurable via `HANDOFF_METER_CHECK_MODEL`, `HANDOFF_METER_CHECK_TIMEOUT`, or `HANDOFF_METER_CHECK=0` to disable) on the goal, plan, recent chat and pending message: if wrapping up or too few turns remain to pay off, it silently skips; otherwise the block message shows the estimated turns left and recommendation.
- A handoff from inside Orca tells the new agent it is not the prior session and must not run `orca orchestration run-use`, worker-start, worker-stop or worker_done.

## Install
Copy or symlink this folder as a Codex plugin, or add the hook to `~/.codex/hooks.json`, then review and trust it with `/hooks`.

## Test
`python3 -m pytest -q tests`

## Context warnings

On macOS and Linux, PostToolUse sends the model a short advisory at 85% of the reported context window. It uses the last recorded input count, which can lag by a tool call. It rearms below 75% or on observing a compaction before the next sample. Missing measurements are skipped. The warning respects the plugin mute setting and never blocks or launches a handoff.

For warnings alone, register only the PostToolUse entry with an absolute script path in ~/.codex/hooks.json and review it in /hooks. Remove that standalone entry before enabling the full plugin.
