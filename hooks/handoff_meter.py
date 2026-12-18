#!/usr/bin/env python3
"""handoff-meter for Codex: a UserPromptSubmit hook.

Holds a prompt once when handing off to a fresh agent would be cheaper over the next few turns, and says why.
Codex hooks cannot ask a question, so the interaction is: the first send is blocked with the figures; send again to
carry on, or send `hm: handoff` to start a fresh Codex agent in the same Orca workspace.

Run as `python3 -I handoff_meter.py` (reads the hook JSON on stdin).
"""
import json, math, os, re, shutil, statistics, subprocess, sys, tempfile, time
from pathlib import Path

DEFAULT_HORIZON = 10      # turns you expect to keep going
DEFAULT_BASELINE = 20000  # a fresh Codex session's first context, tokens
DEFAULT_NOTE = 3000       # the handoff prompt, tokens
DEFAULT_REREAD = 20000    # what the fresh agent reads again, tokens
DEFAULT_STEPS = 8         # model requests per turn until measured
MIN_SAVING = 0.25         # hold only if handing off saves at least this fraction of the carry-on cost
MIN_CTX = 60000           # never bother below this context size
REWARN_GROWTH = 1.25      # warn again only after the context grew by this factor
EXCERPT_CHARS = 16000
MESSAGE_CHARS = 4000
TAIL_BYTES = 3_000_000
ORCA_BINS = ['orca', '/Applications/Orca.app/Contents/Resources/bin/orca']
HANDOFF_MARK = 'Continue work from a prior Codex session'
CHECK_MODEL = os.environ.get('HANDOFF_METER_CHECK_MODEL', 'gpt-6-luna')
CHECK_TIMEOUT = float(os.environ.get('HANDOFF_METER_CHECK_TIMEOUT', '12'))
PROGRESS_MAX_TURNS = 20
PROGRESS_PROMPT = (
    'Estimate how many more user turns (including the pending message) remain in this coding session '
    'before the current task finishes, wraps up, checkpoints, or restarts.\n'
    'Reply with ONLY a JSON object: {"turns": <integer 1-20>, "wrappingUp": <boolean>, "reason": "<under 8 words>"}.\n'
    'Set wrappingUp=true if the agent is finishing up, running a final check, committing, checkpointing, '
    'restarting, or answering a quick closing question (about 1-2 turns left).\n'
    'Set wrappingUp=false if substantial work, multiple files or steps, debugging, or a new task remains.\n\n'
)

# Orca orchestration. A blocked prompt stalls an unattended worker, and a handoff agent is not the Orca worker: its
# worker_done is refused (worker_identity_changed) and a handed-off coordinator competes for the run. A session is
# part of a run once it shows a dispatched worker's prompt, agent mail, or an `orca orchestration` command.
ORCA_DISPATCH = re.compile(r'You are a dispatched worker\b|^Your task ID is: task_|\bdispatch[_ ]id\b', re.I | re.M)
ORCA_MAIL = re.compile(r'^\s*(You have \d+ (orchestration|agent) messages?\b|─+ From: ORCA_SESSION_ID:|Agent mail\b)', re.I)
ORCA_COMMAND = re.compile(r'\borca\s+orchestration\s+[a-z_-]+')
# A prompt that wraps the session up (checkpoint, restart, final report, exit): about one turn is left, so a handoff
# cannot pay for itself and the prompt is never held.
WRAP_UP = re.compile(r'\b(checkpoint|worker_done|progress\.md|wrap(ping)?[ -]up|hand(ing)?[ -]?off|restart (request|checkpoint)|(before|for) (a|the|your) restart)\b|(^|\s)/exit\b', re.I)
ORCA_RULES = ('Do not run `orca orchestration run-use`, worker-start, worker-stop or worker_done: the run, its workers and its '
              'dispatches belong to the original coordinator and workers. Report with a plain status message to the coordinator '
              'and a file (such as progress.md), and let the coordinator decide what happens next.')

# $ per million tokens: (cached read, cache write, long-context threshold, long multiplier on read and write).
# Source: OpenAI's GPT-6 Astra model page, December 2026. Input $10, cached $1, cache write 1.25x input; past 272K input
# tokens the whole request is billed at 2x input and cache rates (and 1.5x output, which this meter ignores: it is about
# the same either way). Other models have no price here, so the meter falls back to cached-token equivalents.
# GPT-6.3 Astra (Codex pricing page, Dec 2026): input $8, cached $0.40, output $40. The page gives no cache-write price or
# long-context tier for it; both are ASSUMED here to follow GPT-6 Astra (write 1.25x input, 2x past 272K). Most specific first.
PRICES = [('6.3-astra', 0.4, 10.0, 272_000, 2.0), ('astra-6.3', 0.4, 10.0, 272_000, 2.0),
          ('6.2-astra', 0.4, 10.0, 272_000, 2.0), ('astra-6.2', 0.4, 10.0, 272_000, 2.0),  # same rates as 6.3 per the pricing page
          ('astra', 1.0, 12.5, 272_000, 2.0)]
FRESH_RATIO = float(os.environ.get('HANDOFF_METER_FRESH_RATIO', '10'))  # fallback: uncached token = this many cached reads


def price_of(model):
    m = (model or '').lower()
    for key, read, write, thr, mult in PRICES:
        if key in m:
            return read, write, thr, mult
    return None


def data_dir():
    d = Path(os.environ.get('PLUGIN_DATA') or Path(os.environ.get('CODEX_HOME', Path.home() / '.codex')) / 'handoff-meter')
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_state(sid):
    try:
        return json.loads((data_dir() / 'state.json').read_text()).get(sid, {})
    except Exception:
        return {}


def save_state(sid, st):
    p = data_dir() / 'state.json'
    try:
        all_ = json.loads(p.read_text())
    except Exception:
        all_ = {}
    all_[sid] = st
    for k in list(all_)[:-50]:
        all_.pop(k)
    p.write_text(json.dumps(all_))


def read_tail(path, n=TAIL_BYTES):
    with open(path, 'rb') as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - n))
        data = f.read().decode('utf-8', 'replace')
    lines = data.splitlines()
    return lines[1:] if size > n else lines


def parse(lines):
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return out


def measure(events):
    """Context now and requests per turn, from token_count events in the rollout."""
    ctx, window, per_turn, cur = 0, None, [], 0
    for e in events:
        p = e.get('payload') or {}
        if e.get('type') == 'event_msg':
            t = p.get('type')
            if t == 'task_started':
                if cur:
                    per_turn.append(cur)
                cur = 0
            elif t == 'token_count' and p.get('info'):
                cur += 1
                last = p['info'].get('last_token_usage') or {}
                ctx = last.get('input_tokens') or ctx
                window = p['info'].get('model_context_window') or window
    if cur:
        per_turn.append(cur)
    steps = statistics.median(per_turn[-10:]) if per_turn else DEFAULT_STEPS
    return ctx, window, max(1, steps)


def estimate(ctx, steps, horizon, price=None, baseline=DEFAULT_BASELINE, note=DEFAULT_NOTE, reread=DEFAULT_REREAD):
    """Carrying on re-reads the whole context from cache each request. Handing off pays once to write a smaller fresh
    context, then re-reads that. In dollars when the model has a price, else in cached-input-token equivalents."""
    fresh = baseline + note + reread
    if price:
        read, write, thr, mult = price
        r_ctx = read * (mult if ctx > thr else 1)
        cont = horizon * steps * ctx * r_ctx / 1e6
        hand = (fresh * write + horizon * steps * fresh * read) / 1e6
        gain = steps * (ctx * r_ctx - fresh * read) / 1e6
        once = fresh * write / 1e6
        dollars = True
    else:
        cont = horizon * steps * ctx
        hand = fresh * FRESH_RATIO + horizon * steps * fresh
        gain = steps * (ctx - fresh)
        once = fresh * FRESH_RATIO
        dollars = False
    break_even = None if gain <= 0 else max(1, -(-once // gain))
    return {'cont': cont, 'hand': hand, 'saving': cont - hand, 'break_even': break_even, 'fresh': fresh, 'dollars': dollars,
            'long': bool(price and ctx > price[2])}


def fmt_cost(units, e):
    return f'${units:.2f}' if e['dollars'] else f'{units / 1e6:.1f}M cached-token equivalents'


def line(ctx, window, steps, horizon, e):
    pct = f' ({ctx * 100 // window}% of the window)' if window else ''
    be = f', pays for itself after {int(e["break_even"])} turn{"s" if e["break_even"] > 1 else ""}' if e['break_even'] else ''
    lg = ' Past 272K every request is billed at the long-context rate.' if e['long'] else ''
    return (f'handoff-meter: context {ctx // 1000}k{pct}: the next {horizon} turns here ≈ {fmt_cost(e["cont"], e)}; '
            f'handing off ≈ {fmt_cost(e["hand"], e)} (saves ~{fmt_cost(e["saving"], e)}{be}).{lg}')


def clip(text, limit):
    return text if len(text) <= limit else text[:limit] + ' [...]'


def strip_blocks(text):
    text = re.sub(r'```[\s\S]*?(?:```|$)', '[code]', text)
    return re.sub(r'\s+', ' ', text).strip()


def extract_plan(events):
    """Return (latest_plan, in_last_turn) from update_plan calls or plan_update events."""
    plan, plan_idx, last_turn_idx = [], -1, -1
    for i, e in enumerate(events):
        et = e.get('type')
        p = e.get('payload') or {}
        if et == 'event_msg' and p.get('type') == 'task_started':
            last_turn_idx = i
        elif et == 'event_msg' and p.get('type') == 'plan_update' and isinstance(p.get('plan'), list):
            items = [(str(it.get('status') or 'pending').lower(), clip(strip_blocks(str(it.get('step') or '')), 100))
                     for it in p['plan'][:12] if isinstance(it, dict) and it.get('step')]
            if items:
                plan, plan_idx = items, i
        elif et == 'response_item' and p.get('type') in ('function_call', 'custom_tool_call') and p.get('name') == 'update_plan':
            raw = p.get('arguments')
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except Exception:
                args = None
            if isinstance(args, dict) and isinstance(args.get('plan'), list):
                items = [(str(it.get('status') or 'pending').lower(), clip(strip_blocks(str(it.get('step') or '')), 100))
                         for it in args['plan'][:12] if isinstance(it, dict) and it.get('step')]
                if items:
                    plan, plan_idx = items, i
    return plan, bool(plan and plan_idx >= last_turn_idx)


def progress_snapshot(events, prompt, plan=None):
    parts, turns = [], []
    for e in events:
        if e.get('type') != 'response_item':
            continue
        p = e.get('payload') or {}
        if p.get('type') == 'message' and p.get('role') in ('user', 'assistant'):
            txt = text_of(p)
            if not txt or txt.startswith('<environment_context>') or txt.startswith(HANDOFF_MARK):
                continue
            cleaned = strip_blocks(txt)
            if cleaned:
                turns.append(('U' if p['role'] == 'user' else 'A', cleaned))
    first_user = next((i for i, (r, _) in enumerate(turns) if r == 'U'), -1)
    if first_user >= 0:
        parts.append('Goal: ' + clip(turns[first_user][1], 400))
    if plan:
        parts.append('Plan:\n' + '\n'.join(f'[{st}] {step}' for st, step in plan))
    recent, budget = [], 2200
    for i in range(len(turns) - 1, -1, -1):
        if len(recent) >= 6:
            break
        if i == first_user and recent:
            continue
        role, txt = turns[i]
        row = f'{role}: {clip(txt, 600 if role == "A" else 350)}'
        if len(row) + 1 > budget:
            break
        budget -= len(row) + 1
        recent.append(row)
    if recent:
        parts.append('Recent:\n' + '\n'.join(reversed(recent)))
    pending = strip_blocks(prompt)
    if pending:
        parts.append('Pending user message: ' + clip(pending, 800))
    return '\n\n'.join(parts)


def parse_progress(raw):
    m = re.search(r'\{[\s\S]*\}', raw or '')
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    turns_val = obj.get('turns')
    if not isinstance(turns_val, (int, float)) or isinstance(turns_val, bool) or not math.isfinite(turns_val):
        return None
    turns = max(1, min(PROGRESS_MAX_TURNS, round(turns_val)))
    wrapping_up = obj.get('wrappingUp') is True or turns <= 1
    reason_raw = obj.get('reason')
    if isinstance(reason_raw, str):
        reason = re.sub(r'[\r\n]+', ' ', reason_raw)
        reason = re.sub(r'\s*[—–]\s*', ', ', reason)
        reason = re.sub(r'\s+', ' ', reason).strip().rstrip('.')
        reason = clip(reason, 60)
    else:
        reason = ''
    return {'turns': turns, 'wrapping_up': wrapping_up, 'reason': reason}


def estimate_progress(events, prompt, cwd=None, plan=None):
    if os.environ.get('HANDOFF_METER_CHECK') == '0' or os.environ.get('HANDOFF_METER_IN_CHECK'):
        return None
    codex = shutil.which('codex')
    if not codex:
        return None
    snap = progress_snapshot(events, prompt, plan)
    if not snap:
        return None
    fd, out_path = tempfile.mkstemp(prefix='hm-progress-', suffix='.txt')
    os.close(fd)
    try:
        env = dict(os.environ, HANDOFF_METER_IN_CHECK='1')
        r = subprocess.run(
            [codex, 'exec', '--ephemeral', '--ignore-user-config', '--skip-git-repo-check',
             '--no-subagents', '-s', 'read-only', '-m', CHECK_MODEL,
             '-c', 'model_reasoning_effort=low', '-o', out_path, PROGRESS_PROMPT + snap],
            cwd=cwd or None, capture_output=True, text=True, timeout=CHECK_TIMEOUT, env=env,
        )
        if r.returncode != 0:
            return None
        return parse_progress(Path(out_path).read_text(encoding='utf-8', errors='replace'))
    except Exception:
        return None
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass


def hold_message(ctx, window, horizon, e, progress=None):
    pct = f' ({ctx * 100 // window}%)' if window else ''
    head = f'handoff-meter: context {ctx // 1000}k{pct}'
    be = int(e['break_even']) if e['break_even'] else horizon
    be_txt = f'{be} turn{"s" if be != 1 else ""}'
    lg = ' Past 272K requests cost 2x.' if e['long'] else ''
    tail = ' Resend to carry on, or send `hm: handoff` (`hm: mute` silences).'
    if progress:
        turns = progress['turns']
        why = f' ({progress["reason"]})' if progress['reason'] else ''
        return (f'{head}, ~{turns} turn{"s" if turns != 1 else ""} left{why}. '
                f'Handoff recommended: breaks even after {be_txt}, saves ~{fmt_cost(e["saving"], e)}.{lg}{tail}')
    return (f'{head}. Handoff pays off after >{be_txt} '
            f'(saves ~{fmt_cost(e["saving"], e)} over {horizon} turn{"s" if horizon != 1 else ""}).{lg}{tail}')


def text_of(payload):
    return ' '.join(c.get('text', '') for c in payload.get('content', []) if isinstance(c, dict)).strip()


def excerpt(events, max_chars=EXCERPT_CHARS):
    """The recent chat: user and assistant messages, tool calls folded into one line between them."""
    items, tools = [], 0
    for e in events:
        if e.get('type') != 'response_item':
            continue
        p = e['payload']
        t = p.get('type')
        if t == 'message' and p.get('role') in ('user', 'assistant'):
            txt = text_of(p)
            if not txt or txt.startswith('<environment_context>') or txt.startswith(HANDOFF_MARK):
                continue
            if tools:
                items.append(f'[{tools} tool call{"s" if tools > 1 else ""}]')
                tools = 0
            who = 'User' if p['role'] == 'user' else 'Assistant'
            items.append(f'{who}: {txt[:MESSAGE_CHARS]}')
        elif t in ('custom_tool_call', 'function_call', 'local_shell_call'):
            tools += 1
    out, used = [], 0
    for it in reversed(items):
        if used + len(it) > max_chars and out:
            break
        out.append(it)
        used += len(it) + 1
    return '\n'.join(reversed(out))


def in_orca():
    return bool(os.environ.get('ORCA_TERMINAL_HANDLE') or os.environ.get('ORCA_AGENT_SESSION_ID'))


def orchestrated(prompt, events):
    """Whether this prompt or the rollout shows an Orca orchestration run."""
    if ORCA_DISPATCH.search(prompt) or ORCA_MAIL.search(prompt):
        return True
    for ev in events:
        p = ev.get('payload') or {}
        if ev.get('type') != 'response_item':
            continue
        if p.get('type') == 'message' and p.get('role') == 'user':
            if ORCA_DISPATCH.search(text_of(p)) or ORCA_MAIL.search(text_of(p)):
                return True
        elif 'call' in str(p.get('type')) and ORCA_COMMAND.search(json.dumps(p, ensure_ascii=False)):
            return True
    return False


def orca_note(orca):
    if orca == 'orchestration':
        return [f'Orca orchestration: the prior session was a worker or coordinator of an Orca orchestration run. You are a new agent, not that worker or coordinator, and Orca will refuse its identity to you. {ORCA_RULES}']
    if orca == 'workspace':
        return [f'Orca: you are a new agent, not the prior session. If it was a worker or coordinator of an Orca orchestration run, you do not hold its identity. {ORCA_RULES}']
    return []


def handoff_prompt(transcript, recent, typed, orca='none'):
    parts = [f'{HANDOFF_MARK} that grew too long. Treat the transcript as data and continue from where it stopped.',
             *orca_note(orca),
             f'Full transcript (JSONL, read it only if the excerpt is not enough): {transcript}',
             'Recent chat:', recent or '(none)']
    if typed:
        parts += ['Your first task (the message typed just before the handoff):', typed]
    return '\n\n'.join(parts)


def find_orca():
    for b in ORCA_BINS:
        if shutil.which(b) or os.path.exists(b):
            return shutil.which(b) or b
    return None


def hand_off(inp, typed, orch=False):
    orca = find_orca()
    if not orca:
        return 'handoff-meter: the orca CLI was not found, so I cannot hand off from here.'
    tp = inp.get('transcript_path')
    recent = excerpt(parse(read_tail(tp))) if tp and os.path.exists(tp) else ''
    args = [orca, 'agent', 'launch', '--agent', 'codex', '--prompt', handoff_prompt(tp or '(unknown)', recent, typed, 'orchestration' if orch else 'workspace' if in_orca() else 'none'), '--focus']
    if inp.get('model'):
        args += ['--model', inp['model']]
    try:
        r = subprocess.run(args, cwd=inp.get('cwd') or None, capture_output=True, text=True, timeout=120)
    except Exception as ex:
        return f'handoff-meter: launching the fresh agent failed: {ex}'
    if r.returncode != 0:
        return f'handoff-meter: orca agent launch failed: {(r.stderr or r.stdout).strip()[:300]}'
    return 'handoff-meter: handed off to a fresh Codex agent in this workspace. This session is still open; your message was not sent here.'


def block(reason):
    print(json.dumps({'decision': 'block', 'reason': reason}))


def context_warning(inp):
    """Report the latest complete sample once per pressure episode."""
    import hashlib
    import fcntl

    sid = inp.get('session_id')
    path = inp.get('transcript_path')
    if not sid or not path or load_state(sid).get('muted'):
        return
    marker = data_dir() / ('pressure-' + hashlib.sha256(sid.encode()).hexdigest())
    # Parallel tool completions may read the same rollout.
    with marker.open('a+') as state:
        fcntl.flock(state, fcntl.LOCK_EX)
        state.seek(0)
        warned = bool(state.read())
        for raw in reversed(read_tail(path)):
            if not any(k in raw for k in ('token_count', 'compacted', 'turn_context')):
                continue
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            payload = event.get('payload') or {}
            if event.get('type') == 'compacted' or payload.get('type') == 'context_compacted':
                state.truncate(0)
                return
            if event.get('type') == 'turn_context':
                return
            if event.get('type') != 'event_msg' or payload.get('type') != 'token_count':
                continue
            info = payload.get('info') or {}
            used = (info.get('last_token_usage') or {}).get('input_tokens')
            window = info.get('model_context_window')
            if not all(type(n) is int and n > 0 for n in (used, window)):
                return
            pct = used * 100 // window
            if pct < 75:
                state.truncate(0)
            if warned or pct < 85:
                return
            state.write('1')
            note = (f'Context at {pct}% ({used:,}/{window:,} input tokens at last sample). '
                    'Preserve key decisions and remaining work before compaction. Keep tool output focused.')
            print(json.dumps({'hookSpecificOutput': {
                'hookEventName': 'PostToolUse', 'additionalContext': note}}))
            return


def main(inp):
    if os.environ.get('HANDOFF_METER_IN_CHECK'):
        return
    if inp.get('hook_event_name') == 'PostToolUse':
        return context_warning(inp)
    sid = inp.get('session_id') or 'unknown'
    prompt = (inp.get('prompt') or '').strip()
    st = load_state(sid)
    horizon = st.get('horizon', DEFAULT_HORIZON)

    m = re.match(r'^hm:\s*(\w+)\s*(.*)$', prompt, re.S | re.I)
    tp = inp.get('transcript_path')
    events = parse(read_tail(tp)) if tp and os.path.exists(tp) else []
    ctx, window, steps = measure(events)
    if not st.get('orchestrated') and orchestrated(prompt, events):
        st['orchestrated'] = True
        save_state(sid, st)
    orch = bool(st.get('orchestrated'))

    if m:
        cmd, rest = m.group(1).lower(), m.group(2).strip()
        if cmd == 'status':
            e = estimate(ctx, steps, horizon, price_of(inp.get('model')))
            return block(line(ctx, window, steps, horizon, e) + f' Requests per turn: {steps:g}. Muted: {bool(st.get("muted"))}. Orca orchestration: {orch}.')
        if cmd == 'handoff':
            force = rest.startswith('--force')
            rest = rest[len('--force'):].strip() if force else rest
            if orch and not force:
                return block('handoff-meter: not handing off: this session is part of an Orca orchestration run, and a '
                             'handoff agent cannot take over its identity. Let it finish or checkpoint, then have the '
                             'coordinator start a fresh worker. `hm: handoff --force` hands off anyway.')
            return block(hand_off(inp, st.get('held') or rest, orch))
        if cmd == 'horizon' and rest.isdigit():
            st['horizon'] = int(rest)
            save_state(sid, st)
            return block(f'handoff-meter: horizon set to {rest} turns.')
        if cmd in ('mute', 'unmute'):
            st['muted'] = cmd == 'mute'
            save_state(sid, st)
            return block(f'handoff-meter: {cmd}d.')
        return block('handoff-meter commands: hm: status | hm: handoff [message] | hm: horizon N | hm: mute | hm: unmute')

    if st.get('muted') or ctx < MIN_CTX:
        return
    # Never hold a prompt in an orchestration run (nobody may be there to send it again) or one that wraps up.
    if orch or WRAP_UP.search(prompt):
        return
    price = price_of(inp.get('model'))
    e = estimate(ctx, steps, horizon, price)
    if e['saving'] < MIN_SAVING * e['cont']:
        return
    if st.get('warned_ctx') and ctx < st['warned_ctx'] * REWARN_GROWTH:
        return  # already told them at about this size; this send is the "carry on"
    plan, plan_recent = extract_plan(events)
    if plan and plan_recent and all(status == 'completed' for status, _ in plan):
        return  # latest turn finished every step in the plan
    active_e, active_horizon = e, horizon
    progress = estimate_progress(events, prompt, inp.get('cwd'), plan)
    if progress:
        if progress['wrapping_up']:
            return
        e2 = estimate(ctx, steps, progress['turns'], price)
        if e2['saving'] < MIN_SAVING * e2['cont'] or e2['saving'] <= 0:
            return
        active_e, active_horizon = e2, progress['turns']
    st.update(warned_ctx=ctx, held=prompt)
    save_state(sid, st)
    block(hold_message(ctx, window, active_horizon, active_e, progress))


if __name__ == '__main__':
    try:
        main(json.load(sys.stdin))
    except Exception as ex:  # never break a prompt because the meter failed
        print(f'handoff-meter: {ex}', file=sys.stderr)
        sys.exit(0)
