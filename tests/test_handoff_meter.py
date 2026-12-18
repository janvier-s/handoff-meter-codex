import json, os, subprocess, sys, tempfile
from pathlib import Path

HOOK = Path(__file__).resolve().parent.parent / 'hooks' / 'handoff_meter.py'
sys.path.insert(0, str(HOOK.parent))
import handoff_meter as hm  # noqa: E402


def rollout(ctx, turns=3, steps=4):
    ev = [{'type': 'session_meta', 'payload': {}}]
    for t in range(turns):
        ev.append({'type': 'event_msg', 'payload': {'type': 'task_started'}})
        ev.append({'type': 'response_item', 'payload': {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': f'question {t}'}]}})
        for _ in range(steps):
            ev.append({'type': 'response_item', 'payload': {'type': 'custom_tool_call'}})
            ev.append({'type': 'event_msg', 'payload': {'type': 'token_count', 'info': {'last_token_usage': {'input_tokens': ctx}, 'model_context_window': 258400}}})
        ev.append({'type': 'response_item', 'payload': {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': f'answer {t}'}]}})
    return ev


def write(ev):
    f = tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False)
    f.write('\n'.join(json.dumps(e) for e in ev))
    f.close()
    return f.name


def run(prompt, path, data, sid='s1', extra_env=None):
    env = dict(os.environ, PLUGIN_DATA=data, HANDOFF_METER_CHECK='0')
    if extra_env:
        env.update(extra_env)
    r = subprocess.run([sys.executable, '-I', str(HOOK)], input=json.dumps({'session_id': sid, 'prompt': prompt, 'transcript_path': path, 'cwd': '/tmp', 'model': 'x'}), capture_output=True, text=True, env=env)
    return r.stdout.strip(), r.returncode


def test_measure():
    ctx, window, steps = hm.measure(rollout(150000))
    assert (ctx, window, steps) == (150000, 258400, 4)


def test_small_context_passes():
    out, rc = run('hi', write(rollout(20000)), tempfile.mkdtemp())
    assert out == '' and rc == 0


def test_long_context_blocks_once_then_passes():
    d, p = tempfile.mkdtemp(), write(rollout(200000))
    out, _ = run('next', p, d)
    reason = json.loads(out)['reason']
    assert json.loads(out)['decision'] == 'block' and 'Handoff pays off' in reason and '—' not in reason
    out2, _ = run('next', p, d)
    assert out2 == ''


def test_mute_and_status():
    d, p = tempfile.mkdtemp(), write(rollout(200000))
    assert 'muted' in run('hm: mute', p, d)[0]
    assert run('next', p, d)[0] == ''
    assert 'context 200k' in run('hm: status', p, d)[0]


def test_astra_long_context_doubles():
    pr = hm.price_of('gpt-6-astra')
    short, long_ = hm.estimate(270000, 4, 10, pr), hm.estimate(280000, 4, 10, pr)
    assert long_['long'] and not short['long'] and long_['cont'] > 2 * short['cont'] * 0.99
    assert hm.price_of('gpt-5.6-terra') is None
    assert hm.price_of('gpt-6.3-astra')[0] == 0.4 and hm.price_of('gpt-6-astra')[0] == 1.0 and hm.price_of('gpt-6.2-astra')[0] == 0.4
    assert long_['dollars'] and '$' in hm.line(280000, 1050000, 4, 10, long_)


def test_estimate_break_even():
    e = hm.estimate(200000, 4, 10)
    assert e['saving'] > 0 and e['break_even'] == 1
    assert hm.estimate(30000, 4, 10)['saving'] < 0


def test_excerpt_folds_tools_and_skips_env():
    ev = rollout(1000, turns=1) + [{'type': 'response_item', 'payload': {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': '<environment_context>x'}]}}]
    out = hm.excerpt(ev)
    assert 'User: question 0' in out and '[4 tool calls]' in out and 'environment_context' not in out


def test_handoff_prompt():
    p = hm.handoff_prompt('/t.jsonl', 'recent', 'do x')
    assert p.startswith(hm.HANDOFF_MARK) and '/t.jsonl' in p and 'do x' in p


DISPATCH = "You are working inside Orca, a multi-agent IDE. You are a dispatched worker.\nYour task ID is: task_49575457ede5"


def user_msg(text):
    return {'type': 'response_item', 'payload': {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': text}]}}


def test_wrap_up_prompt_is_never_held():
    d, p = tempfile.mkdtemp(), write(rollout(200000))
    assert run('RESTART REQUEST: commit, write progress.md and report with worker_done', p, d)[0] == ''
    assert run('checkpoint now, then /exit', p, d)[0] == ''


def test_agent_mail_is_never_held():
    d, p = tempfile.mkdtemp(), write(rollout(200000))
    assert run('You have 1 orchestration message (msg_x). Run `orca orchestration check --run r`.', p, d)[0] == ''


def test_orchestration_worker_is_never_held_and_refuses_handoff():
    d, p = tempfile.mkdtemp(), write([user_msg(DISPATCH)] + rollout(200000))
    assert run('keep going', p, d)[0] == ''
    out = json.loads(run('hm: handoff', p, d)[0])['reason']
    assert 'not handing off' in out
    assert 'Orca orchestration: True' in run('hm: status', p, d)[0]


def test_coordinator_is_recognised_by_its_commands():
    call = {'type': 'response_item', 'payload': {'type': 'function_call', 'arguments': json.dumps({'cmd': 'orca orchestration run-create --json'})}}
    d, p = tempfile.mkdtemp(), write(rollout(200000) + [call])
    assert run('next', p, d)[0] == ''


def test_handoff_prompt_in_orca():
    assert 'orchestration' not in hm.handoff_prompt('/t', 'r', '')
    assert 'not the prior session' in hm.handoff_prompt('/t', 'r', '', 'workspace')
    p = hm.handoff_prompt('/t', 'r', 'do x', 'orchestration')
    assert '`orca orchestration run-use`' in p and 'worker_done' in p and p.rstrip().endswith('do x')


def test_pressure_warning(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('PLUGIN_DATA', str(tmp_path))
    path = tmp_path / 'session.jsonl'
    def check(ctx, extra=None, sid='a'):
        events = rollout(ctx, 1, 1) + (extra or [])
        path.write_text('\n'.join(map(json.dumps, events)))
        hm.main(dict(session_id=sid, transcript_path=str(path), hook_event_name='PostToolUse'))
        return capsys.readouterr().out
    assert not check(219639)
    result = json.loads(check(219640))['hookSpecificOutput']
    assert result['hookEventName'] == 'PostToolUse' and '85%' in result['additionalContext']
    assert not check(240000)
    assert check(240000, sid='b')
    assert not check(210000) and not check(230000)
    assert not check(100000) and check(230000)
    assert not check(230000, [{'type': 'compacted'}]) and check(230000)
    assert not check(230000, [{'type': 'turn_context'}], 'c')
    assert not check(230000, [{'type': 'event_msg', 'payload': {'type': 'token_count'}}], 'c')
    hm.save_state('c', {'muted': True})
    assert not check(230000, sid='c')


def plan_call(steps):
    return {'type': 'response_item', 'payload': {'type': 'function_call', 'name': 'update_plan', 'arguments': json.dumps({'plan': steps})}}


def test_completed_plan_in_latest_turn_skips_locally():
    done = [{'step': 'Edit parser', 'status': 'completed'}, {'step': 'Run tests', 'status': 'completed'}]
    ev = rollout(200000) + [plan_call(done)]
    d, p = tempfile.mkdtemp(), write(ev)
    # Completed plan in latest turn skips without calling codex exec or recording warned_ctx.
    assert run('commit it', p, d)[0] == ''
    # Once a new turn starts without a fresh completed plan, the meter can trigger again.
    ev2 = ev + [{'type': 'event_msg', 'payload': {'type': 'task_started'}}, user_msg('now build feature y')]
    p2 = write(ev2)
    assert json.loads(run('keep going', p2, d)[0])['decision'] == 'block'


def test_parse_progress_and_snapshot():
    ev = rollout(200000, turns=2) + [plan_call([{'step': 'Fix bug', 'status': 'completed'}, {'step': 'Add tests', 'status': 'in_progress'}])]
    plan, recent = hm.extract_plan(ev)
    assert recent and plan == [('completed', 'Fix bug'), ('in_progress', 'Add tests')]
    snap = hm.progress_snapshot(ev, 'finish the tests', plan)
    assert 'Goal: question 0' in snap and '[in_progress] Add tests' in snap and 'Pending user message: finish the tests' in snap
    assert hm.parse_progress('```json\n{"turns": 1, "wrappingUp": false, "reason": "final check — done."}\n```') == {
        'turns': 1, 'wrapping_up': True, 'reason': 'final check, done',
    }
    assert hm.parse_progress('{"turns": 99, "wrappingUp": false, "reason": "big job"}')['turns'] == 20
    assert hm.parse_progress('garbage') is None


def test_side_check_skips_wrap_up_and_recommends_when_worth_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('PLUGIN_DATA', str(tmp_path))
    monkeypatch.delenv('HANDOFF_METER_CHECK', raising=False)
    monkeypatch.delenv('HANDOFF_METER_IN_CHECK', raising=False)
    path = tmp_path / 'session.jsonl'
    # At 120k with 4 steps on GPT-6.3 Astra, break-even is 5 turns.
    path.write_text('\n'.join(map(json.dumps, rollout(120000, turns=2, steps=4))))
    inp = {'session_id': 's-prog', 'prompt': 'next step', 'transcript_path': str(path), 'cwd': str(tmp_path), 'model': 'gpt-6.3-astra'}

    # Wrapping up -> silently skipped.
    monkeypatch.setattr(hm, 'estimate_progress', lambda *a, **kw: {'turns': 1, 'wrapping_up': True, 'reason': 'final check'})
    hm.main(inp)
    assert capsys.readouterr().out == ''

    # 3 turns left (< 5 break-even) -> silently skipped.
    monkeypatch.setattr(hm, 'estimate_progress', lambda *a, **kw: {'turns': 3, 'wrapping_up': False, 'reason': 'small tweak'})
    hm.main(inp)
    assert capsys.readouterr().out == ''

    # 8 turns left -> blocks with short recommendation and no em dashes.
    monkeypatch.setattr(hm, 'estimate_progress', lambda *a, **kw: {'turns': 8, 'wrapping_up': False, 'reason': '3 files left to edit'})
    hm.main(inp)
    out = json.loads(capsys.readouterr().out)
    assert out['decision'] == 'block'
    assert '~8 turns left (3 files left to edit)' in out['reason']
    assert 'Handoff recommended:' in out['reason']
    assert '—' not in out['reason']


def test_recursion_guard_skips_everything():
    d, p = tempfile.mkdtemp(), write(rollout(200000))
    assert run('next', p, d, extra_env={'HANDOFF_METER_IN_CHECK': '1'})[0] == ''


def test_estimate_progress_invokes_ephemeral_codex_exec(monkeypatch):
    monkeypatch.delenv('HANDOFF_METER_CHECK', raising=False)
    monkeypatch.delenv('HANDOFF_METER_IN_CHECK', raising=False)
    monkeypatch.setattr(hm.shutil, 'which', lambda name: '/usr/local/bin/codex' if name == 'codex' else None)
    seen = {}

    def fake_run(argv, **kw):
        seen['argv'] = argv
        seen['env'] = kw.get('env', {})
        out_file = argv[argv.index('-o') + 1]
        Path(out_file).write_text('{"turns": 5, "wrappingUp": false, "reason": "two modules left"}')
        return subprocess.CompletedProcess(argv, 0, '', '')

    monkeypatch.setattr(hm.subprocess, 'run', fake_run)
    res = hm.estimate_progress(rollout(200000, turns=1), 'continue refactor')
    assert res == {'turns': 5, 'wrapping_up': False, 'reason': 'two modules left'}
    assert '--ephemeral' in seen['argv'] and '--ignore-user-config' in seen['argv']
    assert seen['env'].get('HANDOFF_METER_IN_CHECK') == '1'
    assert not Path(seen['argv'][seen['argv'].index('-o') + 1]).exists()
