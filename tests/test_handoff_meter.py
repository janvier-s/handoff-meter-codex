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


def run(prompt, path, data, sid='s1'):
    env = dict(os.environ, PLUGIN_DATA=data)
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
    assert json.loads(out)['decision'] == 'block' and 'handing off' in json.loads(out)['reason']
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
