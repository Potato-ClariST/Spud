"""Offline task history, working-tree drift and real stdio interop."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import handoff

NOTE = dict(author='client-A', topic='Muse FFN', status='ready', goal='核對入口',
            progress='已定位', checks='未測 GPU', next_step='閱讀指引', files=['AGENTS.md'])


def scratch():
    root = ROOT / 'target'
    root.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


class LocalNotes(unittest.TestCase):
    def setUp(self):
        tmp = scratch()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / 'notes' / 'tasks.sqlite3'
        self.file = self.root / 'AGENTS.md'
        self.file.write_text('first')
        self.enterContext(patch.object(handoff, 'ROOT', self.root))
        self.enterContext(patch.object(handoff.repomap, 'changes', return_value={'AGENTS.md'}))
        self.enterContext(patch.object(handoff, 'git', side_effect=lambda a, *args:
            {'ls-files': 'AGENTS.md\0', 'branch': 'main', 'rev-parse': 'a'*40}[a]))

    def test_reject_before_write(self):
        self.assertEqual(handoff.recent(db=self.db), [])
        for edit in [dict(files=['../AGENTS.md']), dict(files=['/AGENTS.md']),
                     dict(files=['scripts/private.py']), dict(files=['target/debug/a.rs']),
                     dict(goal=''), dict(status='blocked'), dict(progress='x'*701),
                     dict(author='sk-'+'x'*32), dict(extra=True), dict(files=[])]:
            with self.assertRaises(ValueError):
                handoff.save('task', 0, NOTE | edit, db=self.db)
        self.assertFalse(self.db.parent.exists())

    def test_config_launch(self):
        output = subprocess.check_output([sys.executable, '-B', 'scripts/spud_mcp.py',
                                          '--allow-handoff', '--config'], cwd=ROOT, timeout=30)
        config = json.loads(output)['mcpServers']['spud']
        self.assertEqual(config['command'], sys.executable)
        self.assertEqual(config['args'], ['-B', str(ROOT / 'scripts/spud_mcp.py'), '--allow-handoff'])

    def test_dirty_to_dirty_and_deleted(self):
        handoff.save('demo', 0, NOTE, db=self.db)
        self.assertFalse(handoff.read('demo', db=self.db)['recheck'])
        self.file.write_text('second')
        self.assertEqual(handoff.read('demo', db=self.db)['changed_files'], NOTE['files'])
        self.file.unlink()
        self.assertTrue(handoff.read('demo', db=self.db)['recheck'])

    def test_concurrent_writers_and_history(self):
        handoff.save('demo', 0, NOTE, db=self.db)

        def write(author):
            try:
                return handoff.save('demo', 1, NOTE | dict(author=author), db=self.db)['revision']
            except ValueError as err:
                self.assertIn('Revision conflict', str(err))
                return 0

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(write, ['B', 'C'])), [0, 2])
        self.assertEqual(handoff.read('demo', 1, db=self.db)['note'], NOTE)
        self.assertTrue(handoff.read('demo', 1, db=self.db)['recheck'])
        self.assertEqual(len(handoff.recent(db=self.db)), 1)
        handoff.save('second', 0, NOTE, db=self.db)
        self.assertEqual(handoff.recent(1, 1, db=self.db)[0]['task'], 'demo')


@asynccontextmanager
async def client(db=None):
    if db is None:
        args = ['-B', str(ROOT / 'scripts/spud_mcp.py')]
    else:
        # Keep both writers away from real task history. No database option in production.
        args = ['-B', '-c', 'from pathlib import Path; import sys, spud_mcp; '
                'spud_mcp.server(allow_handoff=True,db=Path(sys.argv[1])).run()', str(db)]
    params = StdioServerParameters(command=sys.executable, args=args, cwd=ROOT / 'scripts')
    async with stdio_client(params) as streams, ClientSession(
            *streams, read_timeout_seconds=timedelta(seconds=40)) as session:
        await session.initialize()
        yield session


async def call(session, name, **args):
    result = await session.call_tool(name, args)
    if result.isError:
        raise AssertionError(result.content)
    return json.loads(result.content[0].text)


def cli(db, *args, note=None):
    entry = ('from pathlib import Path; import sys, handoff; '
             'sys.stdout.reconfigure(encoding="utf8"); handoff.main(db=Path(sys.argv.pop(1)))')
    data = json.dumps(note, ensure_ascii=False).encode() if note else b''
    return json.loads(subprocess.check_output([sys.executable, '-B', '-c', entry, str(db), *args],
                                              input=data, cwd=ROOT / 'scripts', timeout=30))


class Stdio(unittest.IsolatedAsyncioTestCase):
    async def test_read_only_live_tools(self):
        async with client() as session:
            tools = (await session.list_tools()).tools
            self.assertEqual({t.name for t in tools}, {
                'project_context', 'repo_map', 'docs_status', 'handoff_list', 'handoff_read'})
            self.assertTrue(all(t.annotations.readOnlyHint for t in tools))
            result = await call(session, 'repo_map', query='project_context', scope='scripts/')
            self.assertIn(['map', 'scripts/spud_mcp.py'], result['items'])
            info = await session.call_tool('project_context',
                                           dict(topic='Muse FFN', budget=800, ranked=True))
            self.assertFalse(info.isError, info.content)
            self.assertLessEqual(len(info.content[0].text.encode()), 800)
            self.assertIn('muse', info.content[0].text)
            self.assertTrue(json.loads(info.content[0].text)['truncated'])
            self.assertTrue((await session.call_tool('project_context', dict(budget=1))).isError)
            self.assertTrue((await call(session, 'docs_status'))['in_sync'])

    async def test_two_independent_sessions(self):
        with scratch() as temp:
            db = Path(temp) / 'tasks.sqlite3'
            async with client(db) as a, client(db) as b:
                args = dict(task='demo', expected_revision=0, note=NOTE)
                self.assertEqual(await call(b, 'handoff_list'), [])
                self.assertEqual((await call(a, 'handoff_save', **args))['revision'], 1)
                self.assertEqual((await call(b, 'handoff_list'))[0]['author'], 'client-A')
                first = await call(b, 'handoff_read', task='demo')
                self.assertEqual(first['note']['goal'], NOTE['goal'])
                self.assertFalse(first['recheck'])
                updated = dict(args, expected_revision=1, note=NOTE | dict(author='client-B'))
                self.assertEqual((await call(b, 'handoff_save', **updated))['revision'], 2)
                stale = await a.call_tool('handoff_save', updated)
                self.assertTrue(stale.isError)
                self.assertIn('conflict', stale.content[0].text)
                self.assertEqual(cli(db, 'read', 'demo')['note']['author'], 'client-B')
                last = cli(db, 'save', 'demo', '--expected-revision', '2',
                           note=NOTE | dict(author='CLI', status='done'))
                self.assertEqual(last['revision'], 3)
                self.assertEqual((await call(a, 'handoff_read', task='demo'))['note']['status'], 'done')


if __name__ == '__main__':
    unittest.main()
