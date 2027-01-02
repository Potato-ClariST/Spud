"""Offline checks for the RepoMap handoff and generated guide. No model needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import context as ctx
import project_docs as docs
import project_evidence as evidence
import repomap


class ProjectGuide(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = docs.modules()
        cls.facts = docs.facts()

    def test_generated_guide_and_live_rules(self):
        self.assertEqual(docs.read(docs.CURRENT), docs.generate(self.specs, self.facts))
        self.assertEqual(docs.audit(self.facts), [])
        self.assertIn('--generate', self.facts['commands']['decode'])
        self.assertEqual(self.facts['commands']['menu'], [])

    def test_matrix_trial_registry(self):
        source = docs.read(docs.CAPS)
        default = docs.formats(source)
        trial = docs.formats(source, trial=True)
        self.assertEqual(trial, default + ['Q1_0', 'Q2_0', 'TQ1_0', 'TQ2_0'])
        for item in ('Q1_0 => 25,', 'NVFP4 => 24,'):
            with self.assertRaises(ValueError):
                docs.formats(source.replace(item, item.split('=>')[0] + '=> 0,'))

    def test_invalid_source_anchor(self):
        source = docs.read
        with patch.object(docs, 'read', lambda p: source(p).replace(
                'layer.rs#layer"', 'layer.rs#does_not_exist"') if p.endswith('project-map.json') else source(p)):
            with self.assertRaisesRegex(ValueError, 'does_not_exist'):
                docs.modules()

    def test_old_rules_and_removed_options(self):
        extra = '\nevery 3 changes\nat least 42% before running holdout\nmore than 100 input tokens\n'
        source = docs.read
        def changed(p):
            if p == docs.GUIDE:
                return source(p) + extra
            if p == 'README.md':
                return source(p) + '\n$spud decode --missing-flag 7\nspud obsolete --model demo'
            return source(p)
        with patch.object(docs, 'read', changed):
            messages = '\n'.join(docs.audit(self.facts))
        for part in ['stale', '42%', 'length threshold', '--missing-flag', 'obsolete']:
            self.assertIn(part, messages)

    def test_bad_format_id(self):
        text = docs.read(docs.CAPS)
        with self.assertRaises(ValueError):
            docs.formats(text.replace('F16 => 1,', 'F16 => 0,'))

    def test_topics_and_watched_changes(self):
        for query, keys in [('Muse FFN decode', {'muse', 'ffn', 'decode'}),
                            ('Nano vram residency', {'nano', 'memory'}),
                            ('Qwen4 draft', {'qwen4', 'draft'}),
                            ('dflash_capture', {'draft'})]:
            self.assertTrue(keys <= set(ctx.topics(query, self.specs, set())))
        path = 'crates/spud/kernels/shared/attention/probe.hpp'
        self.assertIn('attention', ctx.topics('', self.specs, {path}))
        self.assertEqual(ctx.topics('', self.specs, {'unrelated.txt'}), [])

    def test_symbol_lines(self):
        self.assertEqual(list(repomap.declarations('a.rs', '\npub fn run() {}')), [('run', 2)])
        self.assertEqual(list(repomap.declarations('k.hip', 'KERNEL void dot() {}')), [('dot', 1)])

    def test_complete_utf8_rows_with_bounded_output(self):
        rows = [('a', '測試'), ('b', '🧪'*100)]
        for machine in (False, True):
            result = ctx.render(rows, 256, machine)
            self.assertLessEqual(len(result.encode()), 256)
            self.assertIn('測試', result)
            self.assertNotIn('🧪', result)
            if machine:
                self.assertTrue(json.loads(result)['truncated'])
                self.assertEqual(json.loads(result)['items'], [['a', '測試']])

    def test_sync_only_generated_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'current.md'
            target.write_bytes(b'outside')
            with self.assertRaisesRegex(ValueError, 'Refusing'):
                docs.sync(target, 'unwanted')
            self.assertEqual(target.read_bytes(), b'outside')

    def test_create_and_update_only_marked_document(self):
        # Exercise same-volume atomic replace, as used by the real guide.
        with tempfile.TemporaryDirectory(dir=docs.ROOT) as tmp:
            target = Path(tmp) / 'current.md'
            for body in ('old', 'new'):
                expected = docs.BANNER+'\n'+body+'\n'
                docs.sync(target, expected)
                self.assertEqual(target.read_bytes(), expected.encode())
            self.assertEqual(list(Path(tmp).iterdir()), [target])


class Evidence(unittest.TestCase):
    def setUp(self):
        self.plan = {'m': dict(model='model', tasks=['math'], exe={'B': 'a'*64},
                               end=100, mode='off', inputs={'math': {'length': 128}})}
        self.rows = [dict(model='m', task='math', valid='True', pair=str(i),
                          order='AB' if i % 2 else 'BA', prefill_tps_B=str(i),
                          client_decode_tps_B=str(10*i)) for i in range(1, 5)]

    def report(self):
        with patch.object(evidence, 'public', return_value=json.dumps(self.plan)), \
                patch.object(evidence, 'rows', return_value=self.rows):
            return list(evidence.paired(Path('unused')))

    def test_eligible_pairs_only(self):
        self.assertEqual(self.report()[0]['decode'], 25)
        self.rows[1]['valid'] = 'False'
        self.assertEqual(self.report()[0]['n'], 3)
        self.rows[0]['valid'] = 'False'
        self.assertEqual(self.report(), [])

    def test_bad_pair(self):
        for key, value in [('pair', '2'), ('order', 'BA'), ('prefill_tps_B', 'nan')]:
            old = self.rows[0][key]
            self.rows[0][key] = value
            with self.assertRaises(ValueError):
                self.report()
            self.rows[0][key] = old


if __name__ == '__main__':
    unittest.main()
