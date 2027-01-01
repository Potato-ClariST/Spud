"""Run after generating the CI map in the RepoMap Python environment."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import repomap_rank as rm


class RepoMapTests(unittest.TestCase):
    def test_kernel_lookup(self):
        entries = {
            'host.rs': [0, *rm.parse('.rs', b'fn run() { launch(c"dflash_capture"); }')],
            'gpu.hip': [0, *rm.parse('.hip', b'KERNEL void dflash_capture(float *x) {}')],
            'other.rs': [0, *rm.parse('.rs', b'// dflash_capture\nfn unrelated() {}')],
        }
        edges = rm.graph(entries)
        self.assertEqual(edges['host.rs']['gpu.hip'], 1)
        self.assertFalse(edges['other.rs'])
        self.assertEqual(rm.rank(edges, {'host.rs'}), ['host.rs', 'gpu.hip', 'other.rs'])

    def test_outputs(self):
        report = (rm.OUT / 'map.txt').read_text('utf8')
        graph = json.loads((rm.OUT / 'graph.json').read_text('utf8'))
        self.assertLessEqual(len(rm.tiktoken.get_encoding('o200k_base').encode_ordinary(report)), 3000)
        self.assertTrue(graph['order'])
        self.assertIn(graph['order'][0], report)
        focus = set(graph['changed']).intersection(graph['definitions'])
        self.assertEqual(set(graph['order'][:len(focus)]), focus)


if __name__ == '__main__':
    unittest.main()
