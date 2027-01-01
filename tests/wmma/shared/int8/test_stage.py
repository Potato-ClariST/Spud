"""Offline CPU harness for the staged pair call site, without an engine build."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from shared.int8.apply import SOURCE, stage


class TestStage(unittest.TestCase):
    def setUp(self):
        folder=SOURCE.parents[1]/"target/agent-quality/shared"
        folder.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        self.base=self.root/"crates/spud"
        self.src=self.base/"src/resident"
        for key in ("dflash/graph.rs","dflash/linear.rs","weights/quant/shared_prompt.rs"):
            target=self.src/key
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(SOURCE/"src/resident"/key,target)

    def test_live_crate_refused(self):
        with self.assertRaises(ValueError):
            stage(SOURCE)
        with self.assertRaises(ValueError):
            stage(SOURCE.parents[1])

    def test_source_stability(self):
        changed=stage(self.root)
        self.assertEqual(len(changed),4)
        text=(self.src/"dflash/graph.rs").read_text()
        self.assertEqual(text.count("Matrix::project_paired_rows("),1)
        self.assertEqual(text.count('c"dflash_commit"'),1)
        self.assertEqual(text.count('c"dflash_rope"'),
                         (SOURCE/"src/resident/dflash/graph.rs").read_text().count('c"dflash_rope"'))
        self.assertNotIn("si8p_short",text)
        self.assertFalse((self.src/"gpu").exists())
        with self.assertRaises(ValueError):
            stage(self.base)

    def test_cpu_rust(self):
        stage(self.base)
        quant=self.src/"weights/quant"
        source=(quant/"shared_prompt.rs").read_text()
        guard=self.root/"guard.rs"
        guard.write_text(source[source.index("fn disjoint("):source.index("type Buffer")])
        test=self.root/("paired_cpu.exe" if os.name=="nt" else "paired_cpu")
        env=dict(os.environ,SPUD_CPU_GUARD=str(guard),SPUD_CPU_PAIR=str(quant/"paired.rs"))
        subprocess.run(["rustc","--edition=2024","--test",str(Path(__file__).with_name("paired_cpu.rs")),
                        "-o",str(test)],check=True,env=env,cwd=self.root)
        subprocess.run([str(test),"--test-threads=1"],check=True,cwd=self.root)


if __name__=="__main__":
    unittest.main()
