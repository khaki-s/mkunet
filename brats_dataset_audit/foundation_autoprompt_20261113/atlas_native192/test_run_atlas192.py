"""Verify low-memory rejection occurs before a model process can start."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_atlas192 as launcher


class MemoryGuardTest(unittest.TestCase):
    def test_insufficient_free_memory_does_not_start_worker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            with patch.object(launcher,'gpu_state',return_value={4:19.5}), \
                 patch.object(launcher.subprocess,'run') as process:
                with self.assertRaisesRegex(RuntimeError,'no model forward was started'):
                    launcher.run_gpu(['collect'],4,'test',root,20.)
                process.assert_not_called()
            self.assertEqual(list(root.iterdir()),[])


if __name__=='__main__': unittest.main()
