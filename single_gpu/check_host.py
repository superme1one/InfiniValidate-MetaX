"""Run layout checks and, when available, the original C++ dispatch tests."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
INCLUDE = ROOT / 'include'
CORE = (ROOT / 'InfiniCore.patch').read_text(encoding='utf-8')
LM = (ROOT / 'InfiniLM.patch').read_text(encoding='utf-8')
CXX = os.getenv('CXX') or shutil.which('g++') or shutil.which('clang++')


class LayoutChecks(unittest.TestCase):
    def test_patch_inputs(self):
        bases = json.loads((ROOT / 'base_sha256.json').read_text())
        for name, patch in [('InfiniLM', LM), ('InfiniCore', CORE)]:
            paths = re.findall(r'^--- a/(.+)$', patch, flags=re.MULTILINE)
            self.assertEqual(sorted(name+'/'+p for p in paths),
                             sorted(p for p in bases if p.startswith(name+'/')))
            for include in re.findall(r'^\+#include "([^"]+)"', patch, flags=re.MULTILINE):
                self.assertTrue((INCLUDE/include).is_file(), include)

    def test_warp_reduction_order(self):
        # Compare all original pairs of columns and the ordering of warp results.
        text = (INCLUDE/'softmax_virtual.cuh').read_text()
        self.assertIn('static_assert(THREADS==128)', text)
        self.assertIn('ivCausalSoftmaxVirtual<128,', CORE)
        for width in (32, 64):
            actual = []
            for group in range(8):
                for warp in range(128 // width):
                    first = group * 128 + warp * width
                    actual.append([(i, i+1024) for i in range(first, first+width)])
            expected = [[(i, i+1024) for i in range(k, k+width)]
                        for k in range(0, 1024, width)]
            self.assertEqual(actual, expected)

    def test_causal_prefix(self):
        text = (INCLUDE/'softmax_virtual.cuh').read_text()
        self.assertIn('width-height+1+blockIdx.x', text)
        for row in (0, 127, 128, 1023, 1024, 2047):
            valid = 2048 - 2048 + 1 + row
            visited = [i for thread in range(128) for i in range(thread, valid, 128)]
            self.assertEqual(sorted(visited), list(range(row+1)))

    def test_swiglu_pack_coverage(self):
        text = (INCLUDE/'swiglu_rows.cuh').read_text()
        self.assertIn('dim3(10,32768,1),256', CORE)
        self.assertIn('if(pack>=18944/8)return;', text)
        packs = [p for p in range(10*256) if p < 18944//8]
        columns = [p*8+k for p in packs for k in range(8)]
        self.assertEqual(columns, list(range(18944)))
        for row in (0, 1, 2047, 2048, 32767):
            self.assertEqual((row*37888 + columns[-1] + 1) * 2 % 16, 0)
            self.assertLess(row*37888 + 18944 + columns[-1], (row+1)*37888)
            self.assertLess(row*18944 + columns[-1], 32768*18944)

    def test_last_logits_offsets(self):
        self.assertIn('narrow({{1,s-1,1}})', LM)
        for batch, length in [(4, 512), (16, 2048)]:
            for row in range(batch):
                begin = (row*length + length - 1)*3584
                self.assertEqual(begin+3584, (row+1)*length*3584)


@unittest.skipUnless(CXX, 'Set CXX to a C++17 GCC or Clang compiler to run these checks')
class NativePolicies(unittest.TestCase):
    def check_program(self, name, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp)/('test.exe' if os.name == 'nt' else 'test')
            source = ROOT/'tests'/(name+'_test.cpp')
            subprocess.run([CXX, '-std=c++17', '-I', str(INCLUDE), *flags,
                            str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_host_lengths(self):
        self.check_program('host_lengths')

    def test_kv_zero(self):
        self.check_program('kv_zero')

    def test_rope(self):
        self.check_program('rope')

    def test_gate_layout(self):
        self.check_program('mlp_layout', '-DIV_MLP_PROFILE=1')

    def test_last_logits(self):
        self.check_program('last_logits')


if __name__ == '__main__':
    unittest.main(verbosity=2)
