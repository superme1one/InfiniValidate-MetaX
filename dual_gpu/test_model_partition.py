import hashlib,json,pathlib,unittest
from model_patch import patch,restore,policy,PRIMARY,PEER
B=pathlib.Path(__file__).resolve().parent
class ModelPartitionTests(unittest.TestCase):
 def test_restore_normalized_source(self):
  b=(B/'accepted_pair_model.hpp').read_bytes();p=json.loads((B/'source_proof.json').read_bytes());self.assertEqual(hashlib.sha256(b).hexdigest(),p['pair_model.hpp']);v=patch(b);self.assertEqual(restore(v),b);self.assertEqual(v,(B/'pair_model.hpp').read_bytes())
 def test_full_buffer_partition(self):
  h,i=3584,18944;self.assertEqual(PRIMARY+PEER,32768);self.assertEqual(PRIMARY*h*2+PEER*h*2,32768*h*2)
  for n in (PRIMARY,PEER):
   self.assertEqual(n%256,0);self.assertLess(n,2**31);self.assertEqual(n*i*2*2//(2*i*2),n);self.assertEqual(n*i*2//(i*2),n)
  self.assertEqual(PEER*h*2,110100480)
 def test_policy_and_unchanged_math_cleanup(self):
  b=(B/'accepted_pair_policy.hpp').read_bytes();self.assertEqual(policy(b),(B/'pair_policy.hpp').read_bytes())
  old=(B/'accepted_pair_model.hpp').read_bytes();new=patch(old)
  for key in (b'a.gemm(',b'a.swiglu(',b'a.peer(',b'a.sync(',b'a.set(',b'pair_ok(a.set(0),"restore_output")',b'catch(...){poisoned=true;close();throw;}'):
   self.assertEqual(old.count(key),new.count(key))
  self.assertEqual(old[old.index(b' int close()'):old.index(b' PairWeights& layer')],new[new.index(b' int close()'):new.index(b' PairWeights& layer')])
 def test_reject_unexpected_original(self):
  b=(B/'accepted_pair_model.hpp').read_bytes().replace(b'2*I,ROWS,H,&alpha',b'2*I,CHANGED,H,&alpha')
  with self.assertRaises(AssertionError):patch(b)
if __name__=='__main__':unittest.main()

