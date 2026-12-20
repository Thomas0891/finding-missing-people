import unittest, sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent.parent))
from core import Registry, Person, cosine, evaluate, synthetic_dataset
class T(unittest.TestCase):
 def test_cosine_same(self): self.assertAlmostEqual(cosine([1,0],[1,0]),1)
 def test_search_match(self):
  r=Registry([Person("1","A",[1,0]),Person("2","B",[0,1])])
  self.assertEqual(r.search([0.99,0.01])[0]["person_id"],"1")
 def test_evaluate_shape(self):
  d=evaluate(0.55); self.assertIn("precision",d); self.assertGreaterEqual(d["accuracy_synthetic"],0)
 def test_dataset(self):
  r,p=synthetic_dataset(10); self.assertEqual(len(r.people),10); self.assertEqual(len(p),15)
if __name__=="__main__": unittest.main()
