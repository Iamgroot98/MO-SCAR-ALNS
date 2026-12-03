"""Independent tests for archive geometry, search budget, exact repair and C5."""
import unittest,itertools,copy
import numpy as np
from uowsn import Instance,LAM,State
from aco import BatchEvaluator
from pareto import ParetoArchive,hypervolume_3d,dominates
from mo_scar_anls import (Config,SearchEvaluator,run_hybrid,exact_subset_repair,
                          feasible,project_warm_start,AdaptiveSelector)

def hv_inclusion_exclusion(points,reference):
    answer=0.
    for k in range(1,len(points)+1):
        for subset in itertools.combinations(points,k):
            low=np.max(subset,axis=0)
            answer+=(-1)**(k+1)*np.prod(np.maximum(0,reference-low))
    return answer

class GeometryTests(unittest.TestCase):
    def test_hypervolume_against_independent_box_union(self):
        rng=np.random.default_rng(51);reference=np.array([1.05]*3)
        for n in range(1,7):
            for _ in range(12):
                points=rng.random((n,3))
                self.assertAlmostEqual(hypervolume_3d(points,reference),hv_inclusion_exclusion(points,reference),places=12)
        self.assertEqual(hypervolume_3d([]),0.)
        self.assertAlmostEqual(hypervolume_3d([[0,0,0],[.2,.2,.2]],(1,1,1)),1.)
    def test_archive_cap_dominance_ties_and_nonloss(self):
        archive=ParetoArchive(4);rng=np.random.default_rng(20);previous=0.
        for i in range(80):
            f=rng.dirichlet(np.ones(3))
            archive.add(np.array([[i%2]],bool),f)
            self.assertLessEqual(len(archive),4)
            self.assertGreaterEqual(archive.hv+1e-12,previous);previous=archive.hv
            for a,b in itertools.permutations(archive.entries,2):self.assertFalse(dominates(a.key,b.key))
        self.assertGreater(archive.pruned,0)
        size=len(archive);entry=archive.entries[0]
        inserted,_=archive.add(entry.x,entry.f+1e-14)
        self.assertFalse(inserted);self.assertEqual(len(archive),size)
    def test_adaptive_probabilities(self):
        selector=AdaptiveSelector(['a','b','c'])
        selector.credit(0,10.);selector.credit(1,0.);selector.update()
        self.assertGreater(selector.probabilities()[0],selector.probabilities()[1])
        self.assertAlmostEqual(selector.probabilities().sum(),1.)
        self.assertTrue(np.all(selector.probabilities()>0))

class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.I=Instance(20,120)
    def assert_result(self,I,r,reference=None,limit=None):
        self.assertEqual(r['evaluations'],r['config']['budget'])
        self.assertLessEqual(len(r['archive']),r['config']['archive_size'])
        F=[]
        for entry in r['archive']:
            x=np.array(entry['x'],bool);f=np.array(entry['f'])
            self.assertTrue(feasible(I,x,reference,limit))
            self.assertTrue(np.allclose(f,I.full_eval(x,(I.avail,I.rate,I.C))[0],atol=1e-12,rtol=0))
            F.append(np.round(f,12))
        for a,b in itertools.permutations(F,2):self.assertFalse(dominates(a,b))
        x=np.array(r['best_x'],bool)
        self.assertTrue(feasible(I,x,reference,limit))
        self.assertAlmostEqual(float(LAM@I.full_eval(x,(I.avail,I.rate,I.C))[0]),r['best_scalar'],places=12)
        trace=r['trace'];self.assertTrue(np.all(np.diff([v['hypervolume'] for v in trace])>=-1e-12))
        self.assertTrue(np.all(np.diff([v['best_scalar'] for v in trace])<=1e-12))
    def test_small_and_awkward_budgets_no_overrun(self):
        for budget in [1,2,7,8,9,13,21,47,101]:
            with self.subTest(budget=budget):
                r=run_hybrid(self.I,77,Config(budget=budget,archive_size=8,validate_evaluations=True,log_every=5))
                self.assert_result(self.I,r)
    def test_all_repairs_and_reproducibility(self):
        cfg=Config(budget=1000,archive_size=15,segment=3,validate_evaluations=True)
        a=run_hybrid(self.I,6000,cfg);b=run_hybrid(self.I,6000,cfg)
        self.assert_result(self.I,a)
        self.assertEqual(a['archive'],b['archive']);self.assertEqual(a['trace'],b['trace'])
        self.assertEqual(a['operator_history'],b['operator_history'])
        self.assertEqual(set(v['repair'] for v in a['iterations']),{'greedy','regret2','exact_subset'})
        self.assertEqual(sum(v['objective_calls'] for v in a['iterations'])+8,1000)
        self.assertGreater(len(a['exact_certificates']),0)
    def test_exact_restricted_optimum_independent_enumeration(self):
        I=self.I;cfg=Config(budget=200,exact_components=6)
        archive=ParetoArchive(20);ev=SearchEvaluator(I,cfg,archive)
        core=np.zeros((I.E,I.H),bool);f=ev.evaluate(core)[0];w=np.array([.7,.2,.1])
        x,fx,certificate=exact_subset_repair(I,core,f,[],w,np.random.default_rng(9),ev,cfg)
        best=float('inf');feasible_count=0
        for mask in range(1<<len(certificate['pool'])):
            candidate=core.copy()
            for i,pos in enumerate(certificate['pool']):
                if mask>>i&1:candidate.flat[pos]=True
            if I.check_feasible(candidate):
                feasible_count+=1;best=min(best,float(w@I.full_eval(candidate,(I.avail,I.rate,I.C))[0]))
        self.assertAlmostEqual(float(w@fx),best,places=12)
        self.assertEqual(feasible_count,certificate['feasible_subsets'])
        self.assertTrue(certificate['complete'])
    def test_online_zero_change_and_reference_only_api(self):
        st=State(self.I);st.random_feasible(np.random.default_rng(8));reference=st.x.copy()
        result=run_hybrid(self.I,11,Config(budget=65,archive_size=10),reference=reference,max_changes=0)
        self.assert_result(self.I,result,reference,0)
        self.assertTrue(np.array_equal(result['best_x'],reference))
    def test_warm_start_new_conflicts_and_projection_failure(self):
        I=copy.deepcopy(self.I)
        # Two otherwise disjoint active links become robust conflicts in a new snapshot.
        pair=next((a,b) for a in range(I.E) for b in range(a+1,I.E) if not I.HC[a,b])
        ref=np.zeros((I.E,I.H),bool);ref[pair[0],0]=True;ref[pair[1],0]=True
        self.assertTrue(self.I.check_feasible(ref))
        I.HC[pair]=I.HC[pair[::-1]]=1
        projected=project_warm_start(I,ref,ref,2);self.assertTrue(feasible(I,projected,ref,2))
        with self.assertRaisesRegex(ValueError,'does not prove infeasibility'):
            project_warm_start(I,ref,ref,0)
        result=run_hybrid(I,3,Config(budget=150,archive_size=10,validate_evaluations=True),warm_start=ref,max_changes=2)
        self.assert_result(I,result,ref,2)
    def test_warm_archive_objectives_are_rescored(self):
        state=State(self.I);state.random_feasible(np.random.default_rng(4))
        stale=[dict(x=state.x.astype(int).tolist(),f=[-100,-100,-100])]
        result=run_hybrid(self.I,6,Config(budget=20,archive_size=10),initial_archive=stale)
        self.assert_result(self.I,result)
        self.assertTrue(all(min(e['f'])>=-1e-12 for e in result['archive']))

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):run_hybrid(self.I,config=Config(budget=0))
        with self.assertRaises(ValueError):run_hybrid(self.I,config=Config(budget=5),max_changes=1)
        with self.assertRaises(ValueError):run_hybrid(self.I,config=Config(budget=5),reference=np.zeros((1,1)),max_changes=1)

if __name__=='__main__':unittest.main(verbosity=2)
