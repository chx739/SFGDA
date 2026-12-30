"""Synthetic-only QA. Run with python -B tests/test_sfgda_v5.py."""
from copy import deepcopy
from fractions import Fraction as Q
import hashlib
from itertools import permutations
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP/'scripts'))
import common
import numpy as np
from scipy import sparse
from sfgda.graphs import Graph
from src import edge_features as ft, edge_adapt as ea, logreg_solver as lr
from src import preprocessing as prep, decisions as dec, diagnostics as dg


def graphs(n=8):
    return [Graph(i,3,np.array([[0,1,1,0],[1,2,0,0]]),np.array([[i],[1],[i%2]]))
            for i in range(n)]


class Science(unittest.TestCase):
    def test_preprocessing(self):
        spec = prep.fit(graphs(2))
        x,e = prep.encode(graphs(4)[3],spec)
        self.assertEqual(e.shape,(2,4))
        self.assertEqual(x[0,2],1)
        np.testing.assert_allclose(x[:,-1],[.5,2/3,.5])
        g = Graph(0,2,np.zeros((2,0),int),node_attributes=np.array([[2.,1.],[4.,1.]]))
        spec = prep.fit([g],prep.CONTINUOUS)
        np.testing.assert_equal(prep.encode(g,spec)[0][:,:2],[[-1,0],[1,0]])

    def test_cycle(self):
        i = np.arange(16)
        gs = [Graph(k,16,np.array([i,(i+1)%16]),np.isin(i,[0,k]).astype(int)[:,None]) for k in (7,8)]
        spec = prep.fit(gs)
        pair = ('mod_sum',16)
        x,c,enc,_,_ = ft.encode(gs,spec,0,[pair])
        np.testing.assert_allclose(x[0],x[1],atol=1e-12)
        diff = ft.unpack(c[pair][0]-c[pair][1])
        np.testing.assert_allclose(diff[:48],0,atol=1e-12)
        self.assertGreater(np.linalg.norm(diff),1e-9)
        self.assertEqual(np.linalg.matrix_rank(diff,tol=1e-12),1)
        xt,ct,_,r,_ = ft.encode(gs[::-1],spec,0,[pair],enc,node_cap=3,graph_cap=1)
        np.testing.assert_allclose(xt,x,atol=1e-11)
        np.testing.assert_allclose(ct[pair],c[pair],atol=1e-11)
        self.assertEqual(r.shape,(2,2048))

    def test_draws(self):
        bits = ((ft.rademacher(0,0)+1)/2).astype(np.int64)
        self.assertEqual(hashlib.sha256(bits.tobytes()).hexdigest(),
                         '85af6d3f53420cccc4e932265aab333bcbb7323367452e73bb8267871ab31d8e')
        hops = [ft.rademacher(1,h)[:3] for h in range(4)]
        for q in (8,16,24):
            np.testing.assert_array_equal(ft.sketch(hops,q),
                np.stack(hops,axis=1)[:,:,:q].reshape(3,-1)*(1/(2*np.sqrt(q))))

    def test_modularity(self):
        A = np.zeros((5,5))
        A[0,1:4] = A[1:4,0] = 1
        d = A.sum(1)
        z = np.random.default_rng(7).normal(size=(5,32))
        for mode in ea.PLAN['edge_interaction_spec']['edge_modes_registered']:
            self.assertFalse(ft.interaction(A*0,z,mode).any())
            if mode == 'none':
                continue
            adj = A-np.outer(d,d)/6 if mode.startswith('mod') else A
            truth = z.T @ adj @ z/2
            if mode.endswith('diag'):
                h = np.arange(32)//8
                truth[h[:,None]!=h] = 0
            if mode.endswith('deg'):
                truth *= 4/6
            c = ft.interaction(sparse.csr_matrix(A),z,mode)
            np.testing.assert_allclose(c,truth,atol=1e-13)
            v = ft.svec(c)
            np.testing.assert_allclose(ft.unpack(v),c)
            self.assertAlmostEqual(v@v,np.sum(c*c))
        np.testing.assert_allclose(ft.interaction(A,z*0+3,'mod_sum'),0)
        self.assertAlmostEqual(ft.alpha(z,z*0,2)**2,4+np.var(z,axis=0).sum())

    def test_spectral(self):
        rng = np.random.default_rng(8)
        B,C,D = ft.sym(rng.normal(size=(3,32,32)))
        ops,info = ea.operators(B,2)
        M = ops['M']
        w,u = np.linalg.eigh(B)
        S = (u*np.sign(w))@u.T
        np.testing.assert_allclose(M@S@M,B,atol=1e-12)
        np.testing.assert_allclose(ea.operators(-B,2)[0]['M'],M,atol=1e-12)
        np.testing.assert_allclose(np.linalg.eigvalsh(ops['rot']),np.linalg.eigvalsh(M))
        self.assertAlmostEqual(np.sum(ops['iso']**2),info['nuclear'])
        r,t = ea.bridge(ft.svec(np.stack((C,D))),M)
        self.assertAlmostEqual(r@t,np.trace(C@M@M@D@M@M))
        self.assertAlmostEqual(r@ft.svec(S),np.sum(B*C))
        self.assertIsNone(ea.operators(B*0,2)[1]['effective_rank'])

    def test_newton(self):
        rng = np.random.default_rng(5)
        for n,p in ((17,6),(6,17)):
            X = rng.normal(size=(n,p))
            y = np.arange(n)%2
            for lam in (.5,1.,2.):
                w,b,log = lr.fit(X,y,lam)
                self.assertLessEqual(log['grad_inf'],1e-10)
                v,d,_ = lr.fit(X/np.sqrt(lam),y,1.)
                np.testing.assert_allclose(w,v/np.sqrt(lam),atol=1e-9)
                self.assertAlmostEqual(b,d)
                _,r,a,gw,gb = lr.gradient(X,1-2*y,w,b+.2,lam)
                B = a[:,None]*X
                for l,h in zip(lr.primal(B,a,gw,gb,lam),lr.woodbury(B,a,r,w,gw,gb,lam)):
                    np.testing.assert_allclose(l,h,atol=1e-12)
        for bad,lam in ((y,0),(y*0,1),(y,np.nan)):
            self.assertRaises(ValueError,lr.fit,X,bad,lam)

    def test_top_and_decisions(self):
        for perm in permutations(range(4)):
            ids,f,g = np.array([[9,7,2,5],[0,1,-1,-1],[2,1,1,-1]])[:,list(perm)]
            hard,tie = ea.decision(f,g,ids,'fixed_k0')
            self.assertTrue(tie)
            self.assertEqual(set(ids[hard]),{9,2})
            for val in (-1,0):
                self.assertEqual(ea.decision(f*0+val,g,ids,'fixed_k0')[0].sum(),4*(val+1))
        ids = np.random.default_rng(4).permutation(32)
        ties = [0]
        top = ea.neighbors(np.ones((32,1)),ids,ties=ties)
        np.testing.assert_equal(ids[top[0][ids.argmin()]],np.arange(1,26))
        self.assertEqual(ties,[32])
        empty = ea.neighbors(np.zeros((2,2)),[0,1])
        self.assertEqual(ea.jaccard(empty,empty),[None,None])
        for power in ('cos1','cos2'):
            W = ea.affinity(top,10,power)
            self.assertEqual((W-W.T).nnz,0)

    def test_ppr(self):
        W = sparse.csr_matrix([[0.,2,0,0],[2,0,1,0],[0,1,0,0],[0,0,0,0]])
        f = np.arange(4.)
        d = W.toarray().sum(1)
        for lap in ('rw','sym'):
            g,info = ea.smooth(W,f,lap,'1.0')
            D = np.diag(1/np.maximum(d,1))
            T = D@W.toarray() if lap=='rw' else np.sqrt(D)@W.toarray()@np.sqrt(D)
            np.testing.assert_allclose(g,np.linalg.solve(np.eye(4)+np.diag(d>0)-T,f))
            self.assertEqual(g[3],3.)
        self.assertEqual(ea.smooth(W,f*0,'rw','ray_2.0')[1]['gamma'],0.)
        self.assertRaises(ArithmeticError,ea.smooth,W,f,'rw','1.0',max_iter=0)

    def test_grids(self):
        for name,n in zip(('ALIASES','SRC_GRID','TGT_GRID','ALL_KEYS','ELIGIBLE_KEYS','CONFIRM_KEYS'),
                          (36,504,1008,1528,1526,23)):
            values = getattr(ea,name)
            self.assertEqual(len(values),n)
            scope = 'phase2_confirm' if n==23 else 'phase1_dev'
            self.assertEqual(common.digest(ea.ascii_json(values)),
                             ea.PLAN['phase_scopes'][scope][name.lower()+'_sha256'])
        self.assertEqual(len(ea.layout(ea.roster(2))[0]),5)
        self.assertEqual(len(ea.roster(2,ea.DEFAULT)),23)
        self.assertEqual(len(ea.roster(2,ea.ALIASES['ctrl_raw_deg_k0'])),24)
        self.assertRaises(ValueError,ea.roster,2,ea.ALIASES['ctrl_edge_aff_only_zero'])
        for pin in (None,'0'*63,'G'*64,'0'*65):
            self.assertRaises(PermissionError,common.confirm_lock,dict(phase1_summary_sha256=pin))

    def test_packages(self):
        keys = ea.roster(2)
        main,other,_ = ea.train(graphs(),np.arange(8)%2,0,prep.CATEGORICAL,keys,'fixture')
        pkg = ea.unpack(main)
        self.assertEqual(pkg['edge_svec_B'].nbytes,16640)
        self.assertEqual(main,ea.pack(pkg))
        for bad in (main+b'0',main[:-8],main+b'0'*8,b'{"config":0,'+main[1:],
                    main[:-1]+bytes([main[-1]^1])):
            self.assertRaises(ValueError,ea.unpack,bad)
        for k in ('edge_spec','config','input_spec','encoder_spec','rff_spec',None):
            bad = deepcopy(pkg)
            (bad[k] if k else bad)['extra'] = 1
            self.assertRaises(ValueError,ea.pack,bad)
        for field in ('primal_w','edge_svec_B'):
            bad = deepcopy(pkg)
            bad[field][0] = np.nan
            self.assertRaises(ValueError,ea.pack,bad)
        with tempfile.TemporaryDirectory(dir='/tmp') as root:
            p = Path(root)
            (p/'model.bin').write_bytes(main)
            (p/'controls.bin').write_bytes(other)
            models = ea.load_models(p,[common.digest(main),common.digest(other)],keys,'fixture',0)
            for field in ('config','encoder_spec','input_spec'):
                bad = deepcopy(models)
                bad[ea.BASE][field]['extra'] = 1
                self.assertRaises(ValueError,ea.check_models,bad,'fixture',0)
            keys = tuple(sorted((*keys,ea.ALIASES['ctrl_edge_aff_only_k0'])))
            with patch.object(ea,'smooth',wraps=ea.smooth) as smooth:
                arrays,diag = ea.infer(models,graphs(),keys)
                calls = [c.args for c in smooth.call_args_list]
                self.assertTrue(any(a[0] is b[0] and not np.array_equal(a[1],b[1])
                                    for a in calls for b in calls))
            self.assertEqual(len(diag['geometries']),len({ea.embedding_key(k) for k in keys if k[4]!='none'}))

    def test_exact_and_gate(self):
        self.assertEqual(dg.wins2([1,0,1,0],np.array([1,1,2,0])),7)
        self.assertRaises(ValueError,dg.wins2,[1],np.array([1.]))
        v = [r['verdict'] for r in ea.PLAN['phase1_release_gate']['decision_table']]
        x = dict.fromkeys(ea.ALIASES,(Q(1,2),)*3)
        passing = Q(5025,10000),Q(5020,10000),Q(4950,10000)
        self.assertEqual(dec.gate(x,True),v[4])
        x['V5_default'] = passing
        self.assertEqual(dec.gate(x,True),v[1])
        self.assertEqual(dec.gate(x,False),v[0])
        x['ctrl_aff_iso_k0'] = passing
        self.assertEqual(dec.gate(x,True),v[4])
        x['ctrl_mod_deg_k0'] = passing
        self.assertEqual(dec.gate(x,True),v[3])
        x['ctrl_edge_cls_only_k0'] = passing
        self.assertEqual(dec.gate(x,True),v[2])

    def test_nested_moments(self):
        # Enumerate all paired signs for a two-coordinate, one-live-hop witness.
        from itertools import product
        x, y = np.array([[1.,2.],[3.,-1.]])
        estimates = []
        for signs in product((-1.,1.),repeat=4):
            u = np.stack([x,y]) @ np.reshape(signs,(2,2))
            hops = [u,u*0,u*0,u*0]
            estimates.append([np.prod(ft.sketch(hops,q),axis=0).sum() for q in (1,2)])
        var = ((x@x)*(y@y)+(x@y)**2-2*np.sum(x*x*y*y))/16
        np.testing.assert_allclose(np.mean(estimates,axis=0),x@y/4)
        np.testing.assert_allclose(np.cov(estimates,rowvar=False,bias=True),[[var,var/2],[var/2,var/2]])
        self.assertAlmostEqual(np.var(np.diff(estimates,axis=1)),var/2)

    def test_mask_and_penalty(self):
        rng = np.random.default_rng(9)
        A = np.ones((6,6))-np.eye(6)
        c = ft.svec(np.stack([ft.interaction(A,rng.normal(size=(6,64)),'mod_sum_diag')
                              for _ in range(10)]))
        x = rng.normal(size=(10,5))
        a = ft.alpha(x,c,1.)
        self.assertAlmostEqual(ft.variance(a*c),(1+ft.variance(x)/4)*ft.variance(c)/(1+ft.variance(c)))
        X = np.hstack((x,a*c))
        w,b,_ = lr.fit(X,np.arange(10)%2,2.)
        B = ft.unpack(a*w[5:])
        M = ea.operators(B,0)[0]['M']
        R = ft.unpack(ea.bridge(c,M))
        h = np.arange(64)//16
        mask = h[:,None]!=h
        for v in (B,M,R):
            np.testing.assert_allclose(v[...,mask],0.,atol=1e-10)
        np.testing.assert_allclose(X@w+b,x@w[:5]+c@ft.svec(B)+b)
        self.assertAlmostEqual(w[5:]@w[5:],np.sum(B*B)/a**2)

    def test_zero_bridge_and_haar(self):
        rng = np.random.default_rng(6)
        B = ft.sym(rng.normal(size=(32,32)))
        ops,_ = ea.operators(B,3)
        g = np.random.Generator(np.random.PCG64(3*10007+7331+13*32)).standard_normal((32,32))
        q,r = np.linalg.qr(g)
        q *= np.where(np.diag(r)>=0,1.,-1.)[None,:]
        np.testing.assert_allclose(q.T@q,np.eye(32),atol=1e-13)
        np.testing.assert_allclose(ops['rot'],ft.sym(q@ops['M']@q.T))
        r = ea.bridge(ft.svec(B)[None,:],ops['M'])
        bounded = r/np.sqrt(1+np.sum(r*r))
        self.assertLess(np.sum(bounded**2)/(4+np.sum(bounded**2)),.2)
        np.testing.assert_allclose(ft.unit(r*0),0)
        base = ft.unit(rng.normal(size=(6,4,512))).reshape(6,-1)
        z = ft.unit(np.hstack((base,np.zeros((6,32)))))
        np.testing.assert_allclose(z@z.T,ft.unit(base)@ft.unit(base).T)

    def test_gate_boundaries(self):
        fixed = (Q(1,2),)*3
        passing = (Q(5025,10000),Q(5020,10000),Q(4950,10000))
        for i in range(3):
            x = dict.fromkeys(ea.ALIASES,fixed)
            x['V5_default'] = tuple(v-Q(int(i==j),100000) for j,v in enumerate(passing))
            self.assertEqual(dec.gate(x,True),'HOLD_DEV_STOP')
        for name in ea.PLAN['phase1_release_gate']['decision_table'][1]['strict_acc_greater_than']:
            x = dict.fromkeys(ea.ALIASES,fixed)
            x['V5_default'] = passing
            x[name] = (passing[0],*fixed[1:])
            self.assertEqual(dec.gate(x,True),'HOLD_DEV_STOP')
        x = dict.fromkeys(ea.ALIASES,fixed)
        x['ctrl_mod_deg_k0'] = x['ctrl_raw_deg_k0'] = passing
        self.assertEqual(dec.gate(x,True),'HOLD_DEV_STOP')

    def test_source_fixed_target_bandwidth(self):
        gs = graphs()
        spec = prep.fit(gs)
        x,c,enc,_,_ = ft.encode(gs,spec,1,[ea.MAIN[:2]])
        # Adding target-only nodes can change t but never source vocabulary, p or Z.
        target = gs+[Graph(50,2,np.array([[0],[1]]),np.array([[500],[501]]))]
        xt,ct,_,r,_ = ft.encode(target,spec,1,[ea.MAIN[:2]],enc)
        np.testing.assert_allclose(x,xt[:-1],atol=1e-12)
        np.testing.assert_allclose(c[ea.MAIN[:2]],ct[ea.MAIN[:2]][:-1],atol=1e-12)
        self.assertNotIn(500,spec['vocab_tokens'][0])
        np.testing.assert_allclose(np.linalg.norm(r.reshape(-1,512),axis=1),1.)

    def test_primal_rss(self):
        code = """
import common, resource
import numpy as np
from src.logreg_solver import primal
n,p = 10282,6376
X = np.random.default_rng(0).standard_normal((n,p))
a = np.full(n,.5)
B = a[:,None]*X
dw,db = primal(B,a,np.ones(p),1.,1.)
assert np.isfinite(dw).all() and np.isfinite(db)
print('Primal RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
"""
        subprocess.run([sys.executable,'-B','-c',code],cwd=EXP/'scripts',check=True)


class Pipeline(unittest.TestCase):
    def test_full(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            hashes = []
            for i in range(2):
                root = Path(tmp)/str(i)
                args = ['--out',str(root),'--synthetic','--cpu-fixture','--workers','8',
                        '--run-id','qa','--phase','1']
                subprocess.run([sys.executable,'-B',str(EXP/'scripts/run_experiment.py'),
                                '--stage','all',*args],check=True)
                frozen = root/common.FREEZE
                self.assertEqual(frozen.stat().st_mode & 0o777,0o444)
                joint = common.read(frozen)
                self.assertEqual(joint['counts'],dec.BUDGET[1])
                self.assertEqual((len(joint['keys']),len(joint['tracks'])),(1528,802))
                summary = common.read(root/'summary.json')
                self.assertTrue(summary['rescored'])
                self.assertEqual(summary['decision']['status'],'INVALID_RUN_BLOCKED')
                self.assertIn(tuple(summary['decision']['V5_DevBest_Eligible1526']),ea.ELIGIBLE_KEYS)
                report = (root/'report.md').read_text()
                for token in ('DiD k0','DiD zero','sym_1.0 minus rw_1.0','USBD','envelope','R p95'):
                    self.assertIn(token,report)
                folder = root/'Synthetic0_node'
                for role,path in [('preparer',folder/'inputs'),('blind_adapter',folder/'blind_0_1_0'),
                                  ('source_provider',folder/'source_0_0'),('independent_scorer',root/'score'),
                                  ('coordinator',None)]:
                    audit = (common.read(path/'receipt.json') if path else joint)['audit']
                    self.assertEqual(audit['role'],role)
                    self.assertTrue(audit['denied'])
                self.assertEqual(len(common.read(folder/'source_0_0/receipt.json')['logs']),76)
                self.assertEqual(len(common.read(folder/'blind_0_1_0/diagnostics.json')['geometries']),157)
                pins = tuple(common.sha(p) for p in (frozen,root/'score/report.json',root/'rescore/report.json'))
                print('Run',i,pins,flush=True)
                hashes.append(pins)
                self.assertEqual(pins[1],pins[2])
                pred = folder/'blind_0_1_0/pred.npz'
                label = folder/'inputs/labels/1.npz'
                with np.load(label) as data:
                    ids,y = data['ids'],data['y']
                before = common.sha(pred)
                original = label.read_bytes()
                np.savez(label,ids=ids,y=1-y)
                # Re-run a fresh confined adapter with the perturbed target labels on disk.
                task = pred.parent
                saved = root/'original_blind'
                task.rename(saved)
                task.mkdir()
                row = common.read(saved/'receipt.json')
                code = """
from adapt_target import predict
from pathlib import Path
import sys
predict(Path(sys.argv[1]),0,1,0,sys.argv[2:4],sys.argv[4],__import__('common').roster(1),None)
"""
                subprocess.run([sys.executable,'-B','-c',code,str(folder),row['model'],
                                row['controls'],row['shard']],cwd=EXP/'scripts',check=True)
                self.assertEqual(before,common.sha(pred))
                self.assertEqual(common.sha(saved/'diagnostics.json'),common.sha(task/'diagnostics.json'))
                task.rename(root/'perturbed_blind')
                saved.rename(task)
                label.write_bytes(original)
                with pred.open('r+b') as f:
                    byte = f.read(1)
                    f.seek(0)
                    f.write(bytes([byte[0]^1]))
                replay = subprocess.run([sys.executable,'-B',str(EXP/'scripts/freeze_and_score.py'),
                    'freeze',*args,'--joint-pin',pins[0],'--run-pin',joint['run_pin']],capture_output=True)
                self.assertNotEqual(replay.returncode,0)
                self.assertIn(b'SHA-256 mismatch for pred.npz',replay.stderr)
            self.assertEqual(*hashes)


if __name__ == '__main__':
    unittest.main(verbosity=2)
