import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scipy.special import expit
from scipy.optimize import brentq
from scipy.linalg import null_space
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from common import MAIN, VARIANTS, run, read, sha
from sfgda.graphs import Graph
from src.preprocessing import fit, encode
from src.model import GIN, pack, pooled_ttbn, potential
from src.swaps import attempts, shortcut, swapped, design
from src.source_trainer import load_bundle, manifest, provider, select_rho, observe
from src.metric_solver import rotate, solve, svec, geometry, project, traceless, contract, ProjectionLimit, svec_inv
from src.ig_st import weights


def cycles(count, seed, repeat):
    rng = np.random.default_rng(seed)
    graphs = []
    for i in range(count):
        n = int(rng.integers(10,29))
        tokens = np.repeat(rng.integers(6,size=n),repeat)[:n,None]
        edges = np.stack([np.arange(n),np.roll(np.arange(n),1)])
        graphs.append(Graph(i,n,edges,tokens))
    return graphs


def reference_basis(A,identity):
    """Compute the retained space directly from D, independently of Gram eigh."""
    _,singular,vt = np.linalg.svd(A,full_matrices=False)
    retained = vt[singular>np.sqrt(.001)*singular[0]].T
    normal = identity@retained
    if np.linalg.norm(normal)>1e-14*np.linalg.norm(identity):
        return retained@null_space(normal[None])
    return retained


def reference_projection(M, gradient, basis):
    """Matrix-space Dykstra with an independent dual initialization."""
    d = len(M)
    I = np.eye(d)

    def affine(Y):
        return I*(Y.trace()/d)+svec_inv(basis@(basis.T@svec(Y)))

    def spectral(Y):
        vals,V = np.linalg.eigh(Y)
        return (V*np.clip(vals,.1,10.))@V.T

    def deployed(Y):
        alpha = Y.trace()/d
        vals,V = np.linalg.eigh(Y-alpha*I)
        offset = brentq(lambda a: np.clip(vals+a,.1,10.).sum()-d,
                        .1-vals.max(),10.-vals.min(),xtol=1e-14)
        return (V*(np.clip(vals+offset,.1,10.)+alpha-1))@V.T

    # Fit a starting dual coefficient using the solution's active eigenvector.
    # Initial primal plus corrections must equal the input throughout.
    Y = affine(M-svec_inv(gradient))
    corrections = np.zeros((3,d,d))
    eig,V = np.linalg.eigh(M)
    if eig[0]<=.1+1e-10:
        normal = np.outer(V[:,0],V[:,0])
        direction = affine(normal)
        scale = max(0.,((M-Y)*direction).sum()/(direction**2).sum())
        corrections[1] = -scale*normal
        Y -= corrections[1]
    for _ in range(20000):
        movement = 0.
        for i,op in enumerate((affine,spectral,deployed)):
            argument = Y+corrections[i]
            new = op(argument)
            corrections[i] = argument-new
            movement = max(movement,np.linalg.norm(new-Y))
            Y = new
        if movement<2e-12:
            return svec(Y)
    raise AssertionError('reference Dykstra failed')


class TestBoundaryReplay(unittest.TestCase):
    def checked_solve(self,D):
        M,delta,alpha0 = solve(D)
        identity = np.eye(len(M))
        _,_,U,P,_ = geometry(D)
        self.assertLess(abs(delta.trace()),1e-6)
        self.assertLess(np.linalg.norm(svec(delta)-P@svec(delta)),1e-6)
        for matrix in (M,identity+delta):
            eig = np.linalg.eigvalsh(matrix)
            self.assertGreaterEqual(eig.min(),.1-1e-8)
            self.assertLessEqual(eig.max(),10+1e-8)
        x,e = svec(M),svec(identity)
        A = D.reshape(-1,len(x))
        # At steep scales the rounded dense diagonal loses significant
        # digits in M11-M22. Evaluate the delivered decomposition directly.
        alpha = M.trace()/len(M)
        np.testing.assert_allclose(M,alpha*identity+delta,atol=1e-14,rtol=0)
        logits = alpha*(A@e)+A@svec(delta)
        gradient = .01*(x-e)-A.T@expit(-logits)/len(A)
        projected = reference_projection(M,gradient,reference_basis(A,e))
        self.assertLessEqual(np.linalg.norm(x-projected),1e-8)
        return M,delta,alpha0

    def test_discarded_trace_direction(self):
        self.check_discarded_trace(1.)

    def test_scaled_discarded_trace_direction(self):
        self.check_discarded_trace(16.)

    def check_discarded_trace(self,scale):
        for d in (4,8):
            with self.subTest(d=d,scale=scale):
                E = [np.diag(row) for row in np.eye(d)]
                rows = svec(np.array([scale*(E[0]-E[1]),E[1]-E[2],E[3]/32,0*E[0]]))
                D = np.repeat(rows[:,None],64,axis=1)
                e = svec(np.eye(d))
                B = traceless(geometry(D)[2],e)
                self.assertEqual(B.shape[1],2)
                np.testing.assert_allclose(B.T@B,np.eye(2),atol=1e-14)
                np.testing.assert_allclose(e@B,0.,atol=1e-14)
                self.checked_solve(D)

    def test_large_outward_gradient(self):
        I = np.eye(8)
        D = svec(np.array([np.diag(row) for row in I[:3]]))
        D *= np.array([-1e6,-1e6,-125000.])[:,None]
        M,delta,_ = solve(D)
        np.testing.assert_allclose(M,.1*I,atol=1e-12,rtol=0)
        np.testing.assert_allclose(delta,0.,atol=1e-12,rtol=0)
        # Independent KKT certificate: redistribute the ridge gradient on
        # the last five diagonals to the first three without changing its
        # trace or its action on any retained traceless direction.
        e,x = svec(I),svec(M)
        B = reference_basis(D,e)
        g = .01*(x-e)-D.T@expit(-(D@x))/len(D)
        diagonal = np.diag(svec_inv(g)).copy()
        diagonal[:3] += diagonal[3:].sum()/3
        diagonal[3:] = 0.
        self.assertTrue(np.all(diagonal>=0))
        error = g-svec(np.diag(diagonal))
        residual = np.linalg.norm(np.column_stack((e/np.sqrt(8),B)).T@error)
        self.assertLessEqual(residual,1e-8)

    def test_stationarity_probe_retry(self):
        D = -svec(np.eye(4))[None]*100.
        probes = []
        def fail_first(x,e,B,low,high,probe=None):
            if probe is not None:
                probes.append(probe)
                if len(probes)==1:
                    raise ProjectionLimit(x)
            return project(x,e,B,low,high,probe)
        with patch('src.metric_solver.project',side_effect=fail_first):
            M,_,_ = solve(D)
        self.assertEqual(probes[1],probes[0]/2)
        np.testing.assert_allclose(M,.1*np.eye(4),atol=1e-12,rtol=0)

    def test_large_traceless_rows(self):
        for d in (4,8):
            direction = np.diag([1.,-1.]+[0.]*(d-2))
            for scale in (100.,1000.,23500.,1e5,1e6):
                with self.subTest(d=d,scale=scale):
                    D = np.outer([scale,-scale/2],svec(direction))
                    M,delta,_ = self.checked_solve(D)
                    # The two-row problem reduces to one scalar root.
                    root = brentq(lambda t: .01*t-scale*(expit(-2*scale*t)
                                  -.5*expit(scale*t))/2,0.,1.,xtol=1e-24)
                    np.testing.assert_allclose(delta,root*direction,atol=1e-13,rtol=0)
                    np.testing.assert_allclose(M,np.eye(d)+root*direction,atol=1e-13,rtol=0)
                    repeated = np.repeat(D[:,None],64,axis=1)
                    np.testing.assert_allclose(solve(repeated)[0],M,atol=1e-12,rtol=0.)

    def test_nearly_degenerate_projection(self):
        E = [np.diag(row) for row in np.eye(4)]
        H = np.zeros((4,4))
        H[0,1] = H[1,0] = 1.
        q = -2.**-41
        F,G = E[0]+q*H,E[1]+3*q*H
        rows = np.array([-5000*F,5000*G,5000*E[2],5000*E[3],-.08959859609603882*G])
        self.checked_solve(np.repeat(svec(rows)[:,None],64,axis=1))

    def test_tiny_nonzero_trace(self):
        row = np.zeros((4,4))
        row[0,0] = 2.**-42
        row[0,1] = row[1,0] = .5
        D = svec(row)[None]
        self.assertEqual(traceless(geometry(D)[2],svec(np.eye(4))).shape,(10,0))
        _,delta,_ = self.checked_solve(D)
        np.testing.assert_array_equal(delta,np.zeros_like(row))

    def test_nearly_rotated_active_eigenvector(self):
        # Three synthetic directions in a 2x2 block, weakly coupled to axis 3.
        # The unit-step half-space candidate passes spectral feasibility to
        # 1e-9 but its normal has rotated, giving a false stationarity failure.
        rng = np.random.default_rng(5)
        rows = np.zeros((3,10))
        rows[:,[0,4,1]] = rng.normal(size=(3,3))*.08
        rows[:,2] = rng.normal(size=3)*.003
        D = np.tile(rows,(1,64,1))
        M,delta,_ = self.checked_solve(D)
        self.assertAlmostEqual(np.linalg.eigvalsh(M)[0],.1,places=8)
        self.assertGreater(np.linalg.norm(delta),.1)

    def test_active_traceless_boundary_d8(self):
        graphs = [(torch.zeros(4,1),((0,1),(2,3)))]*2
        z = torch.zeros(8,8)
        z[0,0],z[1,0],z[4,1],z[5,1] = 20,-30,10,20
        B,valid = design(graphs,z,random.Random(0),64)
        self.assertTrue(valid.all())
        D = svec(B.double().numpy())
        expected = np.zeros((2,64,36))
        expected[0,:,0],expected[1,:,8] = -600.,200.
        np.testing.assert_array_equal(D,expected)
        U = geometry(D)[2]
        self.assertEqual(traceless(U,svec(np.eye(8))).shape[1],1)
        for scale in (1.,.1,10.):
            with self.subTest(scale=scale):
                M,delta,_ = self.checked_solve(scale*D)
                np.testing.assert_allclose(M.diagonal(),[.1,1.54]+[.82]*6,atol=1e-5)
                self.assertGreater(np.linalg.norm(delta),1.)

    def test_extreme_d8_boundaries(self):
        e = svec(np.eye(8))
        direction = np.zeros_like(e)
        direction[1] = 1.
        for sign,bound in [(-1.,.1),(1.,10.)]:
            # Tiny ridge lets the scalar optimum reach the upper box as well.
            A = np.stack([sign*.1*e/8+v*direction for v in (6000.,-2000.)])
            grad = -A.T@expit(-A@(bound*e))/len(A)
            self.assertGreater(np.linalg.norm(grad),500.)
            M,delta,alpha0 = solve(A,ridge=1e-6)
            self.assertAlmostEqual(alpha0,bound)
            self.assertAlmostEqual(M.trace()/8,bound)
            self.assertLess(abs(delta.trace()),1e-9)
            self.assertLess(np.linalg.norm((np.eye(len(e))-geometry(A)[3])@svec(delta)),1e-9)
            for matrix in (M,np.eye(8)+delta):
                self.assertGreaterEqual(np.linalg.eigvalsh(matrix).min(),.1-1e-9)
                self.assertLessEqual(np.linalg.eigvalsh(matrix).max(),10.+1e-9)

    def test_projection_retry_and_contraction_feasibility(self):
        e = svec(np.eye(8))
        basis = np.eye(len(e))[:,1:2]
        for alpha in (.1,10.):
            x = contract(alpha*e+1000*basis[:,0],e,basis,.1,10.)
            delta = x-e*(x@e/8)
            self.assertLess(abs(delta@e),1e-9)
            self.assertLess(np.linalg.norm(delta-basis@(basis.T@delta)),1e-9)
            for matrix in (svec_inv(x),np.eye(8)+svec_inv(delta)):
                self.assertGreaterEqual(np.linalg.eigvalsh(matrix).min(),.1)
                self.assertLessEqual(np.linalg.eigvalsh(matrix).max(),10.)
        D = np.stack([e,basis[:,0]])
        attempts = []
        def slow(x,*args):
            attempts.append(x.copy())
            if len(attempts)<=2:
                raise ProjectionLimit(x)
            return project(x,*args)
        with patch('src.metric_solver.project',side_effect=slow):
            self.checked_solve(D)
        self.assertAlmostEqual(attempts[0][1]/attempts[1][1],2.)

    def test_source_cycles_d4(self):
        graphs = cycles(36,0,3)
        labels = np.array([int(0 in g.node_labels) for g in graphs])
        with patch('src.metric_solver.solve',side_effect=self.checked_solve) as replay:
            provider(graphs,labels,dict(seed=0,d=4,kind='joint'))
        self.assertEqual(replay.call_count,9)
        self.assertEqual(replay.call_args.args[0].shape,(4,64,10))

    def test_target_cycles_d8(self):
        graphs = cycles(96,0,3)
        labels = np.array([int(0 in g.node_labels) for g in graphs])
        bundle,_ = provider(graphs,labels,dict(seed=0,d=8,kind='joint'))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'source.pt'
            torch.save(bundle,path)
            model,b = load_bundle(path,sha(path))
            with patch('src.metric_solver.solve',side_effect=self.checked_solve) as replay:
                observe(model,cycles(96,1,1),b['input_spec'],0,b['rho_hat'])
        self.assertEqual(replay.call_count,3)
        self.assertEqual(replay.call_args.args[0].shape,(32,64,36))


def fixture(root):
    fields = {k:[] for k in ('node_labels','graph_indicator','graph_labels','A')}
    for i in range(18):
        fields['graph_indicator'].extend([str(i+1)]*6)
        fields['graph_labels'].append(str(i%2))
        fields['node_labels'].extend(str(j%3) for j in range(6))
        fields['A'].extend(f'{6*i+j+1},{6*i+(j+1)%6+1}' for j in range(6))
    for k,v in fields.items():
        (root/f'Synthetic_{k}.txt').write_text('\n'.join(v)+'\n')
    for i in range(2):
        np.save(root/f'{i}.npy',np.arange(i*9,i*9+9))


class TestPipeline(unittest.TestCase):
    def test_numeric_gate(self):
        from freeze_and_score import phase1_gate_report
        def metrics(acc):
            return dict(overall=dict(accuracy=acc,balanced_accuracy=acc,positive_rate=.5))
        tables = {k:{'4_'+v:metrics(.65 if v==MAIN else .64) for v in VARIANTS}
                  for k in ('node','edge')}
        self.assertTrue(phase1_gate_report(tables)['passed'])
        tables['node']['4_ctrl_conf_gate_im'] = metrics(.66)
        self.assertFalse(phase1_gate_report(tables)['passed'])

    def test_parallel_shift_queues(self):
        from threading import Barrier
        from types import SimpleNamespace
        from run_experiment import freeze_shifts
        barrier = Barrier(2,timeout=5)
        def execute(a,root,reg,shift,approval,gpu):
            barrier.wait()
            return gpu,a.workers
        with tempfile.TemporaryDirectory() as td, patch('run_experiment.execute',execute):
            a = SimpleNamespace(out=Path(td),gpu_indices=[0,1],workers=12)
            pins = freeze_shifts(a,[dict(dataset='Synthetic',shifts=['node','edge'])],None)
            self.assertEqual(pins,{'Synthetic_node':(0,12),'Synthetic_edge':(1,12)})
            a.gpu_indices = [1]
            barrier = Barrier(1)
            self.assertEqual(set(freeze_shifts(a,[dict(dataset='Synthetic',
                             shifts=['node','edge'])],None).values()),{(1,12)})

    def test_approval(self):
        from run_experiment import authorize
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'approval.json'
            path.write_text('{}')
            with self.assertRaises(PermissionError):
                authorize(SimpleNamespace(approval_file=path))

    def test_strict_approval_types(self):
        import json
        import run_experiment as runner
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path,prior = root/'approval.json',root/'prior.json'
            args = SimpleNamespace(approval_file=path,run_id='test',phase='phase2',
                                   gpu_index=1,gpu_indices=[1],out=root/'out')
            record = dict(id='test',phase='phase2',review='PASS',user_authorized=True,
                          controller_approved=True,primary_method=MAIN,snapshot={},
                          output=str(args.out),actions=['prepare_shards','train_source',
                          'adapt_target','freeze_and_score'],test_evidence='fixture',
                          reviewer='reviewer',author='author',controller='controller',
                          raw={'fixture':'pin'},phase1_gate='PASS',phase1_summary=str(prior))

            def check(rescored=True,**devices):
                prior.write_text(json.dumps(dict(phase='phase1',rescored=rescored,
                                                phase1_gate_report=dict(passed=True))))
                path.write_text(json.dumps(dict(record,phase1_sha256=sha(prior),**devices)))
                path.chmod(0o444)
                try:
                    with patch.object(runner.os,'geteuid',return_value=path.stat().st_uid+1), \
                         patch.object(runner.os,'access',return_value=False), \
                         patch.object(runner,'snapshot',return_value={}):
                        self.assertEqual(runner.authorize(args),sha(path))
                finally:
                    path.chmod(0o600)

            check(gpu_index=1)
            for bad in (True,1.0):
                with self.assertRaises(PermissionError):
                    check(gpu_index=bad)
                with self.assertRaises(PermissionError):
                    check(gpu_index=1,gpu_indices=[bad])
            args.gpu_index,args.gpu_indices = 0,[0,1]
            check(gpu_indices=[0,1])
            with self.assertRaises(PermissionError):
                check(gpu_indices=[False,True])
            with self.assertRaises(PermissionError):
                check(rescored='false',gpu_indices=[0,1])

    def test_omitted_gpu_flags_reject_dual_approval(self):
        import run_experiment as runner
        from common import save
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path,out = root/'approval.json',root/'out'
            save(path,dict(id='test',phase='phase1',review='PASS',user_authorized=True,
                           controller_approved=True,primary_method=MAIN,snapshot={},
                           output=str(out),gpu_indices=[0,1],test_evidence='fixture',
                           reviewer='reviewer',author='author',controller='controller',
                           raw={'fixture':'pin'},actions=['prepare_shards','train_source',
                           'adapt_target','freeze_and_score']))
            path.chmod(0o444)
            argv = ['run_experiment.py',td,'phase1','test',str(out),'--approval-file',str(path)]
            with patch.object(sys,'argv',argv), patch.object(runner,'snapshot',return_value={}), \
                 patch.object(runner.os,'geteuid',return_value=path.stat().st_uid+1), \
                 patch.object(runner.os,'access',return_value=False), \
                 patch.object(runner,'freeze_shifts',side_effect=AssertionError('started run')):
                with self.assertRaisesRegex(PermissionError,'device mismatch'):
                    runner.main()
            self.assertFalse(out.exists())

    def test_confirm_release(self):
        import itertools
        from common import PLAN, save, unit
        from freeze_and_score import score, verify_release
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)
            pins = {}
            for dataset,shift in itertools.product(('NCI1','PROTEINS'),('node','edge')):
                name = f'{dataset}_{shift}'
                folder = parent/name
                folder.mkdir()
                plan = dict(id='test_'+name,dataset=dataset,shift=shift,approval='a'*64)
                rows = [dict(unit=unit(plan['id'],s,t,seed,d,v))
                        for s,t in itertools.permutations(range(4),2)
                        for seed in PLAN['seeds'] for d in (4,8)
                        for v in (VARIANTS if d==4 else [MAIN])]
                save(folder/'grid.json',plan)
                save(folder/'BLIND FREEZE.json',dict(status='BLIND FREEZE',plan=plan,rows=rows))
                pins[name] = [sha(folder/'grid.json'),sha(folder/'BLIND FREEZE.json')]
            root = parent/'NCI1_node'
            cfg = read(root/'grid.json')
            pin = pins[root.name][1]
            with self.assertRaisesRegex(PermissionError,'joint Confirm'):
                score(root,pin,parent/'output')
            joint = parent/'BLIND FREEZE.json'
            save(joint,dict(status='BLIND FREEZE',approval=cfg['approval'],pins=pins))
            digest = sha(joint)
            verify_release(root,cfg,pin,joint,digest)
            (parent/'PROTEINS_edge'/'BLIND FREEZE.json').write_text('{}')
            with self.assertRaisesRegex(PermissionError,'digest'):
                score(root,pin,parent/'output',joint,digest)
            verify_release(root,dict(dataset='Mutagenicity'),pin,None,None)

    def test_landlock(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fixture(root)
            out = root/'out'
            run('run_experiment',root,'synthetic','fixture',out,'--workers',2,
                '--synthetic-parts',root/'0.npy',root/'1.npy')
            self.assertEqual(sha(out/'score_gate.json'),sha(out/'rescore_gate.json'))
            report = read(out/'summary.json')
            self.assertTrue(report['rescored'])
            self.assertFalse(report['phase1_gate_report']['passed'])
            for shift in ('node','edge'):
                folder = out/('Synthetic_'+shift)
                frozen = read(folder/'BLIND FREEZE.json')
                self.assertEqual(len(frozen['rows']),len(VARIANTS)+1)
                self.assertEqual(sha(folder/'score/report.json'),sha(folder/'rescore/report.json'))
                self.assertEqual(set(read(folder/'summary.json')['hypotheses']),{'H1','H2','H3'})


def graph(i=0):
    return Graph(i,6,np.array([[0,1,2,3,4,1,1],[1,2,3,4,5,1,0]]),
                 (np.arange(6)[:,None]+i)%3)


class TestGeometry(unittest.TestCase):
    def test_swap(self):
        g = graph()
        spec = fit([g])
        x,edges = encode(g,spec)
        self.assertEqual(len(edges),5)
        z = torch.arange(24,dtype=torch.float64).reshape(6,4)**2
        def phi(e):
            return potential(z,torch.tensor(e).T)
        trials = list(attempts(edges,64,random.Random(0)))
        self.assertEqual(len(trials),64)
        self.assertIn(None,trials)
        self.assertTrue(any(trials))
        for t in filter(None,trials):
            new = swapped(set(edges),t)
            other = Graph(1,6,np.array(new).T,g.node_labels)
            self.assertTrue(torch.equal(x,encode(other,spec)[0]))
            self.assertTrue(torch.equal(shortcut(z,t),phi(edges)-phi(new)))
        self.assertEqual(list(attempts([],8,random.Random(1))),[None]*8)
        unseen = Graph(1,6,g.edge_index,g.node_labels+10)
        self.assertTrue((encode(unseen,spec)[0][:,3]==1).all())

    def test_nullspace_and_boxes(self):
        wrong = np.diag([2.,1.])*2/3
        self.assertNotEqual(wrong[1,1],1.)
        _,delta,_ = solve(np.array([[1.,0,0]]))
        np.testing.assert_array_equal(delta,np.zeros((2,2)))
        for scale in (-1.,.3):
            D = np.array([[1.,0,0],[0,0,scale]])
            M,delta,_ = solve(D)
            self.assertGreater(np.linalg.norm(delta),.1)
            self.assertLess(np.linalg.norm((np.eye(3)-geometry(D)[3])@svec(delta)),1e-6)
            bar = np.eye(2)+delta
            self.assertEqual(bar.trace(),2.)
            for matrix in (M,bar):
                eig = np.linalg.eigvalsh(matrix)
                self.assertGreaterEqual(eig.min(),.1-1e-8)
                self.assertLessEqual(eig.max(),10+1e-8)

    def test_scalar_gate(self):
        D = np.tile([1.,0,1.],(12,8,1))
        bar,pred,raw,r,w,records = rotate(D,np.ones((12,8)),np.ones((12,2,3)),0,.6)
        self.assertFalse(any(f['passed'] for f in records))
        self.assertTrue((raw[:,0,0]>1).all())
        np.testing.assert_array_equal(pred,np.tile(np.eye(2),(12,1,1)))
        np.testing.assert_array_equal(r,np.zeros(12))

    def test_anisotropy(self):
        D = np.tile([[1.,0,0],[0,0,-1.]],(12,4,1))
        R = np.zeros((12,2,3))
        R[:,1,1] = 1.
        bar,pred,raw,r,w,records = rotate(D,np.ones((12,8)),R,0,.6)
        self.assertTrue(all(f['passed'] for f in records))
        np.testing.assert_allclose(pred.trace(axis1=1,axis2=2),2.)
        np.testing.assert_allclose(r,1.)
        np.testing.assert_allclose(w,0.)

    def test_gates(self):
        m = np.array([-1.,1.,0.,1.])
        for r in [np.zeros(4),np.arange(4)/3]:
            def gate(name):
                return weights(name,r,m,np.ones(4),2)
            u = gate(MAIN)
            self.assertTrue(((u>=.2*np.exp(-2))&(u<=1)).all())
            for v in ('ctrl_random_gate_im','ctrl_reverse_gate_im'):
                np.testing.assert_array_equal(np.sort(u),np.sort(gate(v)))
            np.testing.assert_array_equal(gate('ctrl_reverse_gate_im')[u.argsort(kind='stable')],
                                          np.sort(u)[::-1])

    def test_ttbn(self):
        graphs = [graph(i) for i in range(5)]
        spec = fit(graphs)
        data = [encode(g,spec) for g in graphs]
        model = GIN(spec['input_dim'])
        before = [p.detach().clone() for p in model.parameters()]
        def replay(order,hidden_labels):
            return pooled_ttbn(model,pack([data[i] for i in order]))[0]
        first = replay(range(5),np.zeros(5))
        stats = [t.clone() for t in model.buffers()]
        second = replay(reversed(range(5)),np.ones(5))
        torch.testing.assert_close(first,second.flip(0))
        for t,u in zip(stats,model.buffers()):
            torch.testing.assert_close(t,u)
        self.assertFalse(model.training)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,model.parameters())))

    def test_permutation(self):
        g = graph()
        p = np.array([3,2,5,4,0,1])
        other = Graph(9,6,p[g.edge_index],g.node_labels[np.argsort(p)])
        spec = fit([g])
        model = GIN(spec['input_dim']).eval()
        self.assertEqual(len(model.layers),3)
        a,b,z = model(pack([encode(g,spec)]))
        c,d,w = model(pack([encode(other,spec)]))
        for x,y in [(a,c),(b,d),(z,w[p])]:
            torch.testing.assert_close(x,y)

    def test_pure_confidence(self):
        margin = np.array([-1000.,0.,1000.])
        gate = weights('ctrl_conf_gate_im',np.zeros(3),margin,margin,0)
        np.testing.assert_array_equal(gate,[1.,0.,1.])

    def test_breakpoints(self):
        m = np.array([[0.,-1.],[0.,1.]])
        # A gain possible only at an interior tie is outside the midpoint grid.
        self.assertEqual(select_rho(m,-2*m,[1,1])[0],0.)
        rho,curve = select_rho(m,-2*m,[1,0])
        self.assertEqual(curve['grid'],[0.,.25,.75,1.])
        self.assertEqual(rho,.75)
        def replay(r):
            logits = m+r*(-2*m)
            return np.mean((logits[:,1]>=logits[:,0])==[1,0])
        self.assertGreater(replay(rho)-replay(0.),0.)
        self.assertEqual(curve['net_correction'],[replay(r)-replay(0.) for r in curve['grid']])
        self.assertEqual(select_rho(m,-2*m,[0,1])[0],0.)

    def test_delivery(self):
        cfg = dict(seed=0,d=4,kind='joint')
        bundle,_ = provider([graph(i) for i in range(9)],np.arange(9)%2,cfg,epochs=1)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'bundle.pt'
            torch.save(bundle,path)
            load_bundle(path,sha(path))
            with self.assertRaises(ValueError):
                load_bundle(path,'0'*64)
            state = bundle['model_state_dict']
            key = next(iter(state))
            for invalid in [dict(state,hidden=torch.ones(3)),
                            {k:v for k,v in state.items() if k!=key},
                            {**state,key:state[key].double()},
                            {**state,key:state[key].flatten()},
                            {**state,key:torch.zeros(state[key].numel()+1)[:-1].view_as(state[key])}]:
                bad = dict(bundle,model_state_dict=invalid)
                bad['sha256_manifest'] = manifest(bad)
                torch.save(bad,path)
                with self.assertRaisesRegex(ValueError,'state keys|invalid tensor'):
                    load_bundle(path,sha(path))
            for extra in [dict(rho_ce=0.),dict(cache=[]),dict(sha256_manifest='bad'),
                          dict(input_spec=dict(bundle['input_spec'],vocab_tokens=[True,1,2])),
                          dict(input_spec=dict(bundle['input_spec'],extra=1))]:
                bad = dict(bundle,**extra)
                if 'input_spec' in extra:
                    bad['sha256_manifest'] = manifest(bad)
                torch.save(bad,path)
                with self.assertRaises(ValueError):
                    load_bundle(path,sha(path))


if __name__=='__main__':
    unittest.main()
