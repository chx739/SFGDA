import itertools
from pathlib import Path
import random
import sys
import subprocess
import tempfile
import unittest

import numpy as np
from scipy.special import expit
import torch

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP),str(EXP/'scripts')]
from common import run, read, save, sha, MAIN, source_curve_path
from freeze_and_score import load_diagnostic, analyze, freeze
from src.model import batch_forward
from src.swaps import training_batch
from src.metric_solver import haar_orthogonal
from src.source_trainer import manifest, train
from unittest.mock import patch
from sfgda.graphs import Graph
from src.preprocessing import fit, encode, canonicalize, directed
from src.model import GIN, potential
from src.swaps import attempts, shortcut, design
from src.metric_solver import svec,svec_inv,geometry,rotate,solve,gate
from src.source_trainer import select_rho, provider, load_bundle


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
    run('prepare_shards',root,'Synthetic','node',root/'inputs','--synthetic-parts',
        root/'0.npy',root/'1.npy')


class Tests(unittest.TestCase):
    def test_approval_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'blocked'
            command = [sys.executable,'-B',str(EXP/'scripts/run_experiment.py'),
                       tmp,'NCI1','node','fixture',str(out)]
            denied = subprocess.run(command,capture_output=True)
            self.assertNotEqual(denied.returncode,0)
            self.assertIn(b'--approval-file',denied.stderr)
            bogus = Path(tmp)/'bogus.json'
            save(bogus,{'review':'PASS'})
            denied = subprocess.run(command+['--approval-file',str(bogus)],capture_output=True)
            self.assertNotEqual(denied.returncode,0)
            self.assertIn(b'PermissionError',denied.stderr)
            self.assertFalse(out.exists())

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            inputs = root/'inputs'
            meta = read(inputs/'roster.json')
            bundle = root/'0_0_4_joint.pt'
            run('train_source',inputs,0,0,bundle,'--fixture','--source-pin',sha(inputs/'0.json'))
            curve = source_curve_path(bundle)
            receipt = read(bundle.with_suffix('.json'))
            self.assertEqual(sha(curve),receipt['curve_sha256'])
            self.assertEqual(receipt['source_labels_sha256'],sha(inputs/'0.txt'))
            self.assertEqual(receipt['classes'],[0,1])
            source = read(curve)
            self.assertEqual(source['grid'],[i/20 for i in range(21)])
            self.assertEqual(len(source['net_correction']),21)
            _, delivery = load_bundle(bundle,sha(bundle))
            self.assertEqual(set(delivery),{'model_state_dict','config','input_spec',
                                            'rho_hat','rho_ce','sha256_manifest'})
            self.assertEqual(delivery['input_spec']['vocab_tokens'],[0,1,2])
            self.assertNotEqual(curve.parent,bundle.parent)
            for key in ('rho_hat','rho_ce'):
                self.assertEqual(source[key],delivery[key])
            variants = [MAIN,'joint_frozen_id','ig_direct_rho1','ig_source_ce_rho',
                        'ctrl_masked_edge','ctrl_random_nonedge','ctrl_random_rot_metric',
                        'unit','scalar','diagonal']
            def adapt(out):
                out.mkdir()
                run('adapt_target',bundle,sha(bundle),inputs/'1.npz',meta['domains'][1]['pin'],
                    out,'fixture',0,1,'--variants',*variants,'--use-landlock','--deny',
                    inputs/'0.npz',inputs/'1.txt',inputs/'0.txt',curve,cwd=out)
                diag = read(out/'diagnostics.json')
                self.assertIn(str(curve),diag['audit']['denied'])
                self.assertEqual(len(diag['audit']['denied']),4)
                for control in ('full','ctrl_masked_edge','ctrl_random_nonedge'):
                    counts = diag['forward_counts'][control]
                    self.assertEqual(counts['total'],9+counts['counterfactual'])
                    self.assertGreater(counts['counterfactual'],0)
                    self.assertEqual(counts['total'],sum(c['total'] for c in counts['per_graph']))
                return diag['results']
            first = adapt(root/'0_1_0_4_joint')
            hidden = inputs/'1.txt'
            original = hidden.read_bytes()
            hidden.write_bytes(b'changed')
            self.assertEqual(first,adapt(root/'repeat'))
            hidden.write_bytes(original)
            save(root/'grid.json',dict(id='fixture',pairs=[[0,1]],seeds=[0],dims=[4],
                 variants=variants,roster=sha(inputs/'roster.json')))
            for field,value in [('classes',[1,0]),('source_labels_sha256','0'*64)]:
                with patch('freeze_and_score.read',side_effect=lambda path:
                           dict(receipt,**{field:value}) if path==bundle.with_suffix('.json')
                           else read(path)):
                    with self.assertRaisesRegex(ValueError,'source receipt'):
                        freeze(root,read(root/'grid.json'))
            run('freeze_and_score',root,'--grid-pin',sha(root/'grid.json'))
            self.assertEqual(read(root/'BLIND FREEZE.json')['status'],'BLIND FREEZE')
            self.assertTrue(read(root/'summary.json')['rescored'])
            self.assertEqual((root/'score/report.json').read_bytes(),
                             (root/'rescore/report.json').read_bytes())

            self.assertEqual(read(root/'summary.json')['J_S'][bundle.stem],source)
            frozen = read(root/'BLIND FREEZE.json')
            reports = read(root/'score/report.json')
            self.assertEqual(len(reports),len(variants))
            ids = meta['domains'][1]['ids']
            for row,rep in zip(frozen['rows'],reports,strict=True):
                arrays = load_diagnostic(row,ids)
                self.assertEqual(rep['diagnostic_sha256'],row['diagnostic_sha256'])
                self.assertEqual(rep['J_T']['grid'],source['grid'])
                self.assertEqual(rep['J_T']['rho_hat'],source['rho_hat'])
                self.assertEqual(rep['J_T']['rho_ce'],source['rho_ce'])
                self.assertEqual(len(rep['J_T']['net_correction']),21)
                groups = rep['H2']['coverage_residual']
                self.assertEqual(sum(g['count'] for g in groups.values()),len(ids))
                self.assertEqual(arrays['delta_margin'].shape,(len(ids),))
            for bad in (dict(row,unit='wrong'),dict(row,diagnostic_sha256='0'*64)):
                with self.assertRaises(ValueError):
                    load_diagnostic(bad,ids)
            with self.assertRaises(ValueError):
                load_diagnostic(row,ids[::-1])

    def test_grouped_gain(self):
        data = dict(f0_margin=np.full(7,-1.), delta_margin=np.full(7,2.),
                    coverage_residual=np.arange(7.),weak_dir_factor=np.arange(7.),
                    zero_q=np.arange(7)==0)
        report = analyze(dict(rho_hat=.75,rho_ce=.25,rho=1.,diagnostic_sha256='pin'),
                         data,np.array([0,1,1,0,1,0,0]),np.ones(7))
        groups = report['H2']['coverage_residual']
        self.assertEqual(groups['zero_q']['count'],1)
        self.assertEqual(groups['low']['correction_rate'],1.)
        self.assertEqual(groups['mid']['net_correction_rate'],0.)
        self.assertEqual(groups['high']['mis_correction_rate'],1.)
        self.assertEqual(groups['high']['flip_rate'],1.)
        self.assertAlmostEqual(report['J_T']['gain_at_rho_hat'],-1/7)
        self.assertEqual(report['J_T']['gain_at_rho_ce'],0.)

    def test_haar_and_identity_flags(self):
        a = np.random.default_rng(7).normal(size=(4,4))
        Q = haar_orthogonal(np.random.default_rng(7),4)
        np.testing.assert_allclose(Q.T@Q,np.eye(4),atol=1e-12)
        self.assertTrue(np.all(np.diag(Q.T@a)>0))
        for mode in ('scalar','diagonal'):
            _,diagnostics = rotate(np.zeros((9,4,3)),np.zeros((9,4)),
                                   np.zeros((9,2,3)),5,mode)
            self.assertTrue(all(r['constrained_identity'] for r in diagnostics['folds']))

    def test_batched_training(self):
        torch.manual_seed(12)
        edges = ((0,1),(2,3))
        batch = [(torch.randn(n,3),edges) for n in (4,5,7)]
        model = GIN(3).eval()
        logits,loss = training_batch(model,batch,random.Random(4))
        rng = random.Random(4)
        losses = []
        for i,(x,e) in enumerate(batch):
            out,_,z,phi = model(x,e)
            torch.testing.assert_close(logits[i],out,rtol=1e-4,atol=1e-5)
            B,v = design(model,x,e,z,phi,4,rng)
            losses.append((v*torch.nn.functional.softplus(-B.diagonal(dim1=1,dim2=2).sum(1))).mean())
        torch.testing.assert_close(loss,torch.stack(losses).mean(),atol=1e-5,rtol=1e-4)
        g = Graph(0,4,np.array(edges).T)
        with patch('src.model.batch_forward',wraps=batch_forward) as calls:
            trained,_ = train([g]*33,[0,1]*16+[0],dict(kind='joint',d=4,seed=0),'cpu',1)
            self.assertEqual(calls.call_count,2)
            self.assertGreater(len(calls.call_args_list[0].args[1]),32)
            self.assertTrue(trained.W.grad.isfinite().all())

    def test_optional_gine_and_controls(self):
        graph = Graph(0,4,np.array([[0,2],[1,3]]),node_attributes=np.eye(4),
                      edge_labels=np.array([[1],[2]]))
        x,edges = encode(graph,fit([graph]))
        model = GIN(4,edge_dim=1).eval()
        logits,R,z,phi = model(x,edges)
        rows,v = design(model,x,edges,z,phi,4,random.Random(4))
        self.assertTrue(rows.isfinite().all())
        self.assertTrue(v.all())
        for kind in ('ig_shortcut_eq5','plain_source_gin','ig_no_base_branch'):
            b, curve = provider([graph]*3,[0,1,0],dict(kind=kind,seed=0,d=4),epochs=1)
            state = b['model_state_dict']
            self.assertEqual('base.weight' in state,kind!='ig_no_base_branch')

    def test_solver(self):
        rng = np.random.default_rng(4)
        B = rng.normal(size=(15,12,3,3))
        B = B+B.swapaxes(-1,-2)
        self.assertTrue(np.allclose(svec_inv(svec(B)),B))
        self.assertAlmostEqual(np.linalg.norm(B),np.linalg.norm(svec(B)))
        D = svec(B)
        D[...,3] = D[...,0]*.3
        D[...,0] -= 0.5
        D[...,3] = D[...,0]*.3
        F,_,U,P,plus = geometry(D)
        self.assertTrue(np.allclose(F@plus,P))
        self.assertEqual(U.shape[1],5)
        M = solve(D,low=.9,high=1.1)
        vals = np.linalg.eigvalsh(M)
        self.assertAlmostEqual(vals[0],.9,places=7)
        self.assertLessEqual(vals[-1],1.100000001)
        self.assertLess(np.linalg.norm((np.eye(6)-P)@svec(M-np.eye(3))),1e-9)
        for mode in ('unit','scalar','diagonal'):
            constrained = solve(D,mode)
            self.assertTrue(np.allclose(constrained,np.diag(constrained.diagonal())))
        self.assertFalse(gate(np.array([1.])))
        self.assertFalse(gate(np.array([0.,1.])))
        self.assertTrue(gate(np.array([1.,1.])))

    def test_unidentifiable(self):
        D = np.array([[[1.,0,0]]])
        a,b = [svec(np.diag([1.,x])) for x in (1.5,.5)]
        self.assertTrue(np.array_equal(D@a,D@b))
        for q,equal in ((D[0,0],True),(np.array([0,0,1]),False)):
            self.assertEqual(q@a==q@b,equal)
        for edges in ((),((0,1),),tuple(itertools.combinations(range(6),2))):
            self.assertEqual(list(attempts(edges,32,random.Random(1))),[None]*32)
        self.assertTrue(np.array_equal(solve(np.zeros((12,32,3))),np.eye(2)))

    def test_counterfactual(self):
        edges = ((0,1),(2,3))
        z = torch.randn(4,4,dtype=torch.double)
        trials = list(attempts(edges,64,random.Random(5)))
        self.assertEqual(len({frozenset((frozenset((i,l)),frozenset((k,j)))) for i,j,k,l in trials}),2)
        for t in trials:
            i,j,k,l = t
            diff = potential(z,directed(edges)[:,:2])-potential(z,directed(((i,l),(k,j)))[:,:2])
            torch.testing.assert_close(diff,shortcut(z,t))
        model = GIN(4).eval()
        x = z.float()
        _,_,coords,phi = model(x,edges)
        counts = []
        with patch.object(model,'coordinates',wraps=model.coordinates) as calls:
            rows,v = design(model,x,edges,coords,phi,64,random.Random(5),counts=counts)
            self.assertEqual(counts[0]['counterfactual'],calls.call_count)
            self.assertEqual(calls.call_count,2)
        self.assertEqual(v.sum(),64)
        for control in ('ctrl_masked_edge','ctrl_random_nonedge'):
            with patch.object(model,'coordinates',wraps=model.coordinates) as calls:
                design(model,x,edges,coords,phi,64,random.Random(5),control,counts)
                self.assertEqual(counts[-1]['counterfactual'],calls.call_count)
                self.assertEqual(counts[-1]['total'],calls.call_count+1)
        for row,(i,j,k,l) in zip(rows,trials):
            torch.testing.assert_close(row,phi-model(x,((i,l),(k,j)))[3])

    def test_invariance(self):
        index = np.array([[0,1,2,2,3,0],[1,0,2,3,1,1]])
        labels = np.array([[2],[3],[2],[1]])
        g = Graph(0,4,index,labels)
        spec = fit([g])
        x,e = encode(g,spec)
        self.assertEqual(e,((0,1),(1,3),(2,3)))
        perm = np.array([2,1,3,0])
        other = Graph(7,4,perm[index],labels[np.argsort(perm)])
        model = GIN(spec['input_dim']).eval()
        self.assertEqual(len(model.layers),3)
        self.assertEqual(model.W.shape,(2,4))
        self.assertEqual(model.coord_proj.in_features,128)
        for a,b in zip(model(x,e)[:2],model(*encode(other,spec))[:2]):
            torch.testing.assert_close(a,b)
        unseen = Graph(2,4,index,labels+10)
        self.assertTrue(encode(unseen,spec)[0][:,-1].all())
        bare = Graph(4,4,index)
        self.assertEqual(encode(bare,fit([bare]))[0].shape,(4,101))
        for file in (EXP/'src').glob('*.py'):
            for name in ('Mutagenicity','NCI1','PROTEINS'):
                self.assertNotIn(name,file.read_text())

    def test_bundle(self):
        g = Graph(0,4,np.array([[0,2],[1,3]]))
        b, curve = provider([g]*3,[0,1,0],dict(kind='joint',seed=0,d=4),epochs=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'delivery'
            torch.save(b,path)
            load_bundle(path,sha(path))
            with self.assertRaises(ValueError):
                load_bundle(path,'a'*64)
            for changes in (dict(counts=[]),dict(vocab_tokens=[1,1],input_dim=3),
                            dict(vocab_tokens=[2,1],input_dim=3),dict(vocab_tokens=[True],input_dim=2),
                            dict(has_node_attributes=True),dict(input_dim=102)):
                bad = dict(b,input_spec=dict(b['input_spec'],**changes))
                bad['sha256_manifest'] = manifest(bad)
                torch.save(bad,path)
                with self.assertRaises(ValueError):
                    load_bundle(path,sha(path))
            for bad in (dict(b,source_labels=[1]),dict(b,rho_hat=.718),
                        dict(b,config=dict(b['config'],cache=[]))):
                torch.save(bad,path)
                with self.assertRaises(ValueError):
                    load_bundle(path,sha(path))

    def test_exact_recovery(self):
        # Population logistic score with odds 3:1 along three independent axes.
        true = np.array([[1.5,.25],[.25,.75]])
        directions = np.eye(3)*(np.log(3)/svec(true))
        D = np.concatenate([directions]*3+[-directions])[None]
        np.testing.assert_allclose(solve(D,ridge=1e-9),true,atol=2e-6)
        base = np.array([[1.,0],[0,1.]])
        delta = np.array([[0.,2.],[0.,-2.]])
        self.assertEqual(select_rho(base,delta,[1,0])[0],.75)
        self.assertEqual(select_rho(base,delta,[0,1])[0],0.)

    def test_scenarios(self):
        A = np.array([[1.6,.6],[0.,.7]])
        I = np.eye(2)
        results = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            src = [simulate(rng,I+t*(A-I),150,seed) for t in (.5,-.45)]
            f,delta,y = [np.concatenate(v) for v in zip(*src)]
            rho = select_rho(f,delta,y)[0]
            rho_b = select_rho(f,delta,f[:,1]>=0)[0]
            self.assertEqual(rho_b,0.)
            f,delta,y = simulate(rng,A,450,seed)
            initial = f[:,1]>=0
            pred = f[:,1]+rho*delta[:,1]>=0
            direct = f[:,1]+delta[:,1]>=0
            self.assertTrue(np.array_equal(initial,(f[:,1]+rho_b*delta[:,1]>=0)))
            no,change,truth = simulate(rng,I,450,seed)
            results.append([np.mean(initial==y),np.mean(pred==y),np.mean(direct==y),
                            np.mean(pred==initial),np.mean((no[:,1]+rho*change[:,1]>=0)==truth)])
        baseline,shared,direct,mismatch,stable = np.mean(results,axis=0)
        self.assertGreater(shared,baseline+.08)
        self.assertGreater(direct,.90)
        self.assertLess(mismatch,.95)
        self.assertGreater(stable,.95)


def simulate(rng,A,count,seed):
    # Draft specifies heterogeneous preferences but gives no distribution.
    D,valid,responses = [],[],[]
    for _ in range(count):
        n = rng.integers(20,33)
        u = rng.normal(size=(n,2))
        alpha = rng.normal(-.5,.3)+rng.normal(0,.5,n)
        z = u@A.T+rng.normal(size=2)
        color = rng.integers(2,size=n)
        logits = alpha[:,None]+alpha-.5*np.square(u[:,None]-u).sum(2)
        adj = np.triu(rng.random((n,n))<expit(logits),1)
        adj |= adj.T
        edges = np.argwhere(np.triu(adj))
        response = np.zeros((2,3))
        row = np.zeros((96,3))
        mask = np.zeros(96,dtype=bool)
        if len(edges)>=2:
            for c in range(2):
                inside = edges[(color[edges]==c).all(1)]
                if len(inside):
                    dif = z[inside[:,0]]-z[inside[:,1]]
                    response[c] = svec(dif.T@dif/len(dif))
            a = rng.integers(len(edges),size=96)
            b = rng.integers(len(edges)-1,size=96)
            i,j = edges[a].T
            k,l = edges[b+(b>=a)].T
            flip = rng.random(96)<.5
            k,l = np.where(flip,l,k),np.where(flip,k,l)
            mask = (i!=k)&(i!=l)&(j!=k)&(j!=l)&~adj[i,l]&~adj[k,j]
            outer = (z[i]-z[k])[:,:,None]*(z[j]-z[l])[:,None,:]
            row[mask] = svec((outer+outer.transpose(0,2,1))/2)[mask]
        D.append(row)
        valid.append(mask)
        responses.append(response)
    R = np.array(responses)
    delta,_ = rotate(np.array(D),np.array(valid),R,seed)
    margin = R[:,1]-R[:,0]
    true = np.linalg.inv(A@A.T)
    return (np.column_stack((np.zeros(count),margin@svec(np.eye(2)))),
            np.column_stack((np.zeros(count),delta[:,1]-delta[:,0])),margin@svec(true)>=0)
