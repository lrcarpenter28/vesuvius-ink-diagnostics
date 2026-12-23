"""Run from project root against the unchanged audit snapshot. No S3, GPU or HF calls."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
import hashlib, io, json, math, ast
import numpy as np
import torch
from vesuvius_lab import turn9a_operators as a
import run_phase4_wave10_multiband_pilot as r
out={}
src=Path(r.__file__).read_text(encoding='utf-8-sig')
sh=Path('scripts/colab_run_phase4_wave10.sh').read_text()
compile(sh.split("<<'PY_PULL_W10'\n")[1].split('\nPY_PULL_W10')[0],'<hf-heredoc>','exec')
out['launcher_python_heredoc_compiles']=True
out['empty_qa_passed']=a.validate_ribbon_diagnostics('WAVE-10',expected_wave_tag='WAVE-10',wrap_tensors={},displayed_z_curves={}).passed
example=np.zeros((100,100))
example[:10,:20]=.8
out['single_blob']={'p99':float(np.percentile(example,99)),'frac05':float((example>=.5).mean())}
out['nan_triggers_lt035']=bool(float('nan')<.35)
out['rounded_034999']=round(.34999,4)
# Exercise only the four initial resume statements, never the live runner.
node=next(x for x in ast.walk(ast.parse(src)) if isinstance(x,ast.For) and x.lineno==1143)
node.body=[x for x in node.body if x.end_lineno<=1149]
assert [type(n) for n in node.body]==[ast.Assign,ast.If]
node.body.extend(ast.parse('would_enter_live_body.append(role)').body)
mod=compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<resume-branch>','exec')
with TemporaryDirectory() as d:
    role='stage0_known_ink_positive_control'
    record=dict(scroll='control',role=role,axial_zone='lower_two_thirds',voxel_um=8.64,crop_extent_um=2211.84,
        all_crops_compliant_le_2p5mm=True,lower_two_thirds_null_firewall_enforced=True,axial_coverage_fraction=0,
        lobo_t9d_fdr={},tier2_zoom_metrics=dict(champ_p99=0.1),total_scroll_min=0)
    (Path(d)/'private_wave10_summary_control.json').write_text(json.dumps(record))
    env=dict(json=json,args=SimpleNamespace(resume=True,private_out_dir=Path(d)),public_scrolls={},
        sanitize_public_wave10_record=r.sanitize_public_wave10_record,run_queue=[('control',role,1),('other','unread',5)],would_enter_live_body=[])
    with redirect_stdout(io.StringIO()): exec(mod,env)
    out['roles_reaching_sentinel_after_failed_control_resume']=env['would_enter_live_body']
def lobo(bs):
    return r.run_lobo_scroll_t9d_fdr(scroll='test',voxel_um=8.64,scan_kev=116,band_records=bs,
        null_axial_zone='lower_two_thirds',max_z_s0_inclusive=10,safe_reserved_z_start=80,z_total_s0=120)['band_fdr_results'][0]
def band(n,i=0,s='weave'):
    return dict(band_index=i,null_blocks=[dict(stratum=s,block_score=j/100) for j in range(n)],
        fdr_candidates=[dict(stratum=s,raw_score=.9,cluster_id='x')])
out['lobo']={}
for key,bs in [('single',[band(36)]),('duplicate_ids',[band(20),band(20)]),('tear_only',[band(20),band(20,1,'tear_rim')]),
              ('under12',[band(20,0,'tear_rim'),band(20,1)])]:
    if key=='under12': bs[1]['null_blocks']+=band(11,1,'tear_rim')['null_blocks']
    f=lobo(bs)
    out['lobo'][key]={k:f[k] for k in ('n_disjoint_null_blocks','strata_block_counts','small_strata_pooled_fallback','single_band_radial_split_null','insufficient_calibration','n_flagged_primary_by')}
model=a.fit_scroll_empirical_null('test',{'weave':np.linspace(.01,.5,216)},seed=42)
for tag,vals in [('nan',[float('nan')]),('one',[.9]+[0]*5),('two',[.9]*2+[0]*4)]:
    f=a.score_cluster_fdr_qvalues(model,[dict(raw_score=x,stratum='weave') for x in vals])
    out[tag]=dict(p=f.records[0].p_empirical_plus_one if hasattr(f,'records') else None,flagged=f.n_flagged_primary,insufficient=f.insufficient_calibration)
out['BY']={}
for m in (6,72,60):
    mh=m*sum(1/i for i in range(1,m+1))
    out['BY'][m]=dict(n_single=math.ceil(mh/.05)-1,raw_288=mh/289,raw_216=mh/217,ties_needed_216=math.ceil(mh/217/.05))
out['upper95_iid_zero_of22']=1-.05**(1/22)
out['chance_no_audit_of13_iid']=.9**13
ph=a.build_t9b_morphology_phantoms(seed=902)['prose_clean_multiline']
p=[np.zeros_like(ph['p_stacks'][0]),ph['p_stacks'][0]]
res=a.score_interwrap_decorrelated_prose_v2(p,ph['ct_stacks'][::-1],nu_offsets_vx=ph['nu_offsets_vx'],voxel_um=ph['voxel_um'])
out['pair']={'maxima':[float(x.max()) for x in p],'best_index':res.diagnostics['best_wrap_idx'],'score':res.prose_score_v2,'lane':res.review_lane}
out['plan']={}
for s in ('PHerc0813','PHerc0800'):
    spec=r.RESERVED_SCROLL_INDEX[r.normalize_scroll_id(s)]
    safe=spec.reserved_z_start
    total=spec.shape_zyx[0]
    um=spec.voxel_um
    plan=a.plan_multiband_axial_sweeps(scroll_id=s,eligible_axial_span_mm=safe*um/1000,voxel_um=um,cu_budget=14.84,
        axial_intactness_profile=np.linspace(1,0,16)**6,mode='adaptive',void_skip_fraction=.3,overhead_fraction=.12,tier1_speedup_factor=1.4)
    mid=[max(256,min(safe-256,round((b.z_frac_start+b.z_frac_end)*.5*total))) for b in plan.bands[:5]]
    starts=[max(0,min(safe-640,z-320)) for z in mid]
    out['plan'][s]=dict(planned=len(plan.bands),taken=len(mid),min_modeled_gap_mm=float(np.min(np.diff(starts)-640)*um/1000),
        min_mid_spacing_voxels=int(np.min(np.diff(mid))))
cat=json.loads(Path('data/phase3_3d_scout/gp_reserved_z_scout_catalog.json').read_text())
entry=next(e for e in cat['scrolls'] if e['scroll']=='PHerc0813')
with patch('colab_run_phase4_wave4_ribbons.S3BrickCacheU8') as mock, patch('vesuvius_lab.turn8_operators.rank_scroll_literary_habitats_coarse_to_fine',return_value=SimpleNamespace(candidates=[])):
    mock.return_value.fetch_coarse_slice.return_value=np.zeros((128,128),dtype='u1')
    try:
        r._plan_multiband_stage00_live(scroll='PHerc0813',scroll_entry=entry,axial_zone='lower_two_thirds',cu_budget=14.84,
            max_bands=5,arc_mm=38,n_z_steps=3,max_xy_cells=14,device=torch.device('cpu'))
    except ValueError as e:
        if 'empty' not in str(e): raise
        out['empty_H8']=str(e)
print(json.dumps(out,indent=2,allow_nan=False))
Path(__file__).with_name('probe.json').write_text(json.dumps(out,indent=2,allow_nan=False))

