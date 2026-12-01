"""Read-only dense-core learner diagnostics; no training or new regrading.

Numerical methods derive from the guarded November 5 standalone analyzer.
Current-session binding and explicitly labeled retained-reference replay are
separate APIs. Caller validates the complete current session before invocation.
"""
from collections import Counter
import datetime as dt
import hashlib
import html
import json
import math
from pathlib import Path
import platform
import random
import re
import statistics

from tools import sample_evidence as sample_reader

MODEL = ('Qwen/Qwen3-0.6B', 'c1899de289a04d12100db370d81485cdf75e47ca')
SOURCES = {'miles':'8e419cc739fb09b5f21085aeacc7f6fd951084e1',
           'sglang':'fd017154ad278e753c47ee376de611561e2455ea',
           'megatron':'809217f40d60ea671aa9958fcdbc754b33758e42'}
LEGACY_ANALYSIS_SHA256 = '3efeedeb5d88ab04ddb30d784cd4cee4ea7951cdbb1d21ece62c202dc1eaa136'
SELF_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
READER_SHA256 = hashlib.sha256(Path(sample_reader.__file__).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()


def unique_pairs(items):
    result={}
    for key,value in items:
        require(key not in result, 'Duplicate JSON field: '+key)
        result[key]=value
    return result


def read_json(path):
    result=json.loads(Path(path).read_text(),object_pairs_hook=unique_pairs)
    require(type(result) is dict, 'Expected a JSON object')
    return result


def flag(argv, name):
    require(type(argv) is list and all(isinstance(x,str) for x in argv) and argv.count(name)==1,
            'Missing or duplicate command field: '+name)
    index=argv.index(name)+1
    require(index<len(argv), 'Missing command value: '+name)
    return argv[index]


def safe_file(root, relative):
    path=Path(relative)
    require(not path.is_absolute() and '..' not in path.parts, 'Unsafe evidence path')
    target=root/path
    require(target.is_file() and not target.is_symlink() and target.resolve().is_relative_to(root.resolve()),
            'Missing or linked evidence: '+str(relative))
    return target


def evidence_hashes(root, names):
    return {name:digest(safe_file(root,name)) for name in sorted(names)}


def runtime_identity(record):
    if 'runtime_identity' in record:
        value=record['runtime_identity']
        require(type(value) is dict and set(value)=={'kind','value'} and value['kind'] in ('docker-config-id','packaged-content-sha256'),
                'Malformed runtime identity')
        require(isinstance(value['value'],str) and re.fullmatch(r'sha256:[0-9a-f]{64}',value['value']), 'Invalid runtime digest')
        require(record['image_id']==(value['value'] if value['kind']=='docker-config-id' else None), 'Inconsistent Docker identity')
        return dict(value)
    value=record['image_id']
    require(isinstance(value,str) and re.fullmatch(r'sha256:[0-9a-f]{64}',value), 'Missing runtime identity')
    return {'kind':'docker-config-id','value':value}


def paired_questions(before, after, expected_ids):
    def index(rows):
        mapped = {}
        for row in rows:
            identity = row['metadata']['workshop_id']
            require(identity not in mapped, 'Duplicate question identity')
            require(type(row['reward']) in (int, float) and row['reward'] in (0, 1), 'Expected binary reward')
            require(row['status'] in ('completed', 'truncated'), 'Unexpected generation status')
            mapped[identity] = row
        require(set(mapped) == set(expected_ids), 'Question population differs')
        return mapped
    left, right = index(before), index(after)
    pairs = []
    for identity in sorted(expected_ids):
        a, b = left[identity], right[identity]
        require(a['prompt'] == b['prompt'] and a['label'] == b['label'], 'Prompt or label changed between evaluations')
        pairs.append({'id':identity, 'before':a['reward'], 'after':b['reward'],
                      'before_status':a['status'], 'after_status':b['status']})
    require(bool(pairs), 'Empty question population')
    return pairs


def percentile(values, probability):
    ordered = sorted(values)
    position = (len(ordered)-1) * probability
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (position-low)*(ordered[high]-ordered[low])


def question_band(pairs, resamples=10000, seed=20261105):
    require(type(resamples) is int and 100 <= resamples <= 100000, 'Use 100 to 100000 resamples')
    require(type(seed) is int, 'Analysis seed must be an integer')
    differences = [row['after']-row['before'] for row in pairs]
    require(bool(differences), 'Empty paired input')
    n = len(differences)
    rng = random.Random(seed)
    distribution = [100*sum(rng.choices(differences, k=n))/n for _ in range(resamples)]
    counts = Counter((int(row['before']), int(row['after'])) for row in pairs)
    return {'question_count':n, 'before_correct':sum(row['before'] for row in pairs),
            'after_correct':sum(row['after'] for row in pairs), 'gain_pp':100*sum(differences)/n,
            'paired_counts':{str(a)+str(b):counts[(a,b)] for a in (0,1) for b in (0,1)},
            'resampling_band_pp':[percentile(distribution,.025),percentile(distribution,.975)],
            'method':'paired question percentile bootstrap, linear-interpolated percentiles',
            'resamples':resamples, 'analysis_seed':seed, 'python':platform.python_version(),
            'scope':'Conditional question-resampling illustration using fixed observed predictions; not training-seed, generation or novel-task uncertainty.',
            'independent_training_seeds_measured':False, 'multiple_generations_per_question_measured':False}


def agreement_metrics(path, steps):
    rows = {}
    for line in Path(path).read_text().splitlines():
        event = json.loads(line, object_pairs_hook=unique_pairs)
        if event['type'] != 'metric':
            continue
        values = event['metrics']
        if 'train/step' not in values:
            continue
        source = event['source']
        require(source['component'] == 'actor' and type(source['cell_index']) is int and source['cell_index'] == 0
                and type(source['rank_within_cell']) is int and source['rank_within_cell'] == 0,
                'Expected actor cell zero, rank zero metrics')
        require(isinstance(event['timestamp'],str), 'Metric timestamp must be a string')
        stamp=dt.datetime.fromisoformat(event['timestamp'].replace('Z','+00:00'))
        require(stamp.tzinfo is not None, 'Metric timestamp must include timezone')
        step = values['train/step']
        require(type(step) is int and step not in rows, 'Duplicate or noninteger training step')
        item = {'step':step, 'timestamp':event['timestamp']}
        for key in ('train/train_rollout_kl','train/train_rollout_logprob_abs_diff','train/ppo_kl','train/kl_loss'):
            value = values[key] if key in values else None
            if key in ('train/train_rollout_kl','train/train_rollout_logprob_abs_diff'):
                require(value is not None, 'Missing required agreement metric')
            if value is not None:
                require(type(value) in (int,float) and math.isfinite(value), 'Nonfinite or nonnumeric metric')
            item[key] = value
        rows[step] = item
    require(set(rows) == set(range(steps)), 'Agreement metric step population differs')
    return [rows[i] for i in range(steps)]


def initial_reward_health(samples, groups=8, per_group=4):
    require(type(samples) is list and len(samples)==groups*per_group, 'First-rollout sample population differs')
    grouped={}; indices=set()
    for sample in samples:
        index=sample['index'];group=sample['group_index'];reward=sample['reward']
        require(type(index) is int and index not in indices, 'Duplicate or invalid sample index')
        require(type(group) is int and group in range(groups), 'Invalid training group index')
        require(type(reward) in (int,float) and reward in (0,1), 'Missing or nonbinary core reward')
        require(sample['status'] in ('completed','truncated'), 'Unsupported generation status; do not filter failures')
        require(sample['remove_sample'] is False, 'Removed sample is outside the qualified core recipe')
        indices.add(index);grouped.setdefault(group,[]).append(sample)
    require(indices==set(range(groups*per_group)) and set(grouped)==set(range(groups)), 'Missing sample or group index')
    result=[]
    for group,rows in sorted(grouped.items()):
        require(len(rows)==per_group, 'Incomplete reward group')
        identities={(row['metadata']['workshop_id'],row['prompt'],json.dumps(row['label'],sort_keys=True,allow_nan=False)) for row in rows}
        require(len(identities)==1, 'Mixed question/prompt/label in reward group')
        result.append({'group':group,'question_id':rows[0]['metadata']['workshop_id'],
                       'n':len(rows),'correct':sum(row['reward'] for row in rows),
                       'reward_std':statistics.pstdev(row['reward'] for row in rows),
                       'mixed_rewards':len({row['reward'] for row in rows})>1,
                       'statuses':dict(Counter(row['status'] for row in rows))})
    return result


def recipe_checked(receipt):
    require(receipt['model_profile']=='core' and receipt['schedule']=='baseline', 'Only the qualified dense core baseline is supported')
    require(type(receipt['exit_code']) is int and receipt['exit_code']==0 and receipt['cleanup_errors']==[]
            and receipt['gpu_idle_after_cleanup'] is True and 'error' not in receipt, 'Core run is not complete and clean')
    require(receipt['miles_commit']==SOURCES['miles'] and receipt['hardware']['source_commits']==SOURCES, 'Framework source pins differ')
    models=[row for row in receipt['model_asset_lock'] if row['name']=='model']
    require(len(models)==1 and (models[0]['repo_id'],models[0]['revision'])==MODEL, 'Dense core model pin differs')
    argv=receipt['command']
    fixed={'--train-backend':'fsdp','--num-rollout':'60','--rollout-batch-size':'8','--n-samples-per-prompt':'4',
           '--global-batch-size':'32','--seed':'1234','--rollout-seed':'1234','--rm-type':'math',
           '--n-samples-per-eval-prompt':'1','--rollout-temperature':'1','--eval-temperature':'0'}
    for name,value in fixed.items():require(flag(argv,name)==value, 'Qualified core recipe differs: '+name)
    require(flag(argv,'--num-gpus-per-node') in ('1','2'), 'Unsupported GPU profile')
    require(type(receipt['data_manifest']['splits']['test']['rows']) is int
            and receipt['data_manifest']['splits']['test']['rows']==1319, 'Qualified evaluation population differs')
    runtime_identity(receipt)
    return 60,8,4,1319


def input_names():
    return {'run.json','sample-evidence.json','data/train.jsonl','data/test.jsonl','data/rendered-prompts.json',
            'events/actor_cell00000_rank00000.jsonl','samples/rollout_eval_0.pt','samples/rollout_eval_59.pt',
            *(f'samples/rollout_{i}.pt' for i in range(60))}


def _analyze(root, resamples, seed):
    root=Path(root).resolve()
    require(digest(__file__)==SELF_SHA256 and digest(sample_reader.__file__)==READER_SHA256, 'Loaded analysis source changed')
    before=evidence_hashes(root,input_names())
    receipt=read_json(root/'run.json');steps,groups,per_group,population=recipe_checked(receipt)
    prior=read_json(root/'sample-evidence.json')
    require(prior['production_rewards_regraded'] is True, 'Missing production-regrade proof')
    for name in ('prepared_test_snapshot_verified','prepared_train_snapshot_verified','rendered_prompt_snapshot_verified'):
        require(prior[name] is True, 'Prior snapshot proof missing: '+name)
    observed=sample_reader.inspect_samples(root,regrade=False)
    require(observed['files']==prior['files'], 'Current sample population/bytes differ from production regrade')
    pairs=paired_questions(sample_reader.read_samples(root/'samples/rollout_eval_0.pt')['samples'],
                           sample_reader.read_samples(root/'samples/rollout_eval_59.pt')['samples'],
                           {f'gsm8k:test:{i}' for i in range(population)})
    health=initial_reward_health(sample_reader.read_samples(root/'samples/rollout_0.pt')['samples'],groups,per_group)
    report={'schema_version':1,'kind':'learner-core-diagnostics','run':str(root),
            'training_seed':flag(receipt['command'],'--seed'),'runtime_identity':runtime_identity(receipt),
            'image_id':receipt['image_id'],'question_band':question_band(pairs,resamples,seed),
            'paired_questions':pairs,'initial_reward_health':health,
            'agreement':agreement_metrics(root/'events/actor_cell00000_rank00000.jsonl',steps),
            'evidence_sha256':before,'analysis_sha256':SELF_SHA256,'sample_reader_sha256':READER_SHA256,
            'method_source_sha256':LEGACY_ANALYSIS_SHA256,'production_regrade':'existing proof, unchanged bytes; no fresh regrade',
            'training_changed':False,'workshop_qualified':False,
            'agreement_scope':'Native rank-zero sampled/clamped train-rollout k3 metric; PPO/reference KL are separate. No full-vocabulary or pure-kernel equivalence claim.',
            'reward_health_scope':'Retrospective first-rollout groups; not an executed pre-optimization stop gate.'}
    require(evidence_hashes(root,input_names())==before, 'Input evidence changed during analysis')
    require(digest(__file__)==SELF_SHA256 and digest(sample_reader.__file__)==READER_SHA256, 'Analysis source changed during execution')
    json_bytes(report)
    return report


def analyze_core_run(run_path, *, session_receipt, resamples=10000, seed=20261105):
    """Caller first validates the complete session; this rechecks exact binding."""
    root=Path(run_path).resolve();path=Path(session_receipt).resolve();session_hash=digest(path);session=read_json(path)
    require(session['kind']=='core-cli-session' and session['status']=='core_evidence_validated', 'Expected validated completed core session')
    require(Path(session['child']['output']).resolve()==root, 'Session points to a different child run')
    raw=read_json(root/'run.json')
    require(session['child']['child_run_id']==raw['child_run_id'] and session['child']['native_command']==raw['command'], 'Session/child identity or command differs')
    require(runtime_identity(session)==runtime_identity(raw), 'Session/child runtime identity differs')
    require(session['config']['model_profile']=='core' and session['config']['num_rollout']==60, 'Session recipe differs')
    expected=session['evidence_sha256']
    actual_names={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    require(type(expected) is dict and set(expected)==actual_names and input_names()<=set(expected), 'Incomplete session evidence population')
    require(evidence_hashes(root,set(expected))==expected, 'Session evidence hashes differ')
    report=_analyze(root,resamples,seed)
    require({str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}==set(expected), 'Raw evidence inventory changed during analysis')
    require(digest(path)==session_hash and evidence_hashes(root,set(expected))==expected, 'Session or raw evidence changed during analysis')
    report['evidence_mode']='session_bound'
    report['evidence_label']='Completed session: '+session['name']
    report['session']={'path':str(path),'sha256':session_hash,'name':session['name'],'session_id':session['session_id'],
                       'validation_scope':'Caller validates full session; child binding and complete raw inventory rechecked here'}
    return report


def analyze_retained_reference(run_path, *, reference_receipt, expected_reference_sha256, label, resamples=10000, seed=20261105):
    """Explicit old-evidence replay. Never presented as a new or live session."""
    require(isinstance(label,str) and label.strip() and len(label)<=160, 'Retained reference needs an explicit label')
    require(isinstance(expected_reference_sha256,str) and re.fullmatch(r'[0-9a-f]{64}',expected_reference_sha256), 'Expected reference hash is required')
    path=Path(reference_receipt).resolve();root=Path(run_path).resolve()
    require(digest(path)==expected_reference_sha256, 'Retained reference receipt hash differs')
    old=read_json(path)
    require(old['kind']=='isolated-learning-diagnostics' and old['analysis_sha256']==LEGACY_ANALYSIS_SHA256
            and old['sample_reader_sha256']==READER_SHA256, 'Unsupported retained-reference producer')
    names={'samples/rollout_eval_0.pt','samples/rollout_eval_59.pt','events/actor_cell00000_rank00000.jsonl',
           'sample-evidence.json','run.json','data/test.jsonl','data/rendered-prompts.json'}
    require(type(old['evidence_sha256']) is dict and set(old['evidence_sha256'])==names, 'Retained reference evidence population differs')
    require(evidence_hashes(root,names)==old['evidence_sha256'], 'Retained reference points to different raw bytes')
    report=_analyze(root,resamples,seed)
    require({name:report['evidence_sha256'][name] for name in names}==old['evidence_sha256']
            and evidence_hashes(root,names)==old['evidence_sha256'], 'Retained raw evidence changed during analysis')
    require(digest(path)==expected_reference_sha256, 'Reference changed during analysis')
    report['evidence_mode']='retained_reference'
    report['evidence_label']='RETAINED REFERENCE: '+label.strip()
    report['session']=None
    report['reference']={'path':str(path),'sha256':expected_reference_sha256,'original_run_path':old['run']}
    return report


def _view_checked(report):
    require(report['kind']=='learner-core-diagnostics' and report['schema_version']==1, 'Wrong diagnostic report')
    require(report['evidence_mode'] in ('session_bound','retained_reference') and report['workshop_qualified'] is False, 'Unknown diagnostic mode')
    require(len(report['initial_reward_health'])==8 and len(report['agreement'])==60
            and len(report['paired_questions'])==1319, 'Diagnostic display population differs')
    json_bytes(report)


def health_table_html(report):
    _view_checked(report)
    rows=[]
    for group in report['initial_reward_health']:
        values=[group['group'],group['question_id'],group['n'],group['correct'],format(group['reward_std'],'.6g'),json.dumps(group['statuses'],sort_keys=True)]
        rows.append('<tr>'+''.join('<td>'+html.escape(str(value))+'</td>' for value in values)+'</tr>')
    return '<table><thead><tr>'+''.join('<th>'+name+'</th>' for name in ('Group','Question','Responses','Correct','Reward std','Statuses'))+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table>'


def notebook_view(report, output_directory, *, section='all', display=True):
    """Render one teaching section; files live outside immutable run evidence."""
    _view_checked(report)
    require(section in ('all','health','uncertainty','agreement'), 'Unknown diagnostic section')
    output=Path(output_directory).resolve();root=Path(report['run']).resolve()
    require(not output.is_relative_to(root), 'Write views outside immutable run evidence')
    selected=('health','uncertainty','agreement') if section=='all' else (section,)
    names=[f'learner-diagnostics-{section}.{suffix}' for suffix in ('json','html','png')]
    output.mkdir(parents=True,exist_ok=True)
    require(not any((output/name).exists() for name in names), 'Use a fresh diagnostic output')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    count=sum(2 if part=='agreement' else 1 for part in selected)
    fig,axes=plt.subplots(1,count,figsize=(5*count,4.5),squeeze=False,layout='constrained')
    axes=iter(axes[0]);body=['<h3>'+html.escape(report['evidence_label'])+'</h3>']
    if 'health' in selected:
        ax=next(axes);groups=report['initial_reward_health']
        ax.bar([g['group'] for g in groups],[g['correct'] for g in groups],color=['#2459a6' if g['mixed_rewards'] else '#777777' for g in groups])
        ax.set(xticks=list(range(8)),xlabel='First-rollout group',ylabel='Correct responses out of 4',ylim=(0,4.5),title='Retrospective reward health')
        body.extend([health_table_html(report),'<p>'+html.escape(report['reward_health_scope'])+'</p>'])
    if 'uncertainty' in selected:
        ax=next(axes);band=report['question_band'];lo,hi=band['resampling_band_pp'];point=band['gain_pp']
        ax.hlines(0,lo,hi,color='#2459a6',linewidth=3);ax.plot([point],[0],'o',color='#2459a6');ax.axvline(0,color='#888888',linewidth=.7)
        ax.set(yticks=[],xlabel='Accuracy gain (percentage points)',title='Paired question resampling (95%)\nConditional on fixed observed predictions')
        body.append('<p>'+html.escape(f"{band['before_correct']}/{band['question_count']} before; {band['after_correct']}/{band['question_count']} after. Gain {point:.3f} pp; 95% percentile question-resampling band [{lo:.3f}, {hi:.3f}] pp.")+'</p><p>'+html.escape(band['scope'])+'</p>')
    if 'agreement' in selected:
        steps=[row['step'] for row in report['agreement']]
        for key,title in (('train/train_rollout_kl','Train/rollout sampled, clamped KL'),('train/train_rollout_logprob_abs_diff','Train/rollout absolute logprob difference')):
            ax=next(axes);ax.plot(steps,[row[key] for row in report['agreement']],color='#2459a6');ax.set(xlabel='Native training step',title=title)
        body.append('<p>'+html.escape(report['agreement_scope'])+'</p>')
        missing=[key for key in ('train/ppo_kl','train/kl_loss') if any(row[key] is None for row in report['agreement'])]
        body.append('<p>Separate optional metrics missing on one or more steps: '+html.escape(', '.join(missing) or 'none')+'. Missing is not zero.</p>')
    fig.suptitle(report['evidence_label']+'\nRead-only inspection of recorded samples and native metrics',fontsize=11)
    try:fig.savefig(output/names[2],dpi=140)
    finally:plt.close(fig)
    (output/names[0]).write_bytes(json_bytes(report))
    body.append('<img alt="'+html.escape(section)+' diagnostics" src="'+names[2]+'">')
    (output/names[1]).write_text('<!doctype html><meta charset="utf-8">'+''.join(body))
    result={'kind':'learner-diagnostics-view','section':section,'evidence_mode':report['evidence_mode'],
            'report_sha256':hashlib.sha256(json_bytes(report)).hexdigest(),
            'output_directory':str(output),'files':{name:digest(output/name) for name in names}}
    if display:
        from IPython.display import HTML,Image,display as show
        show(HTML(''.join(body[:-1])));show(Image(filename=str(output/names[2])))
    return result
