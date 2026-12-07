"""Queue an isolated NavDP pilot and a full run gated on pilot success."""
import argparse, hashlib, json, shutil, subprocess
from pathlib import Path

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--previous-run',type=Path,required=True)
    parser.add_argument('--import-check',type=Path,required=True)
    parser.add_argument('--repair',default='prime native evaluation package before importing its task sampler')
    args=parser.parse_args()
    project=Path(__file__).resolve().parents[1]
    run=args.run.resolve();previous=args.previous_run.resolve()
    check=json.loads(args.import_check.read_text())
    if not check['fresh_process_import_passed'] or not check['episode_config_passed']:
        raise ValueError('Native import and episode configuration checks must pass')
    plan=json.loads((previous/'plan.json').read_text())
    manifest=Path(plan['manifest'])
    if digest(manifest)!=plan['manifest_sha256']:raise ValueError('Frozen data changed')
    run.mkdir(parents=True,exist_ok=False);(run/'logs').mkdir();(run/'source').mkdir()
    shutil.copytree(project/'navigation_opening',run/'source/navigation_opening',
        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    plan.update(previous_attempt=str(previous),repair=args.repair,
        import_check=str(args.import_check.resolve()),import_check_sha256=digest(args.import_check),
        source_sha256={str(p.relative_to(run/'source')):digest(p) for p in (run/'source/navigation_opening').rglob('*.py')})
    (run/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    shutil.copyfile(previous/'run.sh',run/'run.sh')
    subprocess.run(['bash','-n',str(run/'run.sh')],check=True)
    model=Path('/bigtemp/xna8aw/long-horizon-policy-learning/models/navigation/navdp/7cee38a8d8308874d2b8488783c612f42060ac41')
    shared=['--parsable','--no-requeue','--account=xna8aw_base','--partition=gpu','--gres=gpu:1',
        '--cpus-per-task=4','--mem=32G','--constraint=a40|a100_40gb|a100_80gb|h100_94gb|a4000|rtx_4000_ada',
        '--chdir='+str(project)]
    def submit(stage,limit,dependency=None):
        command=['sbatch',*shared,'--job-name=pap-navdp-'+stage,'--time='+limit,
            '--output='+str(run/'logs'/(stage+'_%j.out')),'--error='+str(run/'logs'/(stage+'_%j.err')),
            '--export=ALL,NAVDP_RUN='+str(run)+',NAVDP_STAGE='+stage+',NAVDP_MANIFEST='+str(manifest)+',NAVDP_MODEL='+str(model)]
        if dependency:command+=['--dependency=afterok:'+dependency,'--kill-on-invalid-dep=yes']
        result=subprocess.run(command+[str(run/'run.sh')],check=True,capture_output=True,text=True)
        return result.stdout.strip().split(';')[0]
    pilot=submit('pilot','02:00:00')
    (run/'jobs.json').write_text(json.dumps(dict(pilot=pilot,full_submission_pending=True),indent=2)+'\n')
    full=submit('full','48:00:00',pilot)
    jobs=dict(pilot=pilot,full=full,full_gate='afterok pilot plus completed real-RGB-D training and measured throughput receipts')
    (run/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
    print(json.dumps(dict(run=str(run),jobs=jobs),indent=2))

if __name__=='__main__':main()
