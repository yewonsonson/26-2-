"""Package the locally checked prospective evaluation; does not contact the GPU server."""
import hashlib
import json
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT/'final_lighting_evaluation_20261120'
CHECK_LOG=ROOT/'final_lighting_cpu_check.log'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    log=CHECK_LOG.read_text(encoding='utf-8-sig')
    assert 'FINAL_LIGHTING_CPU_CHECK_PASSED' in log and 'Traceback' not in log
    for path in PACKAGE.glob('*.py'):
        py_compile.compile(str(path),doraise=True)
    report=dict(status='synthetic_cpu_checks_passed',check_script_sha256=digest(PACKAGE/'check_final_lighting_cpu.py'),
        evaluator_sha256=digest(PACKAGE/'evaluate_final_lighting.py'),
        checked=['12/2100 unique plans','balanced paired lighting order','separate smoke/main states',
                 'state and RGB mismatch rejection','policy failures retained',
                 'pause/resume without replay','metadata mutation isolated',
                 'incomplete/extra/changed-model results rejected','summary and ZIP collection'],
        not_tested=['real fresh-state generation','server filesystem','CUDA checkpoint inference',
                    'MuJoCo renderer','research performance'])
    (PACKAGE/'cpu_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    files={p.relative_to(PACKAGE).as_posix():dict(bytes=p.stat().st_size,sha256=digest(p))
           for p in sorted(PACKAGE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='package_manifest.json'}
    manifest=dict(package=PACKAGE.name,files=files)
    (PACKAGE/'package_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    subprocess.run([sys.executable,str(PACKAGE/'verify_package.py')],check=True)
    output=ROOT/'final_lighting_evaluation_upload_20261120.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for name in list(files)+['package_manifest.json']:
            z.write(PACKAGE/name,(Path(PACKAGE.name)/name).as_posix())
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        assert all(n.startswith(PACKAGE.name+'/') and '..' not in Path(n).parts for n in z.namelist())
    target=Path.home()/'Downloads'/output.name
    shutil.copy2(output,target)
    print(json.dumps(dict(status='PACKAGE_READY',path=str(target),bytes=target.stat().st_size,
                          sha256=digest(target),files=len(files)+1),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
