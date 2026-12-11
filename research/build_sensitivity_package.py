"""Bundle locally tested brightness sensitivity code; no server access."""
import hashlib
import json
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT/'brightness_sensitivity_20261125'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    log=(ROOT/'sensitivity_cpu_check.log').read_text(encoding='utf-8-sig')
    assert 'BRIGHTNESS_SENSITIVITY_CPU_CHECK_PASSED' in log and 'Traceback' not in log
    for p in PACKAGE.glob('*.py'):py_compile.compile(str(p),doraise=True)
    assert b'\r\n' not in (PACKAGE/'run_sensitivity.sh').read_bytes()
    validation=dict(status='synthetic_cpu_checks_passed',evaluator_sha256=sha(PACKAGE/'evaluate_sensitivity.py'),
        check_script_sha256=sha(PACKAGE/'check_sensitivity_cpu.py'),
        checked=['modified RGB reaches predictor','native identity','unchanged labels and proprioception',
                 'padding exclusion','phase/sign/drift metrics','strict native reference agreement',
                 'changed factor/model rejection','verified resume without inference','incomplete/extra collection rejection',
                 'complete 60-record summary and ZIP'],
        not_tested=['actual CUDA','actual checkpoints','server files','robomimic inference','research performance'])
    (PACKAGE/'cpu_validation.json').write_text(json.dumps(validation,indent=2)+'\n',encoding='utf-8')
    files={p.relative_to(PACKAGE).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
           for p in sorted(PACKAGE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='package_manifest.json'}
    (PACKAGE/'package_manifest.json').write_text(json.dumps(dict(package=PACKAGE.name,files=files),indent=2)+'\n',encoding='utf-8')
    subprocess.run([sys.executable,str(PACKAGE/'verify_package.py')],check=True)
    output=ROOT/'brightness_sensitivity_upload_20261125.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for name in list(files)+['package_manifest.json']:z.write(PACKAGE/name,(Path(PACKAGE.name)/name).as_posix())
    with zipfile.ZipFile(output) as z:assert z.testzip() is None and len(z.namelist())==len(files)+1
    dest=Path.home()/'Downloads'/output.name;shutil.copy2(output,dest)
    print(json.dumps(dict(status='PACKAGE_READY',path=str(dest),bytes=dest.stat().st_size,sha256=sha(dest)),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
