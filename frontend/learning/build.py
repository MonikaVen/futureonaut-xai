"""Compile independent browser trainer and worker bundles into Python assets."""
from pathlib import Path
import subprocess, shutil
root=Path(__file__).resolve().parents[2]
base=root/'frontend'; src=base/'learning'; web=root/'futureonaut_xai'/'web'
tsc=shutil.which('tsc') or str(base/'node_modules'/'.bin'/'tsc')
for target,entries in [('learning.js',['app.ts']),('learning_worker.js',['worker.ts']),('learning_compute.js',[])]:
    out=web/target
    subprocess.run([tsc,'--strict','--target','ES2022','--lib','ES2022,DOM','--module','none','--noEmitOnError','--outFile',str(out),str(base/'src'/'engine.ts'),str(src/'learning.ts'),*[str(src/e) for e in entries]],check=True)
shutil.copyfile(src/'template.html',web/'learning.html')
shutil.copyfile(src/'mission.json',web/'learning_manifest.json')
