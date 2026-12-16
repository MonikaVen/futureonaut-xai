from pathlib import Path
from futureonaut_xai import export_advanced_academy, run_lab
root=Path(__file__).resolve().parents[1]
export_advanced_academy(root/'demos'/'Futureonaut_Advanced_Labs.html')
trace=run_lab('probability',prior=.5)
trace.export(root/'traces'/'bayes_example.json')
