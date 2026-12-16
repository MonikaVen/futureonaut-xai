from pathlib import Path
from futureonaut_xai import export_academy
if __name__ == '__main__':
    print(export_academy(Path(__file__).resolve().parents[1]/'demos'/'Futureonaut_Academy.html'))
