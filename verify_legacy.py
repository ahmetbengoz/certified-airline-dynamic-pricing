"""Independent LibreOffice XLS-to-XLSX + openpyxl check against scoped BIFF parser."""
import argparse, tempfile, subprocess, zipfile, json, datetime
from pathlib import Path
import pandas as pd,numpy as np
from read_legacy import read_xls

def verify(path):
 out={}
 with tempfile.TemporaryDirectory() as tmp:
  root=Path(tmp);(root/'in').mkdir();(root/'out').mkdir()
  with zipfile.ZipFile(path) as z:
   for name in z.namelist():
    if name.lower().endswith('.xls'):(root/'in'/Path(name).name).write_bytes(z.read(name))
  files=sorted((root/'in').glob('*.xls'))
  subprocess.run(['libreoffice',f'-env:UserInstallation={(root/"profile").as_uri()}','--headless','--convert-to','xlsx','--outdir',str(root/'out'),*map(str,files)],check=True,capture_output=True)
  for p in files:
   a=read_xls(p.read_bytes());b=pd.read_excel(root/'out'/f'{p.stem}.xlsx',engine='openpyxl');assert a.shape==b.shape and list(a)==list(b)
   for k in a:
    x=a[k];y=b[k]
    if pd.api.types.is_datetime64_any_dtype(y):y=(y-pd.Timestamp('1899-12-30')).dt.total_seconds()/86400
    elif len(y) and isinstance(y.iloc[0],datetime.time):y=y.map(lambda v:(v.hour*3600+v.minute*60+v.second+v.microsecond/1e6)/86400 if isinstance(v,datetime.time) else np.nan)
    if pd.api.types.is_numeric_dtype(x):assert np.allclose(x,y,rtol=0,atol=1e-8,equal_nan=True),(p.name,k)
    else:assert x.fillna('').astype(str).equals(y.fillna('').astype(str)),(p.name,k)
   out[p.name]={'rows':len(a),'columns':len(a.columns),'all_cells_match':True}
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('zip',type=Path);p.add_argument('--out',type=Path,default=Path('results_full/legacy_verification.json'));a=p.parse_args();r=verify(a.zip);a.out.write_text(json.dumps(r,indent=2));print(r)
