import struct as s, zipfile, collections
U=lambda b,o=0:s.unpack_from('<I',b,o)[0]
H=lambda b,o=0:s.unpack_from('<H',b,o)[0]
def workbook(b):
 sec=1<<H(b,30); nfat=U(b,44); first=U(b,48); df=U(b,68); nd=U(b,72)
 def chunk(i):return b[(i+1)*sec:(i+2)*sec]
 fatids=list(s.unpack_from('<109I',b,76));
 for _ in range(nd):
  x=chunk(df); fatids.extend(s.unpack('<%dI'%(sec//4-1),x[:-4]));df=U(x,sec-4)
 fat=[]
 for i in fatids[:nfat]:fat.extend(s.unpack('<%dI'%(sec//4),chunk(i)))
 def chain(i):
  a=[];seen=set()
  while i<0xfffffffa:
   assert i not in seen;seen.add(i);a.append(chunk(i));i=fat[i]
  return b''.join(a)
 d=chain(first)
 for o in range(0,len(d),128):
  e=d[o:o+128];n=H(e,64);name=e[:max(0,n-2)].decode('utf-16le',errors='ignore')
  if name in ('Workbook','Book'):
   size=U(e,120);assert size>=4096;return chain(U(e,116))[:size]
 raise ValueError('no workbook')
def recs(b,offset=0):
 while offset+4<=len(b):
  t,l=s.unpack_from('<HH',b,offset);v=b[offset+4:offset+4+l];yield offset,t,v;offset+=4+l
  if t==10:break
def rk(n):
 if n&2:
  v=s.unpack('<i',s.pack('<I',n))[0]>>2
 else:v=s.unpack('<d',s.pack('<II',0,n&0xfffffffc))[0]
 return v/100 if n&1 else v

def read_xls(raw):
 import pandas as pd
 b=workbook(raw); o=next(U(v) for _,t,v in recs(b) if t==0x85);cells={}
 for _,t,v in recs(b,o):
  if t in (0x204,0x203,0x27e,0xbd):
   r,c=s.unpack_from('<HH',v)
   if t==0x204:cells[r,c]=v[8:8+H(v,6)].decode('latin1')
   elif t==0x203:cells[r,c]=s.unpack_from('<d',v,6)[0]
   elif t==0x27e:cells[r,c]=rk(U(v,6))
   else:
    last=H(v,len(v)-2);assert len(v)==6+6*(last-c+1)
    for i in range(last-c+1):cells[r,c+i]=rk(U(v,6+6*i))
 n=max(r for r,c in cells); k=max(c for r,c in cells)
 return pd.DataFrame([[cells.get((r,c)) for c in range(k+1)] for r in range(1,n+1)],columns=[cells.get((0,c)) for c in range(k+1)])
