// Run: node research_v22/snapshot_pilot.mjs hotels.csv output-directory
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
function runSnapshots(raw){
 const DAY=86400000,t0=Date.UTC(2015,6,1)/DAY,toDay=s=>Date.parse(s+"T00:00:00Z")/DAY-t0,date=d=>new Date((t0+d)*DAY).toISOString().slice(0,10),dow=d=>(d+3)%7,T=793;
 const months="January February March April May June July August September October November December".split(" "),hotels=["Resort Hotel","City Hotel"],leads=[7,14,28],rows=raw.trim().split(/\r?\n/),cols=rows.shift().split(","),ix=Object.fromEntries(cols.map((x,i)=>[x,i]));
 const init=()=>hotels.map(()=>Array.from({length:T},()=>({y:[0,0],gross:leads.map(()=>[0,0]),active:leads.map(()=>[0,0])})));
 const D=init(),S=init();let n=0,stable=0,contradiction=0;
 function add(target,h,d,g,lead,c,status){const z=target[h][d];z.y[g]+=1-c;for(let i=0;i<leads.length;i++){if(lead>=leads[i]){z.gross[i][g]++;if(!c||status>d-leads[i])z.active[i][g]++;}}}
 for(const l of rows){const a=l.split(",");if(a.length!==cols.length)throw Error("CSV");if(+a[ix.stays_in_weekend_nights]+ +a[ix.stays_in_week_nights]!==1)continue;const guests=+a[ix.adults]+ +a[ix.children]+ +a[ix.babies];if(!Number.isFinite(guests)||guests<=0)continue;const h=hotels.indexOf(a[ix.hotel]),g=a[ix.market_segment]==="Online TA"?0:1,d=Date.UTC(+a[ix.arrival_date_year],months.indexOf(a[ix.arrival_date_month]),+a[ix.arrival_date_day_of_month])/DAY-t0,lead=+a[ix.lead_time],c=+a[ix.is_canceled],s=toDay(a[ix.reservation_status_date]);if(c&&s<d-lead){contradiction++;continue;}if(s>d+7||d<0||d>=T||h<0||![0,1].includes(c))throw Error("Invalid time");add(D,h,d,g,lead,c,s);n++;if(+a[ix.booking_changes]===0){add(S,h,d,g,lead,c,s);stable++;}}
 const calEnd=toDay("2015-09-30"),valStart=toDay("2016-02-01"),testStart=toDay("2017-01-01"),sum=x=>x.reduce((a,b)=>a+b,0),avg=x=>sum(x)/x.length,quant=(x,p)=>[...x].sort((a,b)=>a-b)[Math.floor((x.length-1)*p)];
 const modes=["calendar","gross","active","both"],lookbacks=[84,168,336,1000],neighbors=[14,28,56],penalties=[0,1];
 const methods=modes.flatMap(mode=>lookbacks.flatMap(w=>neighbors.flatMap(k=>penalties.map(p=>({mode,w,k,p})))));
 function score(r,C,a){return Math.min(r.y[0],a)+Math.min(r.y[1],C-a);}
 function chooseAlloc(hist,C){let a=0,b=0;const m=[new Float64Array(C),new Float64Array(C)];for(const row of hist)for(let g=0;g<2;g++)for(let j=0;j<Math.min(C,row.y[g]);j++)m[g][j]++;for(let j=0;j<C;j++){if(m[0][a]>=m[1][b])a++;else b++;}return a;}
 function boot(x,block,seed){let state=seed>>>0;function rng(){state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296;}const out=[];for(let i=0;i<2000;i++){let s=0,n=0;while(n<x.length){const k=Math.floor(rng()*x.length);for(let j=0;j<block&&n<x.length;j++,n++)s+=x[(k+j)%x.length];}out.push(s/x.length);}return [quant(out,.025),quant(out,.975)];}
 const result=[],daily=[],audit=[];
 for(const [sample,data] of [["all_eligible",D],["unchanged_only",S]]){
  for(let h=0;h<2;h++){const ds=data[h],cap0=[.25,.5,.75,.9].map(p=>quant(ds.slice(0,calEnd+1).map(z=>sum(z.y)),p)),caps=[...new Set(cap0)];for(let z=0;z<leads.length;z++){
   const L=leads[z],val=methods.map(()=>caps.map(()=>0)),pred=methods.map(()=>caps.map(()=>[]));
   let changedDays=0,totalGross=0,totalActive=0;
   for(let d=testStart;d<T;d++){const g=sum(ds[d].gross[z]),a=sum(ds[d].active[z]);if(g!==a)changedDays++;totalGross+=g;totalActive+=a;}
   audit.push({sample,hotel:hotels[h],lead:L,changedDays,totalGross,totalActive,caps:cap0});
   for(let d=valStart;d<T;d++){
    const last=d-L-7,cur=ds[d],wd=dow(d);
    const dist=(r,i,mode,p)=>{let v=p*(dow(i)!==wd);for(let g=0;g<2;g++){if(mode==="gross"||mode==="both")v+=(Math.sqrt(cur.gross[z][g]+.5)-Math.sqrt(r.gross[z][g]+.5))**2;if(mode==="active"||mode==="both")v+=(Math.sqrt(cur.active[z][g]+.5)-Math.sqrt(r.active[z][g]+.5))**2;}return v;};
    for(const mode of modes)for(const p of penalties)for(const w of lookbacks){
     const first=Math.max(0,last-w+1),cand=[];for(let i=first;i<=last;i++)cand.push({r:ds[i],i,v:dist(ds[i],i,mode,p)});
     // Deterministic recency tie-break, identical for both information sets.
     cand.sort((a,b)=>a.v-b.v||b.i-a.i);
     for(const k of neighbors){const m=methods.findIndex(m=>m.mode===mode&&m.w===w&&m.k===k&&m.p===p),hist=cand.slice(0,k).map(z=>z.r);for(let c=0;c<caps.length;c++){const a=chooseAlloc(hist,caps[c]),y=score(cur,caps[c],a);if(d<testStart)val[m][c]+=y;else pred[m][c].push({a,y});}}
    }
   }
   for(let c=0;c<caps.length;c++){
    const C=caps[c],order=methods.map((m,i)=>({m,i,v:val[i][c]})).sort((a,b)=>b.v-a.v||a.i-b.i),base=order.find(x=>x.m.mode==="calendar"||x.m.mode==="gross"),candidate=order[0];
    const b=pred[base.i][c],a=pred[candidate.i][c],delta=a.map((r,i)=>r.y-b[i].y),sw=a.filter((r,i)=>r.a!==b[i].a).length,oracle=ds.slice(testStart).map(r=>Math.min(C,sum(r.y)));
    if(oracle.some((v,i)=>v<Math.max(a[i].y,b[i].y)))throw Error("Oracle");
    const out={sample,hotel:hotels[h],lead:L,capacity:C,primary:sample==="all_eligible"&&L===14&&C===cap0[1],base:base.m,candidate:candidate.m,valDelta:(candidate.v-base.v)/(testStart-valStart),baseValue:avg(b.map(r=>r.y)),candidateValue:avg(a.map(r=>r.y)),oracle:avg(oracle),delta:avg(delta),switchDays:sw,positiveDays:delta.filter(x=>x>0).length,negativeDays:delta.filter(x=>x<0).length,ci:Object.fromEntries([7,14,28].map(k=>[k,boot(delta,k,20261222+h*300+L*10+C+k)]))};
    result.push(out);
    for(let i=0;i<delta.length;i++)daily.push({sample,hotel:hotels[h],lead:L,capacity:C,date:date(testStart+i),baseQuota:b[i].a,candidateQuota:a[i].a,basePayoff:b[i].y,candidatePayoff:a[i].y,oracle:oracle[i]});
   }
  }}
 }
 return {sourceRows:rows.length,n,stable,contradiction,audit,result,daily};
}
const raw=fs.readFileSync(process.argv[2],'utf8');const hash=crypto.createHash('sha1').update('blob '+Buffer.byteLength(raw)+'\0').update(raw).digest('hex');if(hash!=='1dabe01810f742e874a73346d2ae9f28d7e13327')throw Error('Source Git blob mismatch');
const res=runSnapshots(raw);const out=process.argv[3]||'research_v22/regenerated_snapshot';fs.mkdirSync(out,{recursive:true});for(const [k,v] of Object.entries(res))fs.writeFileSync(path.join(out,k+'.json'),JSON.stringify(v,null,2)+'\n');console.log(JSON.stringify({n:res.n,stable:res.stable,primary:res.result.filter(r=>r.primary)},null,2));
