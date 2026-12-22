// Run: node research_v22/hotel_capacity_pilot.mjs hotels.csv output-directory
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
function runPilot(raw){
 const DAY=86400000,t0=Date.UTC(2015,6,1)/DAY, date=n=>new Date((t0+n)*DAY).toISOString().slice(0,10), toDay=s=>Date.parse(s+"T00:00:00Z")/DAY-t0, dow=d=>(d+3)%7;
 const rows=raw.trim().split(/\r?\n/), cols=rows.shift().split(","), ix=Object.fromEntries(cols.map((x,i)=>[x,i])), mo="January February March April May June July August September October November December".split(" ");
 const hotels=["Resort Hotel","City Hotel"], T=793;
 const data=hotels.map(()=>Array.from({length:T},()=>({b:[0,0],y:[0,0],last:-Infinity})));
 let retained=0,bad=0;
 for(const line of rows){const a=line.split(",");if(a.length!==cols.length)throw Error("CSV width mismatch");
  if(+a[ix.stays_in_weekend_nights]+ +a[ix.stays_in_week_nights]!==1)continue;
  const guests=+a[ix.adults]+ +a[ix.children]+ +a[ix.babies];if(!Number.isFinite(guests)||guests<=0){bad++;continue;}
  const h=hotels.indexOf(a[ix.hotel]),g=a[ix.market_segment]==="Online TA"?0:1,d=Date.UTC(+a[ix.arrival_date_year],mo.indexOf(a[ix.arrival_date_month]),+a[ix.arrival_date_day_of_month])/DAY-t0, s=toDay(a[ix.reservation_status_date]),c=+a[ix.is_canceled];
  if(h<0||d<0||d>=T||![0,1].includes(c)||!Number.isFinite(s)||s>d+7||(!c&&a[ix.reservation_status]!=="Check-Out"))throw Error("Cohort/status constraint");
  const x=data[h][d];x.b[g]++;x.y[g]+=1-c;x.last=Math.max(x.last,s);retained++;
 }
 if(rows.length!==119390||retained!==21004)throw Error("source fingerprint/count mismatch");
 const testStart=toDay("2017-01-01"),valStart=toDay("2016-02-01"),calEnd=toDay("2015-09-30");
 const tariff=[2,4,8], fractions=[0,.25,.5,.75,1], methods=["count-pool","count-dow","adapt-pool","adapt-dow","hybrid-pool","hybrid-dow","label-pool","label-dow","legacy-pool","legacy-dow"];
 const sum=a=>a.reduce((s,x)=>s+x,0), avg=a=>sum(a)/a.length;
 const quant=(a,p)=>{const s=[...a].sort((a,b)=>a-b);return s[Math.floor((s.length-1)*p)]};
 function payoff(row,C,x){return Math.min(x,row.y[0])+Math.min(C-x,row.y[1]);}
 function allocation(scores,C){let a=0,b=0;for(let i=0;i<C;i++){if(scores[0][a]>=scores[1][b])a++;else b++;}return a;}
 function survival(n,p,C){const pm=new Float64Array(n+1);if(p===1)pm[n]=1;else if(p===0)pm[0]=1;else{pm[0]=(1-p)**n;for(let k=0;k<n;k++)pm[k+1]=pm[k]*(n-k)/(k+1)*p/(1-p);}const s=new Float64Array(C);let rem=0;for(let k=n;k>=1;k--){rem+=pm[k];if(k<=C)s[k-1]=rem;}return s;}
 function interval(arr,block,seed){let state=seed>>>0;function rng(){state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296;}const v=[];for(let i=0;i<2000;i++){let s=0,n=0;while(n<arr.length){let k=Math.floor(rng()*arr.length);for(let j=0;j<block&&n<arr.length;j++,n++)s+=arr[(k+j)%arr.length];}v.push(s/arr.length);}return [quant(v,.025),quant(v,.975)];}
 const output=[], daily=[], profile=[], identities=[], cohortSummary=[];
 for(let h=0;h<2;h++){
  const D=data[h],cal=D.slice(0,calEnd+1), cap0=[.25,.5,.75,.9].map(p=>quant(cal.map(x=>sum(x.y)),p)), caps=[...new Set(cap0)], maxC=Math.max(...caps);
  const baseRate=[0,1].map(g=>(sum(cal.map(x=>x.y[g]))+.5)/(sum(cal.map(x=>x.b[g]))+1));
  cohortSummary.push({hotel:hotels[h],records:sum(D.map(x=>sum(x.b))),completed:sum(D.map(x=>sum(x.y))),calibrationCaps:cap0,baseRate,validationDays:testStart-valStart,testDays:T-testStart,validationRecords:sum(D.slice(valStart,testStart).map(x=>sum(x.b))),testRecords:sum(D.slice(testStart).map(x=>sum(x.b)))});
  for(const cost of tariff){
   const designs=fractions.map(f=>{const rich=Math.floor(56*f/cost),cheap=56-cost*rich,n=cheap+rich;const marked=new Set(Array.from({length:rich},(_,j)=>Math.floor((j+.5)*n/rich)));if(marked.size!==rich||cheap+cost*rich!==56)throw Error("budget");return {f,rich,cheap,n,marked};});
   const vals=designs.map(()=>methods.map(()=>caps.map(()=>0)));
   const policies=designs.map(()=>methods.map(()=>caps.map(()=>[])));
   const legVals=methods.slice(-2).map(()=>caps.map(()=>0)),legTest=methods.slice(-2).map(()=>caps.map(()=>[]));
   for(let d=valStart;d<T;d++){
    const current=D[d],wd=dow(d),cut=d-35,decision=d-28;
    const history=designs.map(z=>Array.from({length:z.n},(_,i)=>({row:D[cut-z.n+1+i],t:cut-z.n+1+i,rich:z.marked.has(i)})));
    for(let i=0;i<history.length;i++)if(history[i].some(z=>z.row.last>decision||z.t>cut))throw Error("temporal leakage");
    function forecast(hist,m){
     const day=m.endsWith("dow"),mode=m.split("-")[0],scores=[new Float64Array(maxC),new Float64Array(maxC)];
     for(let g=0;g<2;g++){
      const weight=z=>day&&dow(z.t)===wd?4:1;let p=baseRate[g],num=25*p,den=25;
      if(mode==="adapt"||mode==="hybrid"||mode==="label"){for(const z of hist)if(z.rich){const w=weight(z);num+=w*z.row.y[g];den+=w*z.row.b[g];}p=num/den;}
      let denom=0;
      const using=mode==="legacy"?cal.map((row,t)=>({row,t,rich:true})):mode==="label"&&hist.some(z=>z.rich)?hist.filter(z=>z.rich):hist;
      const cached=new Map();
      for(const z of using){
       const w=weight(z);denom+=w;
       if(mode==="legacy"||(mode==="hybrid"||mode==="label")&&z.rich){for(let j=0;j<Math.min(maxC,z.row.y[g]);j++)scores[g][j]+=w;}
       else{let b=z.row.b[g];if(!cached.has(b))cached.set(b,survival(b,p,maxC));const s=cached.get(b);for(let j=0;j<maxC;j++)scores[g][j]+=w*s[j];}
      }
      for(let j=0;j<maxC;j++)scores[g][j]/=denom;
     }
     return scores;
    }
    for(let i=0;i<designs.length;i++){
     for(let m=0;m<methods.length-2;m++){
      const scores=forecast(history[i],methods[m]);for(let k=0;k<caps.length;k++){const a=allocation(scores,caps[k]),p=payoff(current,caps[k],a);if(d<testStart)vals[i][m][k]+=p;else policies[i][m][k].push(p);}
     }
    }
    for(let m=0;m<2;m++){const scores=forecast([],methods[m+methods.length-2]);for(let k=0;k<caps.length;k++){const p=payoff(current,caps[k],allocation(scores,caps[k]));if(d<testStart)legVals[m][k]+=p;else legTest[m][k].push(p);}}
   }
   for(let k=0;k<caps.length;k++){
    const C=caps[k],best=designs.map((z,i)=>{const candidates=vals[i].map((v,m)=>({v:v[k],m})).slice(0,-2);candidates.sort((a,b)=>b.v-a.v||a.m-b.m);return candidates[0]});
    const inc=2, choose=[...best].map((x,i)=>({...x,i})).sort((a,b)=>b.v-a.v||(a.i===inc?-1:b.i===inc?1:a.i-b.i))[0], li=legVals[0][k]>=legVals[1][k]?0:1;
    const incumbent=policies[inc][best[inc].m][k],candidate=policies[choose.i][choose.m][k],legacy=legTest[li][k],delta=candidate.map((x,i)=>x-incumbent[i]),oracle=D.slice(testStart).map(x=>Math.min(C,sum(x.y)));
    const block=Object.fromEntries([7,14,28].map(b=>[b,interval(delta,b,20261222+h*1000+cost*10+k+b)]));
    if(oracle.some((x,i)=>x<Math.max(incumbent[i],candidate[i],legacy[i])))throw Error("oracle ceiling");
    output.push({hotel:hotels[h],cost,capacity:C,primary:cost===4&&C===cap0[1],chosenFraction:designs[choose.i].f,chosenMethod:methods[choose.m],incumbentMethod:methods[best[inc].m],legacyMethod:methods[methods.length-2+li],validationGain:(choose.v-best[inc].v)/(testStart-valStart),testIncumbent:avg(incumbent),testCandidate:avg(candidate),testLegacy:avg(legacy),testOracle:avg(oracle),delta:avg(delta),block,designs:designs.map((z,i)=>({f:z.f,rich:z.rich,cheap:z.cheap,method:methods[best[i].m],validation:best[i].v/(testStart-valStart),test:avg(policies[i][best[i].m][k])}))});
    for(let i=0;i<delta.length;i++)daily.push({hotel:hotels[h],cost,capacity:C,date:date(testStart+i),incumbent:incumbent[i],candidate:candidate[i],legacy:legacy[i],oracle:oracle[i]});
   }
  }
  // Exact empirical value profile: F=weekday, G=complete outcome vector on held-out days.
  // This is a retrospective information ceiling, not a trained or deployable forecaster.
  const test=D.slice(testStart),maxima=[0,1].map(g=>Math.max(...test.map(x=>x.y[g]))),M=sum(maxima);
  let profileGain=Array(M+1).fill(0), pairGain=0;const dayGroups=Array.from({length:7},(_,w)=>test.filter((_,i)=>dow(testStart+i)===w));
  for(const group of dayGroups){const f=group.length/test.length;const z=group.map(x=>[...Array.from({length:maxima[0]},(_,j)=>+(x.y[0]>=j+1)),...Array.from({length:maxima[1]},(_,j)=>+(x.y[1]>=j+1))]);const mean=Array.from({length:M},(_,i)=>avg(z.map(a=>a[i])));const sorted=[...mean].sort((a,b)=>b-a);let s=0;
   for(let c=1;c<=M;c++){s+=sorted[c-1];const fine=avg(group.map(x=>Math.min(c,sum(x.y))));const diff=fine-s;if(diff<-1e-10)throw Error("Jensen");profileGain[c]+=f*diff;}
   for(let i=0;i<M;i++)for(let j=i+1;j<M;j++)pairGain+=f*.5*(avg(z.map(a=>Math.abs(a[i]-a[j])))-Math.abs(mean[i]-mean[j]));
  }
  const intGain=sum(profileGain.slice(1,M));if(Math.abs(intGain-pairGain)>1e-8||Math.abs(profileGain[M])>1e-8)throw Error("identity");
  identities.push({hotel:hotels[h],M,integratedGain:intGain,pairwiseGain:pairGain,error:Math.abs(intGain-pairGain),maxGain:Math.max(...profileGain),peakCapacity:profileGain.indexOf(Math.max(...profileGain))});
  for(let C=0;C<=M;C++)profile.push({hotel:hotels[h],capacity:C,perfectInfoCeiling:profileGain[C]});
 }
 const aggregation=data.flatMap((D,h)=>D.map((x,d)=>({hotel:hotels[h],date:date(d),onlineBooked:x.b[0],otherBooked:x.b[1],onlineCompleted:x.y[0],otherCompleted:x.y[1]})));
 return {sourceRows:rows.length,retained,excludedSingleNightInvalidGuests:bad,cohortSummary,output,daily,profile,identities,aggregation};
}
const raw=fs.readFileSync(process.argv[2],'utf8');const git=crypto.createHash('sha1').update('blob '+Buffer.byteLength(raw)+'\0').update(raw).digest('hex');if(git!=='1dabe01810f742e874a73346d2ae9f28d7e13327')throw Error('Source Git blob mismatch');
const res=runPilot(raw);const out=process.argv[3]||'research_v22/regenerated';fs.mkdirSync(out,{recursive:true});for(const [k,v] of Object.entries(res))fs.writeFileSync(path.join(out,k+'.json'),JSON.stringify(v,null,2)+'\n');console.log(JSON.stringify({retained:res.retained,primary:res.output.filter(r=>r.primary),identities:res.identities},null,2));
