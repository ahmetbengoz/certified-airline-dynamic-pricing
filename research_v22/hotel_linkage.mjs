// Run from repository root: node research_v22/hotel_linkage.mjs research_v22/results/daily_booking_counts.csv
import fs from 'node:fs';
function hotelLinkage(raw){
 const rows=raw.trim().split(/\r?\n/).slice(1).map(l=>{let [h,d,b0,b1,y0,y1]=l.split(",");return {hotel:JSON.parse(h),date:JSON.parse(d),y:[+y0,+y1]}});
 const sum=x=>x.reduce((s,v)=>s+v,0),mean=x=>sum(x)/x.length,quant=(x,p)=>x.slice().sort((a,b)=>a-b)[Math.floor((x.length-1)*p)];const out=[];
 for(const hotel of ["Resort Hotel","City Hotel"]){
  const cal=rows.filter(r=>r.hotel===hotel&&r.date<="2015-09-30"),test=rows.filter(r=>r.hotel===hotel&&r.date>="2017-01-01");
  const caps=[...new Set([.25,.5,.75,.9].map(p=>quant(cal.map(r=>sum(r.y)),p)))];
  for(const C of caps){
   let lo=0,hi=0,truth=0;
   for(let d=0;d<7;d++){
    const a=test.filter(r=>new Date(r.date+"T00:00:00Z").getUTCDay()===d);const w=a.length/test.length;
    const u=a.map(r=>r.y[0]).sort((a,b)=>a-b),v=a.map(r=>r.y[1]).sort((a,b)=>a-b);
    const tails=[...Array.from({length:C},(_,j)=>mean(u.map(x=>+(x>=j+1)))),...Array.from({length:C},(_,j)=>mean(v.map(x=>+(x>=j+1))))].sort((a,b)=>b-a);const base=sum(tails.slice(0,C));
    const actual=mean(a.map(r=>Math.min(C,sum(r.y))))-base;
    const lower=mean(u.map((x,i)=>Math.min(C,x+v[i])))-base;
    const upper=mean(u.map((x,i)=>Math.min(C,x+v[v.length-i-1])))-base;
    if(Math.abs(lower)>1e-8||actual<lower-1e-8||actual>upper+1e-8)throw Error("bounds");
    lo+=w*lower;hi+=w*upper;truth+=w*actual;
   }
   out.push({hotel,days:test.length,capacity:C,lower:lo,upper:hi,observedJoint:truth});
  }
 }
 return out;
}
console.log(JSON.stringify(hotelLinkage(fs.readFileSync(process.argv[2],'utf8')),null,2));
