// Node.js, no dependencies. Run: node theory_checks.mjs
function validateTheory(){
let seed=20261222; const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
const top=(a,c)=>a.slice().sort((x,y)=>y-x).slice(0,c).reduce((s,x)=>s+x,0);
const dot=(a,w)=>a.reduce((s,x,i)=>s+x*w[i],0);
const maxErrors={swap:0,tower:0,integrated:0,withinClass:0};let checks=0,minGain=Infinity;
for(let trial=0;trial<1000;trial++){
const sizes=Array.from({length:2+Math.floor(rng()*4)},()=>1+Math.floor(rng()*5));
const cls=sizes.flatMap((n,g)=>Array(n).fill(g));const M=cls.length;
const values=sizes.map(()=>.1+10*rng());
const K=2+Math.floor(rng()*5), weights=Array.from({length:K},()=>.1+rng());const sw=weights.reduce((a,b)=>a+b);weights.forEach((v,i)=>weights[i]=v/sw);
const fine=Array.from({length:K},()=>sizes.flatMap((n,g)=>Array.from({length:n},()=>rng()*values[g]).sort((a,b)=>b-a)));
const coarse=Array.from({length:M},(_,i)=>dot(fine.map(x=>x[i]),weights));
let sumGain=0,pairs=0;
for(let c=1;c<M;c++){
const chosen=Array.from({length:M},(_,i)=>i).sort((a,b)=>coarse[b]-coarse[a]||a-b).slice(0,c);const set=new Set(chosen);
const gain=dot(fine.map(x=>top(x,c)),weights)-top(coarse,c);minGain=Math.min(minGain,gain);sumGain+=gain;
const swap=dot(fine.map(x=>{const b=chosen.map(i=>x[i]).sort((a,b)=>a-b);const a=x.filter((v,i)=>!set.has(i)).sort((a,b)=>b-a);const s=Array.from({length:Math.min(a.length,b.length)},(_,r)=>Math.max(0,a[r]-b[r])).reduce((u,v)=>u+v,0);maxErrors.swap=Math.max(maxErrors.swap,Math.abs(s-(top(x,c)-chosen.reduce((u,i)=>u+x[i],0))));return s}),weights);
maxErrors.tower=Math.max(maxErrors.tower,Math.abs(swap-gain));checks++;
}
for(let i=0;i<M;i++)for(let j=i+1;j<M;j++){const v=.5*(dot(fine.map(x=>Math.abs(x[i]-x[j])),weights)-Math.abs(coarse[i]-coarse[j]));pairs+=v;if(cls[i]===cls[j])maxErrors.withinClass=Math.max(maxErrors.withinClass,Math.abs(v))}
maxErrors.integrated=Math.max(maxErrors.integrated,Math.abs(sumGain-pairs));
}
if(Object.values(maxErrors).some(x=>x>1e-9)||minGain< -1e-9)throw Error("identity check failed");
return {seed:20261222,trials:1000,capacityChecks:checks,maxErrors,minGain};
}
console.log(JSON.stringify(validateTheory(),null,2));
