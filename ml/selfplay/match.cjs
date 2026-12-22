'use strict';
const fs = require('node:fs');
const path = require('node:path');
const {gzipSync,gunzipSync} = require('node:zlib');
const {splitFor} = require('../dataset/convert.cjs');

// Give identical scenarios the same split across builds, policies and sessions.
// Search for whole matches in the desired buckets, never split individual rows.
function scenario(map,seed) {
  const matchId = ['cpml-v1',map.hash || map.id,map.variant,map.mode,seed].join(':');
  return {seed,matchId,split:splitFor(matchId)};
}

function schedule(map,first,count) {
  if (count < 3) return Array.from({length:count},(_,i)=>scenario(map,first+i));
  const held = Math.max(1,Math.floor(count/10));
  const needed = {train:count-2*held,validation:held,test:held};
  const matches = [];
  for (let seed=first; matches.length<count; seed++) {
    if (seed>0xffffffff) throw Error('Choose a smaller starting seed');
    const next = scenario(map,seed);
    if (needed[next.split]) {
      needed[next.split]--;
      matches.push(next);
    }
  }
  return matches;
}

async function start(session,map,match,{policy,bots},expectedHash,record) {
  const {page,base,errors} = session;
  const params = new URLSearchParams({map:map.id,variant:map.variant,seed:match.seed,
    spectator:1,manual:1,dbg:1,q:'low',rules:'chokepoint',bots,policy});
  await page.evaluate(record => {
    localStorage.setItem('chokepoint.record.bots.v1',record?'1':'0');
  },record);
  await page.goto(base+'/chokepoint.html?'+params,{waitUntil:'domcontentloaded'});
  await page.waitForFunction(()=>window.__fatal || window.__spectator?.state().active);
  const initial = await page.evaluate(async()=>{
    if (window.__fatal) throw Error(window.__fatal);
    const view = window.__spectator;
    view.manual(true);
    view.draw();
    await view.ready();
    const state = view.state();
    return {mode:state.gameMode,players:state.roster.length,build:window.CPGameplayBuild,
      hash:window.__CHOKEPOINT_MAP.hash,diagnostics:window.__G.botPolicy.diagnostics()};
  });
  if (errors.length) throw Error(errors.join('\n'));
  if (initial.players!==10 || initial.mode!==map.mode || initial.hash!==map.hash)
    throw Error('Unexpected live roster, objective or package fingerprint');
  const d = initial.diagnostics;
  if (d.error || d.mode!==policy || (policy==='ml' && d.seats?.length!==10) ||
      (expectedHash && d.model!==expectedHash))
    throw Error('Failed to activate requested policy: '+JSON.stringify(d));
  return initial;
}

// Run the real engine through its manual 60 Hz spectator clock. Give the
// recorder time to commit IndexedDB chunks, even on fast simulation hosts.
async function playRound(page,number,record) {
  return page.evaluate(async ({number,record})=>{
    const view=window.__spectator, g=window.__G;
    for (let seconds=0;seconds<300;seconds++) {
      view.step(60);
      const s=view.state();
      if (window.__errors?.length || Object.values(g.matchQA.errors).some(Boolean))
        throw Error('Simulation failed: '+JSON.stringify([window.__errors,g.matchQA.errors]));
      if (s.round>number) throw Error('Missed the end of round '+number);
      if (s.round===number && s.phase==='roundEnd') {
        const {winner,reason} = g.matchRounds.state;
        if (!['OPS','MRC'].includes(winner)) throw Error('Missing round winner');
        let meta;
        if (record) {
          await g.botPolicy.finish('round');
          meta=(await CPGameplayStore.list()).find(m=>m.kind==='bots' && m.round===number);
          if (!meta?.complete || meta.end!=='round' || meta.botCount!==10)
            throw Error('Incomplete or missing ten-bot recording');
        }
        return {number, winner, reason, meta, diagnostics:g.botPolicy.diagnostics()};
      }
      await new Promise(resolve=>setTimeout(resolve,record ? 12 : 0));
    }
    throw Error('No result after 300 simulated seconds');
  },{number,record});
}

async function saveArchive(page,meta,match,map,policy,folder) {
  const base64=await page.evaluate(async id=>{
    const file=await CPGameplayStore.exportFile(id);
    return new Promise((resolve,reject)=>{
      const reader=new FileReader();
      reader.onerror=()=>reject(reader.error);
      reader.onload=()=>resolve(reader.result.split(',')[1]);
      reader.readAsDataURL(file);
    });
  },meta.id);
  const bytes=Buffer.from(base64,'base64');
  const raw=bytes[0]===31 ? gunzipSync(bytes) : bytes;
  const archive=JSON.parse(raw.toString('utf8'));
  const m=archive.meta;
  if (m.seed!==match.seed || m.map!==map.id || m.variant!==map.variant || m.mapHash!==map.hash ||
      m.mode!==map.mode || m.frameCount!==archive.frames.length || (m.model||'scripted')!==policy)
    throw Error('Recording does not match the requested match');
  const ids = new Set(archive.frames[0].seats.map(s=>s.id));
  if (ids.size!==10) throw Error('Expected ten initial player tracks');
  m.matchId=match.matchId;
  m.selfplay={hz:60,generation:0,temperature:0,exploration:0,
    participants:Object.fromEntries([...ids].map(id=>[id,{policy,opponent:policy}]))};
  const file=path.join(folder,match.seed+'-r'+m.round+'.json.gz');
  fs.writeFileSync(file,gzipSync(JSON.stringify(archive),{level:2}),{flag:'wx'});
  await page.evaluate(id=>CPGameplayStore.remove(id),meta.id);
  return path.basename(file);
}

async function play(session,map,match,options,expectedHash,folder) {
  const record=Boolean(folder);
  const first=await start(session,map,match,options,expectedHash,record);
  const policy=first.diagnostics.model || 'scripted';
  const rounds=[];
  for (let n=1;n<=options.rounds;n++) {
    const {meta,diagnostics:d,...result}=await playRound(session.page,n,record);
    if (d.error || d.mode!==options.policy || (options.policy==='ml' && (d.model!==policy || !d.predictions)))
      throw Error('Policy failed during play: '+JSON.stringify(d));
    if (session.errors.length) throw Error(session.errors.join('\n'));
    if (record) {
      result.archive=await saveArchive(session.page,meta,match,map,policy,folder);
      result.frames=meta.frameCount;
    }
    rounds.push(result);
    const {predictions,applied,postPlantApplied,backend}=d;
    if (n===options.rounds) return {...match,build:first.build,policy,rounds,predictions,applied,postPlantApplied,backend};
  }
}

module.exports={scenario,schedule,start,saveArchive,play};
