#!/usr/bin/env node
'use strict';
const {parseArgs} = require('node:util');
const {execFileSync} = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const {convert} = require('../dataset/convert.cjs');
const {listMaps,resolveMap,packageMissions} = require('./maps.cjs');
const {withGame,usePolicy,checkFixture} = require('./browser.cjs');
const {play,schedule,scenario} = require('./match.cjs');

const help = 'node ml/selfplay/run.cjs --out DIR [--map Frimas | --package FILE.cpmap]\n'+
  '  --game DIR       Path to chokepoint-game or its dist build\n'+
  '  --variant ID     Team variant, defaults to the first one on the map\n'+
  '  --matches N      Independent seeds (default 3, use 3 or more for all splits)\n'+
  '  --rounds N       Rounds per seed (default 1, maximum 15)\n'+
  '  --seed N         Start searching for split-balanced seeds here (default 18)\n'+
  '  --policy MODE    ml (default) or scripted. --model PREFIX selects a custom export\n'+
  '  --bots PRESET    tactical (default) or classic\n'+
  '  --capture-only   Save archives without building a decision dataset\n'+
  '  --pilot          Also train, evaluate, export and try the export in a fresh match\n'+
  '  --epochs N       Pilot training epochs (default 3). --device cpu (default), auto or mps\n'+
  '  --list           List official or --package 5v5 missions';

function options(args) {
  const s={type:'string'}, b={type:'boolean'};
  const {values:v}=parseArgs({args,options:{game:s,map:s,package:s,variant:s,out:s,
    matches:s,rounds:s,seed:s,policy:s,model:s,bots:s,epochs:s,device:s,
    list:b,pilot:b,help:b,'capture-only':b}});
  if (v.help) return v;
  if (v.package!=null && v.map!=null) throw Error('Choose --map or --package');
  if (!v.list && !v.out?.trim()) throw Error('Pass --out with a fresh run directory');
  if (v.pilot && v['capture-only']) throw Error('Cannot train in capture-only mode');
  const opt=(key,choices)=>{
    const value=v[key]??choices[0];
    if (!choices.includes(value)) throw Error('Invalid --'+key+'. Choose '+choices.join(', '));
    return value;
  };
  const number=(k,def,min,max)=>{
    const n=Number(v[k]??def);
    if (!Number.isInteger(n) || n<min || n>max) throw Error('--'+k+' must be '+min+' to '+max);
    return n;
  };
  const policy=opt('policy',['ml','scripted']);
  if (v.model!=null && (!v.model.trim() || policy!=='ml')) throw Error('--model requires an ML policy prefix');
  const game=v.game || process.env.CHOKEPOINT_GAME || path.resolve(__dirname,'../../../chokepoint-game');
  return {...v,game,policy,bots:opt('bots',['tactical','classic']),device:opt('device',['cpu','auto','mps']),
    seed:number('seed',18,1,0xfffffffe),matches:number('matches',3,v.pilot?3:1,100000),
    rounds:number('rounds',1,1,15),epochs:number('epochs',3,1,10000)};
}

function write(file,data) {
  fs.writeFileSync(file,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
}

async function collect(o) {
  const folder=path.join(o.out,'rounds');
  return withGame(o.game,async session=>{
    const map=await resolveMap(session.page,o);
    const plan=schedule(map,o.seed,o.matches);
    const expected=o.model ? await usePolicy(session,o.model) : null;
    const report={map,chrome:session.version,bots:o.bots,controller:o.policy,plan,matches:[]};
    fs.mkdirSync(folder);
    write(path.join(o.out,'plan.json'),{...report,matches:undefined});
    console.log('Recording',map.name,map.variant,'with',o.policy,'control');
    for (const match of plan) {
      const result=await play(session,map,match,o,expected,folder);
      report.matches.push(result);
      write(path.join(folder,match.seed+'.json'),result);
      console.log(match.split,'seed',match.seed,'rounds',result.rounds.length,
        'frames',result.rounds.reduce((a,b)=>a+b.frames,0));
    }
    if (!o['capture-only']) {
      const files=report.matches.flatMap(m=>m.rounds.map(r=>path.join(folder,r.archive)));
      const data=convert(files,path.join(o.out,'all'));
      report.dataset={rows:data.rows,splits:data.splits,sha256:data.sha256};
      console.log('Decisions',data.splits);
    }
    write(path.join(o.out,'collection.json'),report);
    return report;
  });
}

function python(module,...args) {
  const stdout=execFileSync('python3',['-B','-m',module,...args],{
    stdio:['ignore','pipe','inherit'],encoding:'utf8',maxBuffer:16*1024*1024
  });
  return JSON.parse(stdout);
}

async function pilot(o,report) {
  const file=name=>path.join(o.out,name);
  const data=file('all'), checkpoint=file('train/best.pt');
  const trained=python('ml.training','train',data,'--device',o.device,
    '--epochs',String(o.epochs),'--out',file('train'));
  if (trained.selection!=='validation_loss') throw Error('No usable validation rows');
  const test=python('ml.training','evaluate',data,'--checkpoint',checkpoint,
    '--device',o.device,'--split','test','--out',file('test.json'));
  const model=python('ml.training.export','--checkpoint',checkpoint,
    '--out',file('export/policy'),'--fixture',file('export/vectors.json'));
  console.log('Exported epoch',model.epoch,'test loss',test.metrics.loss,'SHA-256',model.sha256);

  // A fresh browser ensures no cached model from collection can pass verification.
  const verification=await withGame(o.game,async session=>{
    const map=await resolveMap(session.page,o);
    if (map.id!==report.map.id || map.hash!==report.map.hash || map.variant!==report.map.variant)
      throw Error('The selected map changed during training');
    const hash=await usePolicy(session,file('export/policy'));
    const seed=report.plan.at(-1).seed % 0xffffffff + 1;
    const result=await play(session,map,scenario(map,seed),{...o,rounds:1,policy:'ml'},hash);
    if (result.build!==report.matches[0].build) throw Error('The official build changed during training');
    const parity=await checkFixture(session.page,file('export/vectors.json'));
    return {result,parity};
  });
  const summary={map:report.map,dataset:report.dataset,training:trained,model,
    test:{rows:test.data.rows,loss:test.metrics.loss,baselineLoss:test.baseline.loss},verification};
  write(file('pilot.json'),summary);
  console.log('Browser verified',verification.result.predictions,'predictions,',
    verification.result.applied,'commands applied. See',file('pilot.json'));
}

async function run(o) {
  if (o.help) return console.log(help);
  if (o.list) return withGame(o.game,async ({page})=>{
    const maps=o.package ? await packageMissions(page,o.package) : await listMaps(page);
    if (!maps.length) throw Error('This package has no supported 5v5 missions');
    for (const m of maps) console.log([m.id,m.variant,m.mode,m.name].join('\t'));
  });
  fs.mkdirSync(path.dirname(o.out),{recursive:true});
  fs.mkdirSync(o.out,{mode:0o700});
  const report=await collect(o);
  if (o.pilot) await pilot(o,report);
}

if (require.main===module) {
  Promise.resolve().then(()=>run(options(process.argv.slice(2)))).catch(e=>{
    console.error(e.stack);process.exitCode=1;
  });
}
module.exports={options,run};
