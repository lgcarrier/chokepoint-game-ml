const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {gzipSync} = require('node:zlib');
const {execFileSync} = require('node:child_process');
const {convert,splitFor} = require('../ml/dataset/convert.cjs');

const work = fs.mkdtempSync(path.join(os.tmpdir(),'chokepoint-dataset-'));
const write = (name,data) => {
  const file=path.join(work,name), json=JSON.stringify(data);
  fs.writeFileSync(file,name.endsWith('.gz') ? gzipSync(json) : json);
  return file;
};
const close = (a,b) => assert.ok(Math.abs(a-b)<1e-6,`${a} != ${b}`);
const prefix = path.join(work,'converted');

function human(matchId='round-demo-1',round=1,n=8,dt=1/64) {
  const meta={version:1,complete:true,build:'test',matchId,id:'local',createdAt:17,
    map:'frontenac',variant:'defusal',mapName:'Frimas',mode:'defusal',rules:'chokepoint',team:'OPS',vip:false,
    style:'vintage',bots:'tactical',hour:null,layer:null,seed:713,round,frameCount:n,duration:n*dt};
  const pose={pos:[0,0,0],vel:[1,0,0],yaw:0,pitch:0,grounded:true,crouched:false,
    duckTime:0,weapon:'kestrel_m4',ammo:20,reserve:90,health:100,armor:100};
  const frames=Array.from({length:n},(_,i)=>({
    i,dt,gap:!i,t:i*dt,wall:1000+1000*i*dt,
    obs:{clock:10+i*dt,remaining:95-i*dt,phase:'live',
      self:{...structuredClone(pose),health:100-i,inventory:['kestrel_m4'],grenades:{},
        ads:0,scope:0,burst:false,silenced:false,recoil:[0,0],reloading:false,canFire:true},
      senses:{clearance:[-1,2,3,4,5,6,7,8,4],visible:[],memory:[],heard:[],objective:{using:null}}},
    action:{right:1,forward:0,look:[0,0],yaw:.01*(i+1),pitch:-.02,
      held:[],pressed:i===2 ? ['jump','fire','reload'] : [],
      released:i===2 ? ['jump','fire','reload'] : [],commands:[]},
    events:[],result:structuredClone(pose),
    replay:{actors:[],item:pose.weapon,view:[0,1,0,0,0,0,74]}
  }));
  return {meta,frames};
}

function bots() {
  const {meta,frames}=human();
  meta.kind='bots';
  return {meta,frames:frames.map(({i,t,dt,gap,obs,action,result})=>{
    const a={id:'OPS-1',team:'OPS',source:'native',obs,action,events:[],result};
    a.obs.nav={yaw:1,distance:5,deltaY:2};
    const b={...structuredClone(a),id:'MRC-4',team:'MRC',source:i<4?'native':'model'};
    if (i===7) {
      a.action=null;
      a.result.health=0;
      a.events.push({type:'damage',amount:36,player:a.id,attacker:b.id,at:t+.002},
        {type:'death',player:a.id,attacker:b.id,at:t+.002});
      b.events=structuredClone(a.events);
    }
    return {i,t,dt,gap,seats:i===1?[a]:[a,b]};
  })};
}

try {
  const demo=human(), second=human(demo.meta.matchId,2,3,.04), validation=human('round-demo-0');
  const train=demo.meta.matchId;
  assert.equal(splitFor(train),'train');
  assert.equal(splitFor(validation.meta.matchId),'validation');
  assert.equal(splitFor('round-demo-13'),'test');
  demo.frames[0].events=[
    {type:'damage',attacker:'human',player:'MRC-2',amount:60},
    {type:'death',attacker:'human',player:'MRC-2'},
    {type:'death',attacker:'OPS-1',player:'MRC-1'}
  ];
  demo.frames[0].obs.senses.visible=[{kind:'enemy',slot:4,yaw:.2,pitch:0,distance:10}];
  Object.assign(demo.frames[4].obs.self,{grounded:false,canFire:false,reserve:0});
  second.frames[1].action.pressed=['jump'];
  second.frames[2].action.pressed=['walk','crouch'];
  second.frames[2].action.right=-1;
  second.frames[2].action.commands=[{kind:'switch',value:'combat_knife'}];
  second.frames[1].events=[{type:'fire',at:.08}];
  validation.frames[2].result.health=0;
  validation.frames[5].gap=true;
  validation.frames[5].action.held=['interact'];
  const files=[write('human.json.gz',demo),write('round2.json',second),
    write('bots.json.gz',bots()),write('holdout.json',validation)];
  const summary=JSON.parse(execFileSync(process.execPath,[require.resolve('../ml/dataset/convert.cjs'),
    '--out',prefix,'--mirror',...files],{encoding:'utf8'}));
  const meta=JSON.parse(fs.readFileSync(prefix+'.meta.json','utf8'));
  const data=fs.readFileSync(prefix+'.bin');
  assert.equal(summary.rows,meta.rows);
  assert.equal(data.length,meta.rows*200);
  assert.equal(meta.columns.length,50);
  assert.equal(meta.observations.length,36);
  assert.equal(meta.actions.length,9);
  assert.equal(meta.splits.validation,3);
  const row=index=>Array.from({length:50},(_,i)=>data.readFloatLE(index*200+i*4));
  const segments=meta.segments;
  assert.ok(segments.every(s=>s.matchId===train ? s.mirrored && s.split==='train' : !s.mirrored));
  assert.equal(segments[0].rows,2);
  const [first,next,reflected]=[0,1,2].map(row);
  assert.deepEqual(first.slice(36,43),[0,1,0,1,0,1,1]);
  close(first[43],.1); close(first[44],-.08); close(next[43],.26);
  assert.equal(first[47],511);
  assert.equal(next[47],511-8-32-64);
  assert.equal(first[45]>>14,0); // human waypoint unknown
  assert.equal(first[27],1);
  close(reflected[28],-first[28]); close(reflected[1],-first[1]);
  assert.equal(reflected[37],-1);
  close(reflected[43],-.1); close(reflected[44],-.08);
  assert.equal(first[46]&1,0);
  assert.equal(reflected[46]&1,1);
  assert.equal(reflected[46]&(1<<8),0);
  close(reflected[18],.5);
  assert.deepEqual(segments[0].metrics,{kill:1,death:0,damageDealt:60,damageTaken:0,fire:0});
  assert.equal(segments[1].rows,2);
  const t0=row(segments[1].start), t1=row(segments[1].start+1);
  close(t0[5],1); close(t1[5],.99); // .04 s observed, .08 s still in the future
  close(t0[43],.03); close(t1[43],.03);
  close(t1[48],.0575);
  assert.equal(t0[37],1); assert.equal(t1[37],-1);
  assert.equal(t0[39],1); assert.equal(t1[39],0);
  assert.equal(t1[38],1); assert.equal(t1[40],1);
  assert.equal(segments[1].events[0].row,1);
  assert.equal(t1[47],511-32-64);
  assert.deepEqual(segments[1].weaponGroups,[{row:0,category:'Rifle'}]);
  assert.equal(meta.trainActions.right.counts[0],meta.trainActions.right.counts[2]);
  assert.equal(meta.trainActions.walk.counts[1],2);
  // The live policy must select the same causal frame at a decision boundary
  // that falls between two native updates. Compare both values and masks.
  const encoder=require('../ml/dataset/observations.cjs');
  const state=encoder.createState();
  const unpack=row=>Array.from({length:36},(_,i)=>(row[i<18?45:46]>>(i%18))&1);
  for (const [i,rowData] of [t0,t1].entries()) {
    const frame=second.frames[i];
    const live=encoder.encode(frame.obs,state,frame.t);
    assert.deepEqual([...live.values],rowData.slice(0,36));
    assert.deepEqual([...live.mask],unpack(rowData));
  }
  close(first[6],20/30); // magazine size from the game snapshot
  assert.equal(first[12],1);
  assert.equal(segments[0].mapName,'Frimas');
  assert.equal(segments[0].variant,'defusal');
  const a=segments.find(s=>s.actor==='OPS-1'), b=segments.filter(s=>s.actor==='MRC-4');
  assert.equal(row(a.start)[45]>>14,15);
  assert.equal(a.metrics.death,1); assert.equal(a.metrics.damageTaken,36);
  assert.equal(a.events[1].row,1); close(a.events[1].t,7/64+.002);
  assert.deepEqual(b.map(s=>s.source),['native','native','model']);
  assert.equal(b[2].metrics.kill,1); assert.equal(b[2].metrics.damageDealt,36);
  assert.equal(row(segments.at(-1).start)[47],0);
  close(meta.trainContextCounts.reduce((n,count,i)=>n+count*meta.trainContextWeights[i],0),meta.splits.train);

  // Only one seat gets the plant event. Neither side should learn from the
  // plant tick itself, a hidden contact, or a totally unplanted round.
  const plant=bots();
  plant.frames[1].seats.push(structuredClone(plant.frames[0].seats[1]));
  for (const f of plant.frames) for (const seat of f.seats) {
    seat.source='native';
    seat.obs.senses.visible=[{kind:'enemy',slot:'x',yaw:.2,pitch:0,distance:10,age:0}];
  }
  plant.frames[3].seats[1].events.push({type:'planted',player:'MRC-4',at:4/64});
  const after=prefix+'-after';
  const duels=convert([write('plant.json',plant)],after,{postPlant:true});
  assert.equal(duels.postPlant,true);
  assert.equal(duels.segments.length,2);
  const packed=fs.readFileSync(after+'.bin');
  for(const seg of duels.segments) {
    assert.equal(seg.plantedAt,4/64);
    assert.equal(packed.readFloatLE(seg.start*200+47*4),0);
    assert.ok(packed.readFloatLE((seg.start+1)*200+47*4)>0);
  }
  plant.frames[4].seats[0].obs.senses.visible=[];
  plant.frames[4].seats[1].obs.self.grounded=false;
  const skipped=convert([write('non-contact.json',plant)],after+'-skip',{postPlant:true});
  assert.ok(skipped.trainContextCounts.every(n=>!n));
  assert.throws(()=>convert([files[2]],after+'-empty',{postPlant:true}),/No decisions/);

  // A manual browser step is 1/60 s. The training grid is still 16 Hz.
  const fixed=structuredClone(plant);
  fixed.meta.duration=fixed.frames.length/60;
  for (const [i,f] of fixed.frames.entries()) {
    f.t=i/60;
    f.dt=1/60;
    for (const seat of f.seats) {
      for (const e of seat.events) e.at=(i+1)/60;
      seat.obs.senses.visible=[{kind:'enemy',slot:'x',yaw:.2,pitch:0,distance:10,age:0}];
      seat.obs.self.grounded=true;
      seat.action ??= fixed.frames[0].seats[0].action;
    }
  }
  fixed.frames[2].seats[0].obs.senses.visible=[];
  const post60=convert([write('plant60.json',fixed)],after+'-60',{postPlant:true});
  const aligned=fs.readFileSync(after+'-60.bin');
  for(const seg of post60.segments) {
    close(seg.plantedAt,4/60);
    assert.equal(aligned.readFloatLE((seg.start+1)*200+47*4),0);
    assert.ok(aligned.readFloatLE((seg.start+2)*200+47*4)>0);
  }

  // Legacy human clips omit both settings. Custom rosters and takeovers
  // must pass the same checks as the game before conversion.
  const custom=human();
  const convertCustom=()=>convert([write('custom.json',custom)],prefix+'-custom');
  for (const teamSizes of [null,{OPS:1},{OPS:0,MRC:5},{OPS:1,MRC:6},
    {OPS:1.5,MRC:2},{OPS:1,MRC:2,other:3}]) {
    custom.meta.teamSizes=teamSizes;
    assert.throws(convertCustom,/Unsupported recording/);
  }
  custom.meta.teamSizes={OPS:1,MRC:5};
  custom.meta.takeover='true';
  assert.throws(convertCustom,/Unsupported recording/);
  for (const takeover of [false,true]) {
    custom.meta.takeover=takeover;
    const output=convert([write('custom.json',custom)],prefix+'-roster-'+takeover);
    assert.equal(output.segments[0].source,'human');
  }

  // Preserve a community package's exact identity in every segment. The
  // path supplied to the runner never belongs in the training manifest.
  const community=bots();
  const tags={map:'mod-example',variant:'defusal',mapName:'Example',mapHash:'a'.repeat(64),
    mapVersion:'2.0.0',model:'b'.repeat(64),postPlantModel:'b'.repeat(64)};
  Object.assign(community.meta,tags,{path:'/private/unshared.cpmap'});
  const imported=convert([write('community.json',community)],prefix+'-community');
  for (const segment of imported.segments) {
    for (const [k,v] of Object.entries(tags)) assert.equal(segment[k],v);
    assert(!Object.hasOwn(segment,'path'));
  }
  assert.deepEqual(imported.segments.map(s=>s.source),['native','native','native','model']);
  for (const key of ['mapHash','mapVersion','model','variant']) {
    const broken=structuredClone(community);
    broken.meta[key]='invalid!';
    assert.throws(()=>convert([write('broken.json',broken)],prefix+'-broken'),/metadata/);
  }
  const communityHuman=human();
  Object.assign(communityHuman.meta,tags);
  const importedHuman=convert([write('human-community.json.gz',communityHuman)],prefix+'-community-human');
  assert.equal(importedHuman.segments[0].mapHash,tags.mapHash);
  assert.equal(importedHuman.segments[0].source,'human');

  // The model can hand control back to native logic. Assigning a model to
  // the seat still keeps separate native and model action histories.
  const generated=structuredClone(community);
  generated.meta.selfplay={generation:0,hz:60,exploration:0,temperature:0,participants:{
    'OPS-1':{policy:'scripted',opponent:tags.model},'MRC-4':{policy:tags.model,opponent:'scripted'}}};
  for (const f of generated.frames) {
    f.t=f.i/60;
    f.dt=1/60;
    for (const seat of f.seats) for (const event of seat.events) event.at=f.t+.002;
  }
  generated.meta.duration=generated.frames.length/60;
  const recorded=convert([write('generated.json.gz',generated)],prefix+'-generated');
  const hybrid=recorded.segments.filter(seg=>seg.actor==='MRC-4');
  assert.deepEqual(hybrid.map(seg=>seg.source),['native','native','model']);
  assert.ok(hybrid.every(seg=>seg.policy===tags.model && seg.simulationHz===60 && seg.opponent==='scripted'));
  generated.meta.selfplay.participants['MRC-4'].policy='scripted';
  assert.throws(()=>convert([write('invalid-policy.json',generated)],prefix+'-invalid-policy'),/self-play/);

  // Re-import can change a recorder id. It must never change split or allow a
  // second copy of the same view of this round. Ignore privileged replay data.
  const clone=structuredClone(demo);
  clone.meta.id='imported';
  clone.frames[0].replay.actors=[[80,123,0,0,1,0,null,0]];
  clone.frames[0].obs.senses.radar=[{x:80,y:123}];
  clone.frames[0].result.health=12;
  clone.frames[0].events=[];
  const copy=write('imported.json',clone);
  const copyMeta=convert([copy],prefix+'-copy');
  assert.equal(copyMeta.segments[0].split,segments[0].split);
  assert.deepEqual(fs.readFileSync(prefix+'-copy.bin'),data.subarray(0,400));
  assert.throws(()=>convert([files[0],copy],prefix+'-bad'),/Duplicate/);
  assert.ok(!fs.existsSync(prefix+'-bad.bin'));
  assert.throws(()=>convert([copy],prefix),/Output exists/);
  const invalid=bots();
  invalid.frames[0].seats.push(invalid.frames[0].seats[0]);
  assert.throws(()=>convert([write('bad.json',invalid)],prefix+'-bad'),/Duplicate/);
  invalid.frames[0].seats.pop();
  invalid.frames[1].t+=.5;
  assert.throws(()=>convert([write('bad.json',invalid)],prefix+'-bad'),/timeline/);
  clone.meta.complete=false;
  const partial=write('partial.json',clone);
  assert.throws(()=>convert([partial],prefix+'-bad'),/Incomplete/);
  assert.equal(convert([partial],prefix+'-partial',{allowPartial:true}).segments[0].complete,false);
  clone.frames[1].replay.view=null;
  assert.throws(()=>convert([write('bad.json',clone)],prefix+'-bad',{allowPartial:true}),/Invalid recording frame/);

  const loader=path.resolve(__dirname,'../ml/dataset');
  execFileSync('python3',['-B','-c',`
from dataset import Dataset
import sys
with Dataset(sys.argv[1]) as d:
    rows = list(d.samples())
    assert len(rows) == d.meta["rows"]
    assert len(rows[0]["obs"]) == len(rows[0]["feature_mask"]) == 144
    assert rows[0]["history_mask"] == (0, 0, 0, 1)
    assert rows[1]["history_mask"] == (0, 0, 1, 1)
    assert rows[1]["obs"][-72:-36] == rows[0]["obs"][-36:]
    assert rows[2]["mirrored"] and rows[2]["history_mask"] == rows[0]["history_mask"]
    assert rows[1]["action_mask"] == (1, 1, 1, 0, 1, 0, 0, 1, 1)
    assert all(x["history_mask"] == (0,0,0,1) for x in d.samples("validation"))
    assert rows[-1]["weight"] == 0
    assert not list(d.samples("test"))
`,prefix],{cwd:loader});
  data[0]^=1;
  fs.writeFileSync(prefix+'.bin',data);
  assert.throws(()=>execFileSync('python3',['-B','dataset.py',prefix],{cwd:loader,stdio:'pipe'}),/digest mismatch/);
  console.log('ML dataset tests passed');
} finally {
  fs.rmSync(work,{recursive:true,force:true});
}
