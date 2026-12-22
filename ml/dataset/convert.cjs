#!/usr/bin/env node
// Offline conversion reads immutable exports and the bundled observation contract.
const fs = require('node:fs');
const path = require('node:path');
const {gunzipSync} = require('node:zlib');
const {createHash} = require('node:crypto');
const {parseArgs} = require('node:util');
const guns = require('./guns.cjs');
const encoder = require('./observations.cjs');
const validateHuman = require('./validate.cjs');

const HZ = 16, STEP = 1/HZ, EPS = 1e-8;
const MAX_BYTES = 480*1024*1024;
const actions = ['forward','right','crouch','jump','walk','fire','reload','yaw','pitch'];
const contexts = ['travel','combat','peek','retreat','handling','objective'];
const columns = [...encoder.fields,...actions,'obsMaskLo','obsMaskHi','actionMask','dt','context'];
const rowBytes = columns.length*4;
const finite = Number.isFinite;
const vector = (v,n) => Array.isArray(v) && v.length===n && v.every(finite);
const team = s => ['OPS','MRC'].includes(s);

function splitFor(matchId) {
  const bucket = createHash('sha256').update(matchId).digest().readUInt32BE(0)%100;
  return bucket < 80 ? 'train' : bucket < 90 ? 'validation' : 'test';
}

function read(file) {
  if (fs.statSync(file).size>MAX_BYTES) throw Error('Archive exceeds 480 MiB');
  const bytes = fs.readFileSync(file);
  const raw = bytes[0]===31 && bytes[1]===139 ? gunzipSync(bytes,{maxOutputLength:MAX_BYTES}) : bytes;
  return JSON.parse(raw.toString('utf8'));
}

function checkSeat(seat,frame) {
  const {obs,action:a,result,events} = seat, s=obs?.self, senses=obs?.senses, nav=obs?.nav;
  if (!s || !vector(s.pos,3) || !vector(s.vel,3) || !vector(s.recoil,2) ||
      ![s.yaw,s.pitch,s.health,s.ammo,s.reserve,s.ads,result?.health].every(finite) ||
      ![s.grounded,s.crouched,s.reloading,s.canFire].every(v=>typeof v==='boolean') ||
      !(s.weapon===null || typeof s.weapon==='string') || !vector(senses?.clearance,9) ||
      (nav!=null && (![nav.yaw,nav.distance,nav.deltaY].every(finite) || nav.distance<0)) ||
      !Array.isArray(events) || events.length>512 ||
      !events.every(e=>typeof e?.type==='string' && (e.at==null || finite(e.at) &&
        e.at>=frame.t-EPS && e.at<=frame.t+frame.dt+EPS) &&
        (e.type!=='damage' || finite(e.amount) && e.amount>=0)))
    throw Error('Invalid observation or outcome');
  for (const key of ['visible','memory','heard']) {
    const list=senses[key];
    if (list==null) continue;
    if (!Array.isArray(list) || list.length>32 || !list.every(c=>c && (key==='memory' || finite(c.yaw)) &&
        (key!=='visible' || finite(c.pitch) && finite(c.distance) && c.distance>=0) &&
        (c.age==null || finite(c.age) && c.age>=0))) throw Error('Invalid '+key+' observation');
  }
  if (a===null) return; // killed before its turn, still useful for event scoring
  if (!a || ![a.yaw,a.pitch,a.right,a.forward].every(finite) || Math.max(Math.abs(a.forward),Math.abs(a.right))>1.01 ||
      ![a.held,a.pressed,a.released].every(keys=>Array.isArray(keys) && keys.length<=7 && keys.every(k=>
        ['jump','fire','ads','crouch','walk','reload','interact'].includes(k))) ||
      !Array.isArray(a.commands) || a.commands.length>32 || !a.commands.every(c=>typeof c?.kind==='string'))
    throw Error('Invalid action');
}

// Bot archives interleave the seats present on each tick. A missing seat
// ends its segment even when the rest of the round continues uninterrupted.
function tracks({meta,frames},allowPartial) {
  if (meta?.version!==1 || !Array.isArray(frames) || !frames.length || frames.length>500000 ||
      frames.length!==meta.frameCount || typeof meta.complete!=='boolean' ||
      typeof meta.matchId!=='string' || !meta.matchId || !Number.isSafeInteger(meta.round) || meta.round<1 ||
      !Number.isSafeInteger(meta.seed) || meta.seed<1 || typeof meta.map!=='string' || !/^[a-z0-9-]{1,90}$/.test(meta.map) ||
      !['hostage','defusal','vip'].includes(meta.mode) || !finite(meta.duration) ||
      !['classic','tactical'].includes(meta.bots) || typeof meta.build!=='string' ||
      (meta.kind!=null && !['human','bots'].includes(meta.kind))) throw Error('Invalid recording header');
  if (!meta.complete && !allowPartial) throw Error('Incomplete round. Use --allow-partial to include its committed frames.');
  if (meta.kind==='bots') {
    const byId = new Map();
    let elapsed=0;
    for (const [i,f] of frames.entries()) {
      if (f?.i!==i || !finite(f.t) || Math.abs(f.t-elapsed)>1e-5 || !finite(f.dt) || f.dt<=0 || f.dt>.051 ||
          typeof f.gap!=='boolean' || !Array.isArray(f.seats) || f.seats.length>10)
        throw Error('Invalid bot timeline at frame '+i);
      for (const seat of f.seats) {
        if (typeof seat?.id!=='string' || !seat.id || seat.id==='human' || !team(seat.team) ||
            !['native','model'].includes(seat.source)) throw Error('Invalid bot identity at frame '+i);
        checkSeat(seat,f);
        const id=seat.id;
        if (!byId.has(id)) byId.set(id,{id,team:seat.team,frames:[]});
        const track=byId.get(id);
        if (byId.size>10 || track.team!==seat.team || track.frames.at(-1)?.i===i)
          throw Error('Duplicate or inconsistent seat '+id);
        track.frames.push({...seat,i,t:elapsed,dt:f.dt,gap:f.gap});
      }
      elapsed+=f.dt;
    }
    if (Math.abs(elapsed-meta.duration)>1e-5 || !byId.size) throw Error('Invalid bot recording duration or missing seats');
    return [...byId.values()];
  }
  validateHuman(meta,frames);
  for (const f of frames) checkSeat(f,f);
  return [{id:'human',team:meta.team,frames}];
}

// Preserve package identity separately from the input features. Copy only
// recording fields, never arbitrary file paths or extra launcher metadata.
const digestLabel = x=>typeof x==='string' && /^[a-f0-9]{64}$/.test(x);
function identity(meta) {
  const {variant,mapName,mapVersion,mapHash,model,postPlantModel,rules}=meta;
  if ((variant!==undefined && (typeof variant!=='string' || !/^[a-z0-9_-]{1,90}$/.test(variant))) ||
      (mapName!==undefined && (typeof mapName!=='string' || mapName.length>256)) ||
      (rules!==undefined && !['legacy','chokepoint'].includes(rules)) ||
      (model!==undefined && !digestLabel(model)) ||
      (postPlantModel!==undefined && !digestLabel(postPlantModel)))
    throw Error('Invalid map or model metadata');
  if ((meta.map.startsWith('mod-') || mapVersion!==undefined || mapHash!==undefined) &&
      (!variant || !digestLabel(mapHash) || typeof mapVersion!=='string' ||
        !/^\d{1,4}\.\d{1,4}\.\d{1,4}$/.test(mapVersion)))
    throw Error('Invalid map package metadata');
  return {variant,mapName,mapVersion,mapHash,model,postPlantModel,rules};
}

// The assigned model may hand control back to native scripts during play.
// Store both the assigned policy and the actual source of a segment.
function provenance(meta,id,source) {
  const run=meta.selfplay;
  if (run==null) return {};
  const actor=run.participants?.[id];
  const label=name=>name==='scripted' || digestLabel(name);
  if (meta.kind!=='bots' || !Number.isSafeInteger(run.generation) || run.generation<0 ||
      ![32,60,64].includes(run.hz) || !finite(run.exploration) || run.exploration<0 || run.exploration>1 ||
      !finite(run.temperature) || run.temperature<0 || run.temperature>5 ||
      !actor || !label(actor.policy) || !label(actor.opponent) ||
      (actor.policy==='scripted' && source==='model')) throw Error('Invalid self-play metadata');
  return {generation:run.generation,simulationHz:run.hz,exploration:run.exploration,
    temperature:run.temperature,policy:actor.policy,opponent:actor.opponent};
}

function* segments(track) {
  const {frames,id} = track;
  let first=0;
  for (let i=1; i<=frames.length; ++i) {
    const a=frames[i-1], b=frames[i];
    if (!b || b.gap || b.i!==a.i+1 || b.source!==a.source || (!a.action && b.action) ||
        (a.action && !b.action && b.result.health>0) || a.result.health<=0 ||
        a.events.some(e=>e.type==='death' && e.player===id || e.type==='roundEnd')) {
      yield frames.slice(first,i);
      first=i;
    }
  }
}

// Emit actor-relative labels only. No positions, target IDs, paths, seeds or
// outcome fields ever go through the observation encoder.
function outcome(event,id) {
  const mine=event.player===id, caused=event.attacker===id;
  switch (event.type) {
    case 'death': return mine ? {type:'death'} : caused ? {type:'kill'} : null;
    case 'damage': return mine || caused ?
      {type:mine?'damageTaken':'damageDealt',amount:event.amount} : null;
    case 'fire': case 'reload': case 'player:jump': case 'player:land':
      return {type:event.type};
    case 'planted': case 'defused': case 'hostageRescued': case 'vipEscaped':
      return {type:event.type,own:mine};
    case 'roundEnd': return {type:'roundEnd',winner:team(event.winner)?event.winner:null};
    default: return null;
  }
}

function weaponFor(s) {
  return Object.hasOwn(guns,s.weapon) ? guns[s.weapon] : null;
}

function labelMask(obs,interact,switching) {
  const s=obs.self, weapon=weaponFor(s);
  if (interact || s.ladder || s.health<=0 || obs.senses.objective?.using) return 0;
  let mask=0b111111111;
  if (!s.grounded) mask &= ~(1<<3);
  const supported=['Pistol','Rifle','Sniper'].includes(weapon?.category);
  if (!supported || switching || s.reloading || !s.canFire || s.ammo<=0) mask &= ~(1<<5);
  if (!supported || switching || s.reloading || s.reserve<=0 || s.ammo>=weapon.magSize) mask &= ~(1<<6);
  return mask;
}

function context(obs,act,switching,target) {
  const o=obs.senses.objective;
  if (o?.using || o?.escorting || o?.carrying || o?.vip) return 5;
  if (switching || act[6] || obs.self.reloading) return 4;
  if (target || act[5] || obs.senses.memory?.length) {
    if (act[0]===-1) return 3;
    if (act[1] && obs.senses.clearance.some(d=>d>=0 && d<2)) return 2;
    return 1;
  }
  return 0;
}

function pack(bits,offset,length) {
  let mask=0;
  for (let i=0;i<length;i++) if (bits[offset+i]) mask|=1<<i;
  return mask;
}

// Vote by elapsed time, including neutral. A tie stays neutral.
const direction = n => n > .5 ? 1 : n < -.5 ? -1 : 0;
const majority = ([neg,zero,pos]) => pos>neg+EPS && pos>zero+EPS ? 1 : neg>pos+EPS && neg>zero+EPS ? -1 : 0;
function encodeSegment(frames,id,mirror,plantedAt=null) {
  const start=frames[0].t;
  const duration=frames.at(-1).t+frames.at(-1).dt-start;
  const rows=Math.max(1,Math.ceil((duration-EPS)*HZ));
  const bytes=Buffer.alloc(rows*rowBytes*(mirror?2:1)), events=[], weaponGroups=[];
  const state=encoder.createState();
  let cursor=0;
  for (let k=0;k<rows;k++) {
    const t=start+k*STEP, end=Math.min(t+STEP,start+duration), dt=end-t;
    // Always use the latest available pre-action observation. A native
    // frame can span two decisions but a button edge belongs to only one.
    while (cursor+1<frames.length && frames[cursor+1].t<=t+EPS) cursor++;
    const first=frames[cursor], obs=first.obs;
    const {values,mask}=encoder.encode(obs,state,first.t);
    const category=weaponFor(obs.self)?.category ?? null;
    if (weaponGroups.at(-1)?.category!==category) weaponGroups.push({row:k,category});
    const fwd=[0,0,0], right=[0,0,0];
    let crouch=0, walk=0, yaw=0, pitch=0;
    let pressedCrouch=false, pressedWalk=false;
    let jump=false, fire=false, reload=false, switching=false, interact=false;
    for (let i=cursor;i<frames.length && frames[i].t<end-EPS;i++) {
      const f=frames[i], a=f.action;
      const overlap=Math.max(0,Math.min(end,f.t+f.dt)-Math.max(t,f.t));
      const edge=f.t>=t-EPS;
      if (edge) for (const event of f.events) {
        const label=outcome(event,id);
        if (label) {
          const at=event.at ?? f.t;
          const row=Math.max(0,Math.min(rows-1,Math.floor((at-start+EPS)*HZ)));
          events.push({...label,t:at,row});
        }
      }
      if (!a) continue;
      fwd[direction(a.forward)+1]+=overlap;
      right[direction(a.right)+1]+=overlap;
      if (a.held.includes('walk')) walk+=overlap;
      if (a.held.includes('crouch')) crouch+=overlap;
      fire ||= a.held.includes('fire');
      interact ||= a.held.includes('interact');
      if (edge) {
        pressedCrouch ||= a.pressed.includes('crouch');
        pressedWalk ||= a.pressed.includes('walk');
        jump ||= a.pressed.includes('jump');
        reload ||= a.pressed.includes('reload');
        fire ||= a.pressed.includes('fire');
        interact ||= a.pressed.includes('interact');
        switching ||= !!a.commands?.some(c=>c.kind==='switch' || c.kind==='drop');
        yaw+=a.yaw;
        pitch+=a.pitch;
      }
    }
    const act=[majority(fwd),majority(right),+(pressedCrouch || crouch>dt/2),+jump,
      +(pressedWalk || walk>dt/2),+fire,+reload,yaw,pitch];
    // The specialist only steers grounded, visible contacts. Preserve ignored
    // rows in the history, including the context leading up to the plant.
    const eligible=plantedAt===null || (first.t>=plantedAt && values[27] && mask[27] &&
      obs.self.grounded && !obs.self.reloading && !obs.self.ads && !obs.senses.blind);
    const valid=first.action && eligible ? labelMask(obs,interact,switching) : 0;
    const group=context(obs,act,switching,values[encoder.fields.indexOf('hasTarget')]);
    function write(row,v,m) {
      const data=[...v,...act,pack(m,0,18),pack(m,18,18),valid,dt,group];
      for (const [i,x] of data.entries()) {
        if (!finite(Math.fround(x))) throw Error('Non-finite value at '+columns[i]);
        bytes.writeFloatLE(x,row*rowBytes+4*i);
      }
    }
    write(k,values,mask);
    if (mirror) {
      act[1]=-act[1]; act[7]=-act[7];
      write(rows+k,encoder.mirror(values),encoder.mirrorMask(mask));
    }
  }
  return {bytes,events,weaponGroups,rows,duration};
}

function metrics(events) {
  const totals={kill:0,death:0,damageDealt:0,damageTaken:0,fire:0};
  for (const event of events) if (Object.hasOwn(totals,event.type)) totals[event.type]+=event.amount??1;
  return totals;
}

// Inverse square-root weighting with mean one over eligible training rows.
function weights(counts) {
  const total=counts.reduce((sum,n)=>sum+n,0), norm=counts.reduce((sum,n)=>sum+Math.sqrt(n),0);
  return counts.map(n=>n ? total/(norm*Math.sqrt(n)) : 0);
}

function convert(files,prefix,{mirror=false,allowPartial=false,postPlant=false}={}) {
  const meta={format:'chokepoint.dataset',version:1,hz:HZ,history:4,dtype:'float32-le',columns,
    observations:encoder.fields,scales:encoder.scales,actions,contexts,rows:0,splits:{train:0,validation:0,test:0},segments:[]};
  const seen=new Set(), counts=contexts.map(()=>0);
  if (postPlant) meta.postPlant=true;
  const classes=actions.slice(0,7).map((_,i)=>i<2?[0,0,0]:[0,0]);
  const digest=createHash('sha256');
  const bin=prefix+'.bin', json=prefix+'.meta.json';
  if (fs.existsSync(json) || fs.existsSync(bin)) throw Error('Output exists. Use a fresh --out prefix.');
  fs.mkdirSync(path.dirname(prefix),{recursive:true});
  const fd=fs.openSync(bin,'wx');
  let complete=false, current;
  try {
    for (const file of files) {
      current=file;
      const archive=read(file), {map,seed,round,mode,matchId,build}=archive.meta || {};
      const split=typeof matchId==='string' && splitFor(matchId);
      const mirrored=mirror && split==='train';
      const actors=tracks(archive,allowPartial);
      const tags=identity(archive.meta);
      let plantedAt=null, tickHz;
      if (postPlant) {
        tickHz=Math.round(1/archive.frames[0].dt);
        if (mode!=='defusal' || archive.meta.kind!=='bots' || ![32,60,64].includes(tickHz) ||
            archive.frames.some(f=>Math.abs(f.dt-1/tickHz)>EPS || (f.i>0 && f.gap)))
          throw Error('Post-plant training requires uninterrupted 32, 60 or 64 Hz defusal bot rounds');
        // Only the planter records the event. It affects both teams starting
        // with the next pre-command frame, never the tick that planted.
        const plant=archive.frames.find(f=>f.seats.some(s=>s.events.some(e=>e.type==='planted')));
        if (!plant) continue;
        plantedAt=plant.t+plant.dt;
      }
      for (const track of actors) {
        const key=JSON.stringify([matchId,round,track.id]);
        if (seen.has(key)) throw Error('Duplicate recording for the same match, round and player');
        seen.add(key);
        for (let segment of segments(track)) {
          if (postPlant) {
            if (segment.at(-1).t<plantedAt) continue;
            // Align to the original decision grid and warm up contact memory.
            // At 60 Hz the two clocks align once every four decisions.
            const stride=tickHz===60 ? 4 : 1;
            const first=Math.floor((plantedAt-segment[0].t-encoder.scales.memorySeconds)*HZ/stride)*stride;
            if (first>0) segment=segment.slice(first*tickHz/HZ);
          }
          const {bytes,events,weaponGroups,rows,duration}=encodeSegment(segment,track.id,mirrored,plantedAt);
          const count=rows*(mirrored?2:1);
          meta.segments.push({start:meta.rows,rows,mirrored,map,mode,...tags,matchId,round,seed,build,complete:archive.meta.complete,
            actor:track.id,team:track.team,bots:archive.meta.bots,source:track.id==='human'?'human':segment[0].source,
            ...(postPlant ? {plantedAt} : {}),
            ...provenance(archive.meta,track.id,segment[0].source),split,t:segment[0].t,duration,
            weaponGroups,events,metrics:metrics(events)});
          if (split==='train') for (let j=0;j<count;j++) {
            const end=(j+1)*rowBytes;
            const valid=bytes.readFloatLE(end-12);
            if (valid) counts[bytes.readFloatLE(end-4)]++;
            for (let i=0; i<classes.length; i++) if (valid & (1<<i)) {
              const label=bytes.readFloatLE(j*rowBytes+4*(encoder.fields.length+i));
              classes[i][label+(i<2?1:0)]++;
            }
          }
          meta.rows+=count;
          meta.splits[split]+=count;
          fs.writeFileSync(fd,bytes);
          digest.update(bytes);
        }
      }
    }
    if (!meta.rows) throw Error('No decisions to export');
    meta.trainContextCounts=counts;
    meta.trainContextWeights=weights(counts);
    meta.trainActions=Object.fromEntries(classes.map((counts,i)=>[actions[i],{counts,weights:weights(counts)}]));
    meta.sha256=digest.digest('hex');
    current=null;
    fs.writeFileSync(json,JSON.stringify(meta)+'\n',{flag:'wx'});
    complete=true;
    return meta;
  } catch (error) {
    throw Error((current ? current+': ' : '')+error.message);
  } finally {
    fs.closeSync(fd);
    if (!complete) fs.unlinkSync(bin);
  }
}

module.exports={convert,splitFor};
if (require.main===module) {
  try {
    const {values,positionals}=parseArgs({allowPositionals:true,options:{
      out:{type:'string'},mirror:{type:'boolean'},'allow-partial':{type:'boolean'},'post-plant':{type:'boolean'},help:{type:'boolean'}}});
    if (values.help || !values.out || !positionals.length) {
      console.log('Usage: node ml/dataset/convert.cjs --out PATH/PREFIX [--mirror] [--allow-partial] [--post-plant] ROUND.json[.gz] ...');
      if (!values.help) process.exitCode=1;
    } else {
      const data=convert(positionals,values.out,{mirror:values.mirror,allowPartial:values['allow-partial'],postPlant:values['post-plant']});
      console.log(JSON.stringify({prefix:values.out,rows:data.rows,splits:data.splits,segments:data.segments.length}));
    }
  } catch (e) { console.error(e.message); process.exitCode=1; }
}
