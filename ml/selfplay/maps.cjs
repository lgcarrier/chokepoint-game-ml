'use strict';

const { stat } = require('node:fs/promises');
const { resolve } = require('node:path');

const teams = new Set(['defusal', 'hostage', 'vip']);
const key = name => name.trim().normalize('NFC').toLowerCase();

function missions(map, kind) {
  // A solo mission can reuse a team objective. Only its group identifies it as solo.
  return map.variants.filter(v => teams.has(v.group) && teams.has(v.objective || v.id))
    .map(v => ({
      id: map.id, name: map.names.en, kind, variant: v.id, mode: v.objective || v.id,
      version: map.version, hash: map.hash,
    }));
}

async function official(page) {
  return page.evaluate(async () => {
    const response = await fetch('registry.json');
    if (!response.ok) throw Error('Could not read the Chokepoint map registry');
    return response.json();
  });
}

async function listMaps(page) {
  return (await official(page)).flatMap(map => missions(map, 'official'));
}

function byName(maps, name) {
  const query = key(name);
  const exact = maps.find(m => m.id === query);
  if (exact) return exact;
  const matches = maps.filter(m => Object.values(m.names).some(label => key(label) === query));
  if (matches.length === 1) return matches[0];
  if (matches.length) throw Error('Ambiguous map name. Use --map with one of ' + matches.map(m => m.id).join(', '));
  throw Error('Unknown official map "' + name + '". Use an official ID or display name, or --package for a .cpmap file.');
}

async function install(page, file) {
  if (!/\.cpmap$/i.test(file)) throw Error('--package requires a .cpmap file');
  const path = resolve(file);
  const info = await stat(path);
  const limit = await page.evaluate(() => window.ChokepointMods.maxBytes);
  if (!info.isFile() || !info.size || info.size > limit) {
    throw Error('Choose a nonempty .cpmap file up to ' + limit / 1048576 + ' MiB');
  }
  if (!['127.0.0.1', 'localhost', '[::1]'].includes(new URL(page.url()).hostname)) {
    throw Error('Community packages require a local Chokepoint server');
  }
  // A real File input keeps a 96 MiB package out of the browser protocol.
  // The temporary control has no launcher handlers. Only the game importer
  // reads the file, once, and only in this disposable browser profile.
  const input = await page.evaluateHandle(() => {
    const el = document.createElement('input');
    el.type = 'file';
    el.hidden = true;
    document.body.append(el);
    return el;
  });
  try {
    await input.setInputFiles(path);
    return await input.evaluate(async el => {
      const map = await window.ChokepointMods.install(el.files[0]);
      const variants = map.variants.map(({id, group, objective}) => ({id, group, objective}));
      return {id: map.id, names: map.names, version: map.version, hash: map.hash, variants};
    });
  } finally {
    await input.evaluate(el => el.remove()).catch(() => {});
    await input.dispose();
  }
}

async function packageMissions(page,file) {
  return missions(await install(page,file), 'community');
}

async function resolveMap(page, {map, package: file, variant} = {}) {
  if (file != null && map != null) throw Error('Choose either --map or --package');
  const entry = file != null ? await install(page, file) : byName(await official(page), map ?? 'Frimas');
  const choices = missions(entry, file != null ? 'community' : 'official');
  if (!choices.length) throw Error(entry.names.en + ' has no 5v5 missions. Choose a defusal, hostage or VIP map.');
  if (variant == null) return choices[0];
  const selected = choices.find(m => m.variant === key(variant));
  if (selected) return selected;
  throw Error('No 5v5 variant "' + variant + '" on ' + entry.names.en +
    '. Use --variant with one of ' + choices.map(m => m.variant).join(', ') + '.');
}

module.exports = {resolveMap, listMaps, packageMissions};
