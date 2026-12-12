#!/usr/bin/env node
'use strict';
/**
 * Showdown needs .js to talk to it, sad...
 * perisistent bridge to the pokemon showdown simulator
 * Follows this structure:
 * in: {"id": "<battle id>", "op": "new" | "write" | "close", "data": "<sim input>"}
 * out: {"id": "<battle id>", "events": [...]}   or   {"id": ..., "error": "<msg>"}
 * ["update", <p1 view>, <p2 view>]   battle log, |split| lines resolved per player
 * ["side", "p1"|"p2", <text>]        |request|... or |error|... for that side
 * ["end", <json>]                    battle finished
 * ["log", <input log>]               answer to ">requestlog"
 *
 * forking (for planning, see src/planning):
 * {"id": <key>, "op": "snapshot"}                         save battle <key>'s full sim state (Battle.toJSON)
 * {"id": <new id>, "op": "fork", "data": "<key>|<seed>[|<override json>]"}
 *     new battle from snapshot <key>, reseeded with <seed>. override (optional) replaces what the player
 *     can't see of one side: {"side": "p2", "evs": {...}, "nature": "Serious"} sets that side's stat spread
 *     (stats recomputed with the format's formula) and cuts each pokemon's hp to the shown percentage
 * "close" frees a battle and its snapshot
 */

const path = require('path');
const readline = require('readline');

// Anything the sim prints must not corrupt the stdout protocol.
console.log = (...args) => console.error(...args);

const root = path.resolve(process.argv[2] || '.');
const { BattleStream } = require(path.join(root, 'dist', 'sim', 'battle-stream.js'));
const { Battle, extractChannelMessages } = require(path.join(root, 'dist', 'sim', 'battle.js'));

const battles = new Map();
const snapshots = new Map();

function makeStream() {
    const stream = new BattleStream({ keepAlive: true });
    stream.outbox = [];
    // Capture output synchronously instead of going through the async read side.
    stream.push = chunk => { stream.outbox.push(chunk); };
    stream.pushEnd = () => {};
    stream.pushError = err => { stream.outbox.push(`error\n${(err && err.stack) || err}`); };
    return stream;
}

function splitFirst(str, delim) {
    const i = str.indexOf(delim);
    if (i < 0) 
    {
        return [str, ''];
    }
    return [str.slice(0, i), str.slice(i + delim.length)];
}

function toEvents(outbox) {
    const events = [];
    for (const chunk of outbox) 
    {
        const [type, data] = splitFirst(chunk, '\n');
        if (type === 'update') 
        {
            const ch = extractChannelMessages(data, [1, 2]);
            events.push(['update', ch[1].join('\n'), ch[2].join('\n')]);
        } else if (type === 'sideupdate') 
        {
            const [side, text] = splitFirst(data, '\n');
            events.push(['side', side, text]);
        } else if (type === 'end') 
        {
            events.push(['end', data]);
        } else if (type === 'requesteddata') 
        {
            events.push(['log', data]);
        } else 
        {
            events.push([type, data]);
        }
    }
    return events;
}

function overrideSide(battle, o) {
    // give side o.side the spread o.evs / o.nature (what an observer would assume), and keep only the
    // hp percentage an observer sees (rounded up, as showdown shows it)
    const side = battle.sides.find(sd => sd.id === o.side);
    if (!side) throw new Error(`no side ${o.side}`);
    for (const p of side.pokemon) {
        if (p.transformed) continue;
        if (o.evs) p.set.evs = Object.assign({}, p.set.evs, o.evs);
        if (o.nature) p.set.nature = o.nature;
        const stats = battle.spreadModify(p.species.baseStats, p.set);
        if (p.species.maxHP) stats.hp = p.species.maxHP;
        const pct = p.hp > 0 ? Math.ceil(100 * p.hp / p.maxhp) : 0;
        p.baseStoredStats = stats;
        for (const k in p.storedStats) p.storedStats[k] = stats[k];
        p.speed = p.storedStats.spe;
        p.baseMaxhp = p.maxhp = stats.hp;
        if (p.hp > 0) p.hp = Math.min(stats.hp, Math.max(1, Math.round(pct / 100 * stats.hp)));
    }
}

function reply(obj) {
    process.stdout.write(JSON.stringify(obj) + '\n');
}

const rl = readline.createInterface({ input: process.stdin, terminal: false });
rl.on('line', line => {
    if (!line.trim()) return;
    let msg;
    try {
        msg = JSON.parse(line);
    } catch (e) {
        reply({ id: null, error: `bad json: ${e}` });
        return;
    }
    const { id, op, data } = msg;
    try {
        if (op === 'new') 
        {
            battles.set(id, makeStream());
            reply({ id, events: [] });
        } else if (op === 'close') 
        {
            battles.delete(id);
            snapshots.delete(id);
            reply({ id, events: [] });
        } else if (op === 'snapshot') 
        {
            const stream = battles.get(id);
            if (!stream || !stream.battle) throw new Error(`unknown battle id ${id}`);
            snapshots.set(id, JSON.stringify(stream.battle.toJSON()));
            reply({ id, events: [] });
        } else if (op === 'fork') 
        {
            // the copy keeps the log position (sentLogPos), so it only sends what happens after the fork
            const [key, rest] = splitFirst(data, '|');
            const [seed, override] = splitFirst(rest, '|');
            const snap = snapshots.get(key);
            if (!snap) throw new Error(`no snapshot ${key}`);
            const stream = makeStream();
            const battle = Battle.fromJSON(snap);
            battle.restart((type, d) => {
                if (Array.isArray(d)) d = d.join('\n');
                stream.pushMessage(type, d);
            });
            if (override) overrideSide(battle, JSON.parse(override));
            stream.battle = battle;
            battles.set(id, stream);
            stream.outbox = [];
            if (seed) stream._write(`>reseed ${seed}`);
            reply({ id, events: toEvents(stream.outbox) });
        } else if (op === 'write') 
        {
            const stream = battles.get(id);
            if (!stream) throw new Error(`unknown battle id ${id}`);
            stream.outbox = [];
            stream._write(data);
            reply({ id, events: toEvents(stream.outbox) });
        } else 
        {
            throw new Error(`unknown op ${op}`);
        }
    } catch (e) 
    {
        reply({ id, error: String((e && e.stack) || e) });
    }
});
rl.on('close', () => process.exit(0));
