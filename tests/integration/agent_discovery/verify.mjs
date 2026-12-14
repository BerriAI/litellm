// Explore a finite quotient. Actors carry the current token or an obsolete token.
// Two pages, two actors, one retry and a last-known-good generation.
"use strict";
function verify(fault) {
    const initial = {owner: 0, progress: 0, retried: false, enabled: true, snapshot: 0};
    const queue = [[initial, []]];
    const seen = new Set();
    let transitions = 0;
    for (const [s, trace] of queue) {
        if (seen.has(JSON.stringify(s))) continue;
        seen.add(JSON.stringify(s));
        const actions = ["claim","expire","pause","enable","retry","invalid","page","last","crash"];
        for (const event of actions) for (const who of [1, 2]) {
            const t = {...s};
            const owns = s.enabled && s.owner === who;
            const accepts = owns || (fault === "stale" && s.owner !== 0);
            if (event === "claim" && s.enabled && !s.owner) t.owner = who;
            if (event === "expire") t.owner = 0;
            if (event === "enable") t.enabled = true;
            if (event === "pause") Object.assign(t, {enabled:false,owner:0,progress:0,retried:false});
            if (accepts && ["page","last","retry","invalid"].includes(event)) {
                t.owner = 0;
                if (event === "page" && !s.progress) {
                    t.progress = 1;
                    if (fault === "partial") t.snapshot ^= 1;
                } else if (event === "retry" && !s.retried) {
                    t.retried = true;
                } else {
                    t.progress = 0;
                    t.retried = false;
                    if (event === "last") t.snapshot ^= 1;
                }
            }
            const path = [...trace, [event, who]];
            const publish = event === "last" && owns;
            if ((s.snapshot !== t.snapshot) !== publish ||
                (!owns && ["page","last","invalid","retry"].includes(event) &&
                 JSON.stringify(s) !== JSON.stringify(t)) ||
                (!t.enabled && (t.owner || t.progress))) throw new Error(JSON.stringify(path));
            transitions++;
            queue.push([t, path]);
        }
    }
    return {states: seen.size, transitions};
}
const results = {safe: verify(), rejected: {}};
for (const fault of ["stale", "partial"]) {
    try { verify(fault); } catch (error) { results.rejected[fault] = JSON.parse(error.message); }
    if (!results.rejected[fault]) throw new Error("Missed " + fault);
}
console.log(JSON.stringify(results));
