const m = require('./efda_meta.json');
const key = process.argv[2];
const f = m.files.find(x => x.key === key);
if (!f) { console.error('not found: ' + key); process.exit(1); }
console.log(f.links.self);
