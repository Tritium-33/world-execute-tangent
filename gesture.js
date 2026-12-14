/* Offline example for Node.js. No npm dependencies, network or state files.
 * The model reads a 20-token history; only the final five gestures are edited.
 * node gesture.js --second 143
 * node gesture.js --teach LEAVE --steps 6 --gesture 12345 --json
 */
'use strict'

const {parseArgs} = require('node:util')
const {cue, inspect} = require('./probe.js')
const {load, run, learn, ids} = globalThis.gestureNet

function experiment(options = {}) {
  const {second = '152.011', gesture = '12345', teach, steps = '6', key} = options
  const t = Number(second)
  const n = Number(steps)
  if (!Number.isFinite(t) || t < 0 || t >= 12800 / 60) throw Error('Use song seconds in [0, 213.333...)')
  if (!/^[1-5]{5}$/.test(gesture)) throw Error('Use five gestures, each in 1..5')
  if (!Number.isInteger(n) || n < 0 || n > 6) throw Error('Use 0..6 updates')
  if (options.steps !== undefined && teach === undefined) throw Error('--steps requires --teach')
  if (teach !== undefined && !['STAY', 'LEAVE'].includes(teach)) throw Error('Use --teach STAY or LEAVE')
  const shot = cue(t)
  const at = key === undefined ? shot.key : Number(key)
  if (!Number.isInteger(at) || at < 0 || at >= 20) throw Error('Use a key in 0..19')
  const sequence = ids.slice(0, 15).concat(Array.from(gesture, Number))
  // An experiment starts at checkpoint zero. Never edit a frozen film checkpoint.
  const base = teach ? 0 : shot.checkpoint
  let weights = load(base)
  const history = []
  for (let j = 0; teach && j < n; j++) {
    const update = learn(weights, sequence, teach === 'STAY' ? 6 : 7, j)
    weights = update.weights
    history.push({lossBefore: update.loss, rate: update.rate, stayAfter: run(weights, sequence).stay})
  }
  const state = run(weights, sequence)
  const sample = inspect(weights, state, at)
  // Probabilities before any story-specific mask. Geometry is always tied to K17.
  return {
    songSeconds: t, startingCheckpoint: base, sequence, target: teach ?? null, history,
    query: sample.query, key: at, probability: {STAY: state.stay, LEAVE: 1 - state.stay},
    attentionByHead: sample.attention.map(a => a[at]),
    dotTerms: sample.pairs.map(p => p[at]),
    gelu: Array.from(sample.last), depthAtK17: sample.blades.map(b => b.depth)
  }
}

module.exports = {experiment}

if (require.main === module) {
  const usage = 'node gesture.js [--second 143] [--key 17] [--gesture 12345] [--teach STAY|LEAVE --steps 6] [--json]'
  try {
    const arg = {type: 'string'}
    const {values} = parseArgs({options: {
      second: arg, gesture: arg, key: arg, teach: arg, steps: arg,
      json: {type: 'boolean'}, help: {type: 'boolean'}
    }})
    if (values.help) console.log(usage)
    else {
      const r = experiment(values)
      const pct = x => (100 * x).toFixed(4) + '%'
      const row = xs => xs.map(x => x.toFixed(4)).join('  ')
      if (values.json) console.log(JSON.stringify(r, null, 2))
      else {
        console.log('song', r.songSeconds, 's  /  checkpoint', r.startingCheckpoint,
                    ' /  gestures', r.sequence.slice(15).join(''))
        r.history.forEach((item, j) => console.log(r.target, j + 1, ' ->  P(STAY)', pct(item.stayAfter)))
        console.log('before mask     STAY', pct(r.probability.STAY), '  LEAVE', pct(r.probability.LEAVE))
        console.log('L2  Q19 -> K' + r.key, r.attentionByHead.map(pct).join('  '))
        console.log('L2  Q19  GELU   ', row(r.gelu.slice(0, 6)), ' ... (48)')
        console.log('12 depths / K17 ', row(r.depthAtK17))
      }
    }
  } catch (e) {
    console.error(e.message + '\n' + usage)
    process.exitCode = 1
  }
}
