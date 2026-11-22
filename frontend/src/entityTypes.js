// One fixed colour + shape per entity type, shared by the graph and the
// dashboard. The eight colours are a colour-blind-checked categorical set
// (light and dark steps); colour always follows the type, never its rank.
// Shape is a second channel, so a type never depends on colour alone.
// Types past the eighth share a neutral "other" colour and keep their shape.
//
// The types themselves come from the active domain (GET /domain, see
// domain.js), which assigns each one a colour slot and a shape. These are
// live bindings: setEntityTypes() replaces them when the domain changes.

export let ENTITY_TYPES = {}     // name → { slot, shape, group, description }
export let ENTITY_LABELS = []    // names, in the domain's order

export function setEntityTypes(types = []) {
  ENTITY_TYPES = Object.fromEntries(types.map(t =>
    [t.name, { slot: t.slot || 0, shape: t.shape || 'ellipse', group: t.group, description: t.description }]))
  ENTITY_LABELS = types.map(t => t.name)
}

export const typeVar = type => {
  const slot = ENTITY_TYPES[type]?.slot || 0
  return slot ? `var(--series-${slot})` : 'var(--series-other)'
}

// Cytoscape cannot read CSS variables, so resolve them from the live theme
export function resolveColors(el = document.documentElement) {
  const css = getComputedStyle(el)
  const get = name => css.getPropertyValue(name).trim()
  const series = {}
  ENTITY_LABELS.forEach(t => {
    const slot = ENTITY_TYPES[t].slot
    series[t] = get(slot ? `--series-${slot}` : '--series-other')
  })
  return {
    series,
    other:     get('--series-other'),
    surface:   get('--surface'),
    canvas:    get('--canvas'),
    text:      get('--text'),
    text2:     get('--text-2'),
    muted:     get('--text-3'),
    edge:      get('--edge'),
    accent:    get('--accent'),
    highlight: get('--highlight'),
  }
}

// "SideEffect" → "Side effect", "ErrorCode" → "Error code"
export const humanType = t =>
  t.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/ (\w)/g, (_, c) => ' ' + c.toLowerCase())
