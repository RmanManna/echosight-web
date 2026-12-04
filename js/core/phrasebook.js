// Port of GlassesCore/Phrasebook.swift (English + draft Spanish) and AlertEngine's wording helpers.
import { DIRECTION_SPOKEN, UNITS, capitalizedFirst } from './geometry.js';

export function spokenName(label) {
  if (label === 'tv') return 'TV';
  if (label === 'dining table') return 'table';
  return label;
}

export function plural(label) {
  const fixed = { person: 'people', bus: 'buses', bench: 'benches', couch: 'couches', sheep: 'sheep', skis: 'skis', scissors: 'scissors' };
  if (fixed[label]) return fixed[label];
  const name = spokenName(label);
  return name.endsWith('s') ? name : name + 's';
}

export function withArticle(label) {
  const name = spokenName(label);
  const article = 'aeiouAEIOU'.includes(name[0]) ? 'an' : 'a';
  return `${article} ${name}`;
}

export function joinList(parts) {
  if (parts.length === 0) return '';
  if (parts.length === 1) return parts[0];
  if (parts.length === 2) return `${parts[0]} and ${parts[1]}`;
  return parts.slice(0, -1).join(', ') + ', and ' + parts[parts.length - 1];
}

const m = (s, p) => ({ singular: s, plural: p ?? s + 's', feminine: false });
const f = (s, p) => ({ singular: s, plural: p ?? s + 's', feminine: true });

const NOUNS = {
  person: f('persona'), bicycle: f('bicicleta'), car: m('auto'), motorcycle: f('moto'),
  airplane: m('avión', 'aviones'), bus: m('autobús', 'autobuses'), train: m('tren', 'trenes'),
  truck: m('camión', 'camiones'), boat: m('barco'), 'traffic light': m('semáforo'),
  'fire hydrant': m('hidrante'), 'stop sign': f('señal de alto', 'señales de alto'),
  'parking meter': m('parquímetro'), bench: f('banca'), bird: m('pájaro'), cat: m('gato'),
  dog: m('perro'), horse: m('caballo'), sheep: f('oveja'), cow: f('vaca'),
  elephant: m('elefante'), bear: m('oso'), zebra: f('cebra'), giraffe: f('jirafa'),
  backpack: f('mochila'), umbrella: m('paraguas', 'paraguas'), handbag: m('bolso'),
  tie: f('corbata'), suitcase: f('maleta'), frisbee: m('frisbee'),
  skis: { singular: 'esquís', plural: 'pares de esquís', feminine: false, pluralOnly: true },
  snowboard: f('tabla de snowboard', 'tablas de snowboard'), 'sports ball': f('pelota'),
  kite: f('cometa'), 'baseball bat': m('bate de béisbol', 'bates de béisbol'),
  'baseball glove': m('guante de béisbol', 'guantes de béisbol'), skateboard: f('patineta'),
  surfboard: f('tabla de surf', 'tablas de surf'), 'tennis racket': f('raqueta de tenis', 'raquetas de tenis'),
  bottle: f('botella'), 'wine glass': f('copa'), cup: f('taza'), fork: m('tenedor', 'tenedores'),
  knife: m('cuchillo'), spoon: f('cuchara'), bowl: m('tazón', 'tazones'), banana: m('plátano'),
  apple: f('manzana'), sandwich: m('sándwich', 'sándwiches'), orange: f('naranja'),
  broccoli: m('brócoli'), carrot: f('zanahoria'), 'hot dog': m('hot dog'), pizza: f('pizza'),
  donut: f('dona'), cake: m('pastel', 'pasteles'), chair: f('silla'), couch: m('sofá'),
  'potted plant': f('planta en maceta', 'plantas en maceta'), bed: f('cama'), 'dining table': f('mesa'),
  toilet: m('inodoro'), tv: m('televisor', 'televisores'),
  laptop: f('computadora portátil', 'computadoras portátiles'), mouse: m('ratón', 'ratones'),
  remote: m('control remoto', 'controles remotos'), keyboard: m('teclado'),
  'cell phone': m('celular', 'celulares'), microwave: m('microondas', 'microondas'), oven: m('horno'),
  toaster: f('tostadora'), sink: m('lavabo'), refrigerator: m('refrigerador', 'refrigeradores'),
  book: m('libro'), clock: m('reloj', 'relojes'), vase: m('florero'),
  scissors: { singular: 'tijeras', plural: 'pares de tijeras', feminine: true, pluralOnly: true },
  'teddy bear': m('oso de peluche', 'osos de peluche'), 'hair drier': m('secador de pelo', 'secadores de pelo'),
  toothbrush: m('cepillo de dientes', 'cepillos de dientes'),
};
const spanish = (label) => NOUNS[label] ?? { singular: spokenName(label), plural: plural(label), feminine: false };

const ES_DIR = { farLeft: 'muy a tu izquierda', left: 'a tu izquierda', ahead: 'adelante', right: 'a tu derecha', farRight: 'muy a tu derecha' };

export class Phrasebook {
  constructor(language = 'english', unit = 'meters') {
    this.language = language;
    this.unit = unit;
  }
  get es() { return this.language === 'spanish'; }

  direction(d) { return this.es ? ES_DIR[d] : DIRECTION_SPOKEN[d]; }

  distance(meters) {
    if (!this.es) return UNITS.spoken(this.unit, meters);
    if (this.unit === 'feet') {
      const v = Math.max(1, Math.round(meters * 3.28084));
      return v === 1 ? '1 pie' : `${v} pies`;
    }
    if (meters < 3) {
      const value = Math.max(0.5, Math.round(meters * 2) / 2);
      const whole = Math.floor(value);
      const half = value !== whole;
      if (whole === 0) return 'medio metro';
      const base = whole === 1 ? '1 metro' : `${whole} metros`;
      return half ? base + ' y medio' : base;
    }
    return `${Math.round(meters)} metros`;
  }

  name(label) { return this.es ? spanish(label).singular : spokenName(label); }

  withArticle(label) {
    if (!this.es) return withArticle(label);
    const n = spanish(label);
    const article = n.pluralOnly ? (n.feminine ? 'unas' : 'unos') : (n.feminine ? 'una' : 'un');
    return `${article} ${n.singular}`;
  }

  counted(count, label) { return this.es ? `${count} ${spanish(label).plural}` : `${count} ${plural(label)}`; }

  nearest(meters, label) {
    if (!this.es) return `, nearest ${this.distance(meters)}`;
    return `, ${spanish(label).feminine ? 'la más cercana' : 'el más cercano'} a ${this.distance(meters)}`;
  }

  list(parts) {
    if (!this.es) return joinList(parts);
    if (parts.length <= 1) return parts[0] ?? '';
    return parts.slice(0, -1).join(', ') + ' y ' + parts[parts.length - 1];
  }

  get stopPrefix() { return this.es ? 'Alto. ' : 'Stop. '; }
  get alsoPrefix() { return this.es ? 'Además, ' : 'Also, '; }

  approaching(label, dir, meters) {
    const from = dir ? ` ${this.direction(dir)}` : '';
    if (this.es) return `${capitalizedFirst(this.name(label))} acercándose${from}, ${this.distance(meters)}`;
    return `${capitalizedFirst(this.name(label))} coming toward you${from}, ${this.distance(meters)}`;
  }

  clearer(sideZone) {
    if (!sideZone) return '';
    if (this.es) return sideZone === 'left' ? ', más despejado a tu izquierda' : sideZone === 'right' ? ', más despejado a tu derecha' : '';
    return `, clearer to your ${sideZone}`;
  }

  hazard(kind, dir, meters, urgent, clearer) {
    const d = this.distance(meters), where = this.direction(dir);
    if (this.es) {
      if (kind === 'object') return `${urgent ? this.stopPrefix : ''}Obstáculo ${where}, ${d}${dir === 'ahead' ? clearer : ''}`;
      if (kind === 'wall') return `${urgent ? this.stopPrefix : ''}Pared adelante, ${d}${clearer}`;
      return urgent ? `Cuidado con la cabeza. Obstáculo a la altura de la cabeza ${where}, ${d}` : `Obstáculo a la altura de la cabeza ${where}, ${d}`;
    }
    if (kind === 'object') return `${urgent ? this.stopPrefix : ''}Obstacle ${where}, ${d}${dir === 'ahead' ? clearer : ''}`;
    if (kind === 'wall') return `${urgent ? this.stopPrefix : ''}Wall ahead, ${d}${clearer}`;
    return urgent ? `Watch your head. Obstacle at head height ${where}, ${d}` : `Head-height obstacle ${where}, ${d}`;
  }

  get nothingRecognized() { return this.es ? 'No reconozco nada. ' : "I don't recognize anything. "; }
  get nothingAtAll() { return this.es ? 'No veo nada que reconozca ahora.' : "I don't see anything I recognize right now."; }
  iSee(parts) { return (this.es ? 'Veo ' : 'I see ') + this.list(parts) + '.'; }
  andMoreKinds(n) { return this.es ? ` Y ${n} tipos de cosas más.` : ` And ${n} more kinds of things.`; }
  get aheadWord() { return this.es ? 'adelante' : 'ahead'; }
  get wayClear() { return this.es ? 'El camino adelante parece despejado.' : 'The way ahead looks clear.'; }
  notFound(label) {
    return this.es ? `No veo ${this.withArticle(label)} ahora. Gira la cabeza despacio.`
      : `I don't see ${this.withArticle(label)} right now. Try turning your head slowly.`;
  }
}
