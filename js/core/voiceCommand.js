// Port of GlassesCore/VoiceCommand.swift: rule-based, offline, predictable.

export const COCO = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
  'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
  'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
  'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
  'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
  'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
  'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
  'scissors', 'teddy bear', 'hair drier', 'toothbrush',
];

export const SYNONYMS = {
  people: 'person', someone: 'person', somebody: 'person', man: 'person', woman: 'person',
  bike: 'bicycle', motorbike: 'motorcycle', phone: 'cell phone', 'my phone': 'cell phone',
  table: 'dining table', desk: 'dining table', sofa: 'couch', television: 'tv', fridge: 'refrigerator',
  plant: 'potted plant', bag: 'handbag', purse: 'handbag', puppy: 'dog', kitten: 'cat',
  mug: 'cup', glass: 'wine glass', ball: 'sports ball', seat: 'chair', toilets: 'toilet',
  restroom: 'toilet', bathroom: 'toilet', computer: 'laptop', 'remote control': 'remote',
  stoplight: 'traffic light', 'traffic signal': 'traffic light', hydrant: 'fire hydrant',
};

const PUNCT = /^[\s.,!?;:'"]+|[\s.,!?;:'"]+$/g;
const trim = (s) => s.replace(PUNCT, '');

export function looksLikeText(target) {
  if (/\d/.test(target)) return true;
  const textWords = ['sign', 'room', 'exit', 'entrance', 'number', 'label', 'says', 'word', 'text', 'gate', 'platform', 'aisle', 'office', 'suite'];
  return target.split(' ').some((w) => textWords.includes(w));
}

export function matchLabel(phrase, known = COCO) {
  const starts = (name) => [name, name + 's', name + 'es'].some((v) => phrase === v || phrase.startsWith(v + ' '));
  for (const label of [...known].sort((a, b) => b.length - a.length)) if (starts(label)) return label;
  for (const word of Object.keys(SYNONYMS).sort((a, b) => b.length - a.length)) if (starts(word)) return SYNONYMS[word];
  return null;
}

/** Returns { type, arg? } or null. */
export function parseCommand(transcript, known = COCO) {
  let text = trim(transcript.toLowerCase().replace(/’/g, "'"));
  for (const wake of ['hey echo', 'ok echo', 'echo']) {
    if (text.startsWith(wake)) { text = trim(text.slice(wake.length)); break; }
  }
  if (!text) return null;
  const has = (...p) => p.some((x) => text.includes(x));
  const after = (prefixes) => {
    for (const prefix of prefixes) {
      const i = text.indexOf(prefix);
      if (i < 0) continue;
      let rest = trim(text.slice(i + prefix.length));
      for (const a of ['the ', 'my ', 'a ']) if (rest.startsWith(a)) { rest = rest.slice(a.length); break; }
      if (rest) return rest;
    }
    return null;
  };

  if (has('i need help', 'help me', 'call for help', 'emergency', 'call my helper')) return { type: 'needHelp' };
  if (has("i'm okay", 'i am okay', "i'm ok", 'i am ok', "i'm fine", 'i am fine', "i'm alright", 'i am alright')) return { type: 'imOkay' };
  if (has('tutorial', 'teach me', 'how do i use', 'show me how')) return { type: 'tutorial' };
  if (text === 'stop' || has('stop looking', 'stop finding', 'stop searching', 'never mind', 'cancel', 'stop reading')) return { type: 'stop' };
  if (has('barcode', 'bar code', 'qr code', 'scan this', 'scan the', 'scan code')) return { type: 'scanCode' };
  if (has('what bill', 'which bill', 'how much money', 'what note is', 'identify money', 'what denomination', 'this money', 'this bill')) return { type: 'identifyMoney' };
  if (has('who is this', "who's this", 'who is here', "who's here", 'who is that', "who's that", 'do i know')) return { type: 'whoIsHere' };

  let name = after(['remember this place as ', 'remember this as ', 'save this place as ', 'save this as ', 'mark this place as ', 'mark this as ', 'remember here as ']);
  if (name) return { type: 'rememberPlace', arg: name };
  name = after(['walking directions to ', 'walk directions to ', 'directions to ', 'how do i get to ', 'how do i walk to ', 'walk me to ', 'route to ']);
  if (name) return { type: 'walkingDirections', arg: name };
  name = after(['take me to ', 'guide me to ', 'navigate to ', 'go to ', 'lead me to ', 'head to ']);
  if (name) return { type: 'goToPlace', arg: name };
  if (has('saved places', 'list places', 'what places', 'my places')) return { type: 'listPlaces' };

  if (has('where am i', 'what street', 'my location', "what's this street", 'what is this street')) return { type: 'whereAmI' };
  if (has('read this', 'read it', 'read the', 'what does it say', 'what does this say', 'read that') || text === 'read'
    || (text.startsWith('what does') && text.endsWith('say')) || has("what's written", 'what is written')) return { type: 'readText' };
  if (has('what color', 'what colour', 'which color', 'which colour')) return { type: 'whatColor' };
  if (has('lights on', 'light on', 'is it dark', 'how bright', 'how dark', 'light level', 'are the lights')) return { type: 'howBright' };

  for (const prefix of ["where is the ", "where's the ", 'where is a ', "where's a ", 'where is my ', "where's my ",
    'find the ', 'find a ', 'find an ', 'find my ', 'find ', 'is there a ', 'is there an ', 'look for a ', 'look for the ', 'look for ']) {
    const i = text.indexOf(prefix);
    if (i < 0) continue;
    const target = trim(text.slice(i + prefix.length));
    if (!target) break;
    const exact = known.some((l) => l === target || l + 's' === target);
    if (!exact && looksLikeText(target)) return { type: 'findText', arg: target };
    const label = matchLabel(target, known);
    if (label) return { type: 'find', arg: label };
    return { type: 'findUnknown', arg: target };
  }

  if (has('only when i ask', 'quiet mode', 'be quiet', 'stop talking', "don't talk", 'stop narrating', 'quiet')) return { type: 'narration', arg: false };
  if (has('talk to me', 'start talking', 'narrate', 'speak automatically', 'talk automatically', 'keep me posted')) return { type: 'narration', arg: true };
  if (has('stop guid', 'pause', 'stop navigation')) return { type: 'stopGuidance' };
  if (has('start guid', 'resume', 'start navigation', 'guide me', 'start walking', "let's go")) return { type: 'startGuidance' };
  if (has('in front', 'ahead', 'front of me', 'straight')) return { type: 'whatsAhead' };
  if (has('describe the scene', 'describe the room', 'scene')) return { type: 'describeScene' };
  if (has('around', 'describe', 'what do you see', 'what can you see', "what's there", 'what is there', 'look', 'surroundings')) return { type: 'describe' };
  if (has('repeat', 'say that again', 'what did you say', 'again')) return { type: 'repeatLast' };
  if (has('battery', 'charge', 'power')) return { type: 'battery' };
  if (has('help', 'what can i say', 'commands')) return { type: 'help' };
  return null;
}

export const HELP_TEXT = "You can say: what's around me. What's ahead. Describe the scene. Find the chair. " +
  'Find the restroom sign. Stop. Read this. Scan the code. What bill is this. Who is here. ' +
  'Where am I. What color is this. Are the lights on. Remember this as the front door. ' +
  'Take me to the front door. Directions to the library. Quiet mode. Start guidance. Pause. Repeat. Or battery.';
