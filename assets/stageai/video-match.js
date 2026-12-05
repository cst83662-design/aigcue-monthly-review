"use strict";

const environments = {
  ruralCottage: ["乡野小屋", "a small rural cottage beside a dirt path in a misty countryside landscape"],
  modernInterior: ["现代室内", "modern indoor lounge or commercial showroom with sofas, display counters, or large windows"],
  fantasy: ["积木童话场景", "colorful toy brick or LEGO fantasy landscape with castles, windmills, flowers, or rockets"],
  sciFiStage: ["科技灯光舞台", "futuristic concert stage with neon lights, giant screens, and reflective flooring"],
  nightCity: ["城市夜景", "nighttime city skyline or urban street with illuminated buildings and streetlights"],
  trainStation: ["铁路站台", "railway station platform with train tracks and a long platform canopy"],
  seasideTerrace: ["海景庭院露台", "outdoor terrace with stone paving or lounge seating overlooking the sea or a garden"],
  urbanStreet: ["城市街道", "urban street lined with shops and tall buildings in warm sunset light"],
  snowForest: ["雪林", "snow-covered forest with bare trees and a snowy woodland trail"],
  dryRuins: ["石砌遗址", "ancient stone ruins with crumbling walls, temples, or ruined arches"],
  churchInterior: ["教堂室内", "church interior with pews, vaulted ceilings, and an altar"],
  chineseArchitecture: ["中式历史建筑", "traditional Chinese or Tibetan palace, fortress, or earthen architecture"],
  greenValley: ["林间溪谷", "woodland clearing or rocky wooded valley with grass, a stream, or a footpath"],
  waterfall: ["瀑布与水潭", "waterfalls cascading over a cliff into a natural pool or gorge"],
  hillTown: ["山城街巷", "narrow streets among compact historic houses in a hillside town"],
  garden: ["中式园林与湖岸", "traditional Chinese landscaped garden, ornamental pond, stone bridge, or misty lakeside"],
  exhibit: ["室内展厅", "indoor museum exhibition with lit display cases and artifacts"],
  palace: ["宫殿庭园", "European palace or church with formal landscaped grounds, steps, and a courtyard"],
  urbanWater: ["城市河岸", "urban riverfront or canal with historic buildings and bridges"],
  desert: ["沙漠岩谷", "arid desert with sandstone cliffs, canyon, cave, or rock arches"],
  bath: ["古典浴场", "classical Roman bath or ornamental pool with stone columns"],
  ice: ["冰川雪原", "open snowy alpine glacier or icy coastline with floating ice"],
  citySquare: ["历史城区广场", "historic European-style urban plaza or broad paved street lined with ornate buildings"],
  mountainLake: ["高山湖泊", "large turquoise mountain lake surrounded by conifers and alpine peaks"],
  other: ["其他环境", "modern buildings, ordinary interiors, people, vehicles, oceans, open fields, or other settings"],
};

let environmentClassifier;

function loadEnvironmentClassifier() {
  if (!environmentClassifier) {
    environmentClassifier = import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1")
      .then(async ({ env, pipeline }) => {
        env.allowLocalModels = false;
        env.backends.onnx.wasm.numThreads = 1;
        return pipeline("zero-shot-image-classification", "Xenova/clip-vit-base-patch32", {
          device: "wasm", dtype: "q8",
        });
      }).catch(error => {
        environmentClassifier = undefined;
        throw error;
      });
  }
  return environmentClassifier;
}

async function sampleVideo(url) {
  const video = document.createElement("video");
  video.preload = "auto";
  video.muted = true;
  video.playsInline = true;

  function waitFor(event) {
    return new Promise((resolve, reject) => {
      const finish = error => {
        clearTimeout(timer);
        video.removeEventListener(event, ready);
        video.removeEventListener("error", failed);
        if (error) reject(error);
        else resolve();
      };
      const ready = () => finish();
      const failed = () => finish(new Error("无法解码视频"));
      const timer = setTimeout(() => finish(new Error("视频读取超时")), 6000);
      video.addEventListener(event, ready);
      video.addEventListener("error", failed);
    });
  }

  try {
    const loaded = waitFor("loadeddata");
    video.src = url;
    await loaded;
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 512 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    const context = canvas.getContext("2d");
    const frames = [];
    const fractions = Number.isFinite(video.duration) && video.duration > 0.25 ? [0.1, 0.3, 0.5, 0.7, 0.9] : [0];

    for (const fraction of fractions) {
      const time = fraction ? video.duration * fraction : 0;
      if (Math.abs(time - video.currentTime) > 0.01) {
        const seeked = waitFor("seeked");
        video.currentTime = time;
        await seeked;
      }
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      frames.push(canvas.toDataURL("image/jpeg", 0.9));
    }
    return frames;
  } finally {
    video.removeAttribute("src");
    video.load();
  }
}

function dominantEnvironment(predictions) {
  const votes = new Map();
  for (const [first, second] of predictions) {
    if (!first || first.score < 0.32 || first.score - (second?.score || 0) < 0.08) continue;
    votes.set(first.label, (votes.get(first.label) || 0) + 1);
  }
  const match = Object.entries(environments).find(([key, [, prompt]]) =>
    key !== "other" && (votes.get(prompt) || 0) > predictions.length / 2);
  return match?.[0] || null;
}

async function analyzeVideoEnvironment(url, onStage) {
  const frames = await sampleVideo(url);
  onStage("model");
  let timer;
  try {
    const classifier = await Promise.race([
      loadEnvironmentClassifier(),
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("识别模型加载超时")), 120000);
      }),
    ]);
    onStage("classify");
    const labels = Object.values(environments).map(([, prompt]) => prompt);
    const predictions = [];
    for (const frame of frames) predictions.push(await classifier(frame, labels));
    return dominantEnvironment(predictions);
  } finally {
    clearTimeout(timer);
  }
}

function matchScenes(scenes, text, environment) {
  const words = text.toLowerCase();
  const terms = words.split(/[\s，、；,;]+/).filter(term => term.length >= 2);
  return scenes.filter(scene => !environment || scene.environment === environment).map(scene => {
    const name = scene.name.toLowerCase();
    const id = scene.id.toLowerCase();
    const tags = scene.tags.filter(tag => words.includes(tag.toLowerCase()));
    const description = (scene.description || "").toLowerCase();
    const details = terms.filter(term => description.includes(term)
      && !tags.some(tag => tag.toLowerCase().includes(term)));
    const named = words.includes(name) || words.includes(id);
    const score = tags.length * 3 + details.length * 2 + (named ? 12 : 0) + (environment ? 1 : 0);
    return { scene, score, terms: [...new Set([...tags, ...details])], environment, named };
  }).filter(result => result.score > 0)
    .sort((a, b) => b.score - a.score || a.scene.id.localeCompare(b.scene.id));
}
