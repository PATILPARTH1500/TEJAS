/* TEJAS Cinematic 3D Space Weather Engine
   PBR + Normal Mapping + Crevice AO + Solar Wind & Flare Particles +
   Volumetric Plasma Smoke + UnrealBloomPass Tracer Bloom + Filmic Color Grading */
(function () {
  const CANVAS_ID = 'solarCanvas';
  const SUN_RADIUS = 1.72;

  const canvas = document.getElementById(CANVAS_ID);
  if (!canvas || typeof THREE === 'undefined') return;

  const wrapper = document.getElementById('solarCanvasWrapper') || canvas.parentElement;
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x020308, 1);
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x020308);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 180);
  camera.position.set(0, 0.25, 7.4);

  // --- 1. PBR STUDIO/DEEP-SPACE PMREM ENVIRONMENT ---
  if (typeof THREE.PMREMGenerator === 'function') {
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color(0x040712);

    const addPanel = (color, pos, size) => {
      const m = new THREE.Mesh(
        new THREE.PlaneGeometry(size, size),
        new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide })
      );
      m.position.set(pos[0], pos[1], pos[2]);
      m.lookAt(0, 0, 0);
      envScene.add(m);
    };
    addPanel(0xffe0a3, [-12, 2, 4], 16);   // warm solar key reflection
    addPanel(0xff9b42, [-8, -6, 6], 10);   // warm golden bounce
    addPanel(0x4b88ff, [12, 5, -5], 14);   // cool Earthshine rim
    addPanel(0x1f3460, [0, 14, 0], 18);    // deep space zenith fill
    scene.environment = pmrem.fromScene(envScene, 0.035).texture;
    pmrem.dispose();
  }

  // --- POST-PROCESSING: UNREAL BLOOM + CINEMATIC FILM COLOR GRADING ---
  let composer = null;
  let bloomPass = null;
  let gradePass = null;

  const ColorGradeShader = {
    uniforms: {
      tDiffuse: { value: null },
      uTime: { value: 0 },
      uFlareFlash: { value: 0 },
    },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform sampler2D tDiffuse;
      uniform float uTime;
      uniform float uFlareFlash;
      varying vec2 vUv;

      float rand(vec2 co) {
        return fract(sin(dot(co.xy, vec2(12.9898, 78.233))) * 43758.5453);
      }

      void main() {
        vec2 centered = vUv - 0.5;
        float dist = length(centered);

        // Subtle optical chromatic aberration at lens edges
        float ca = (0.0014 + uFlareFlash * 0.0018) * dist;
        vec2 offset = centered * ca;
        float r = texture2D(tDiffuse, vUv + offset).r;
        float g = texture2D(tDiffuse, vUv).g;
        float b = texture2D(tDiffuse, vUv - offset).b;
        vec3 col = vec3(r, g, b);

        // Cinematic split-tone color grading (deep indigo shadows, warm gold highlights)
        float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
        vec3 shadowTint = vec3(0.92, 0.96, 1.08);
        vec3 highlightTint = vec3(1.06, 1.01, 0.94);
        col *= mix(shadowTint, highlightTint, smoothstep(0.08, 0.72, luma));

        // Filmic S-curve contrast + subtle saturation boost
        col = clamp((col - 0.015) * 1.07, 0.0, 4.0);
        vec3 gray = vec3(dot(col, vec3(0.299, 0.587, 0.114)));
        col = mix(gray, col, 1.12);

        // Soft cinema vignette
        float vig = smoothstep(0.95, 0.28, dist);
        col *= mix(0.68, 1.0, vig);

        // Micro film grain dither (eliminates 8-bit dark-space banding)
        float grain = (rand(vUv * 800.0 + fract(uTime)) - 0.5) * 0.014;
        col += grain;

        gl_FragColor = vec4(max(col, 0.0), 1.0);
      }
    `,
  };

  if (
    typeof THREE.EffectComposer === 'function' &&
    typeof THREE.RenderPass === 'function' &&
    typeof THREE.UnrealBloomPass === 'function' &&
    typeof THREE.ShaderPass === 'function'
  ) {
    composer = new THREE.EffectComposer(renderer);
    composer.addPass(new THREE.RenderPass(scene, camera));
    bloomPass = new THREE.UnrealBloomPass(new THREE.Vector2(512, 512), 0.72, 0.58, 0.55);
    composer.addPass(bloomPass);
    gradePass = new THREE.ShaderPass(ColorGradeShader);
    composer.addPass(gradePass);
  }

  let viewMode = 'sun';
  const camTarget = new THREE.Vector3(0, 0, 0);
  const desiredCamPos = new THREE.Vector3(0, 0.25, 7.4);
  const desiredLookAt = new THREE.Vector3(0, 0, 0);

  function resizeRenderer() {
    const rect = wrapper.getBoundingClientRect();
    const w = Math.max(120, Math.round(rect.width || wrapper.clientWidth || 320));
    const h = Math.max(120, Math.round(rect.height || wrapper.clientHeight || 320));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    if (composer) {
      composer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      composer.setSize(w, h);
    }
    if (bloomPass) {
      bloomPass.resolution.set(w, h);
    }
  }
  resizeRenderer();
  window.addEventListener('resize', resizeRenderer);
  if (typeof ResizeObserver === 'function') {
    new ResizeObserver(resizeRenderer).observe(wrapper);
  }

  // --- LIGHTING (Solar Key + Earthshine Fill + Rim) ---
  const sunLight = new THREE.PointLight(0xffe6b8, 4.4, 75, 1.05);
  sunLight.position.set(0, 0, 0);
  scene.add(sunLight);

  const hemiLight = new THREE.HemisphereLight(0x7caeff, 0x16100c, 0.42);
  scene.add(hemiLight);

  const rimLight = new THREE.DirectionalLight(0x6ba6ff, 0.65);
  rimLight.position.set(8, 5, 7);
  scene.add(rimLight);

  // --- PROCEDURAL SOFT TEXTURES ---
  function makeRadialTexture(stops, size) {
    const c = document.createElement('canvas');
    c.width = size; c.height = size;
    const ctx = c.getContext('2d');
    const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    stops.forEach(([o, col]) => g.addColorStop(o, col));
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
    return new THREE.CanvasTexture(c);
  }

  const flareSpriteTex = makeRadialTexture([
    [0.0, 'rgba(255,252,230,1.0)'],
    [0.2, 'rgba(255,195,85,0.88)'],
    [0.55, 'rgba(225,85,18,0.28)'],
    [1.0, 'rgba(0,0,0,0.0)']
  ], 96);

  // --- DEEP-SPACE ENVIRONMENT: TWINKLING STARFIELD + MILKY WAY NEBULA ---
  let starMat = null;
  (function buildDeepSpace() {
    // 1) Twinkling multi-magnitude starfield (2,400 stars)
    const N = 2400;
    const pos = new Float32Array(N * 3);
    const col = new Float32Array(N * 3);
    const size = new Float32Array(N);
    const phase = new Float32Array(N);
    const palette = [
      new THREE.Color(0xffffff),
      new THREE.Color(0xcce2ff),
      new THREE.Color(0xffe9c4),
      new THREE.Color(0x9ec4ff),
      new THREE.Color(0xffd2a6),
    ];
    for (let i = 0; i < N; i++) {
      const r = 42 + Math.random() * 75;
      const theta = Math.random() * Math.PI * 2;
      // Concentrate 35% of stars gently along a tilted galactic band
      const inBand = i < N * 0.35;
      const u = inBand ? (Math.random() - 0.5) * 0.38 : (Math.random() * 2 - 1);
      const phi = Math.acos(Math.max(-1, Math.min(1, u)));
      let x = r * Math.sin(phi) * Math.cos(theta);
      let y = r * Math.cos(phi);
      let z = r * Math.sin(phi) * Math.sin(theta);
      if (inBand) {
        const tilt = 0.48;
        const ny = y * Math.cos(tilt) - z * Math.sin(tilt);
        const nz = y * Math.sin(tilt) + z * Math.cos(tilt);
        y = ny; z = nz;
      }
      pos[i * 3] = x; pos[i * 3 + 1] = y; pos[i * 3 + 2] = z;
      const c = palette[Math.floor(Math.random() * palette.length)];
      const bright = Math.pow(Math.random(), 2.2) * 0.75 + 0.25;
      col[i * 3] = c.r * bright;
      col[i * 3 + 1] = c.g * bright;
      col[i * 3 + 2] = c.b * bright;
      size[i] = (Math.pow(Math.random(), 3.0) * 3.4 + 1.1) * (window.devicePixelRatio || 1);
      phase[i] = Math.random() * Math.PI * 2;
    }
    const sGeo = new THREE.BufferGeometry();
    sGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    sGeo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    sGeo.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    sGeo.setAttribute('aPhase', new THREE.BufferAttribute(phase, 1));

    starMat = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 } },
      vertexShader: `
        attribute float aSize;
        attribute float aPhase;
        varying vec3 vColor;
        varying float vTwinkle;
        uniform float uTime;
        void main() {
          vColor = color;
          vTwinkle = 0.72 + 0.28 * sin(uTime * 1.8 + aPhase);
          vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = aSize * (48.0 / max(-mvPos.z, 1.0));
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: `
        varying vec3 vColor;
        varying float vTwinkle;
        void main() {
          float d = length(gl_PointCoord - 0.5);
          if (d > 0.5) discard;
          float core = exp(-d * d * 22.0);
          gl_FragColor = vec4(vColor * vTwinkle * 1.15, core);
        }
      `,
      vertexColors: true,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    scene.add(new THREE.Points(sGeo, starMat));

    // 2) Subtle Milky Way cosmic nebula dust backdrop dome
    const nebGeo = new THREE.SphereGeometry(95, 32, 24);
    const nebMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      vertexShader: `
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec3 vDir;
        float hash(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
        float noise(vec3 p) {
          vec3 i = floor(p), f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(mix(hash(i), hash(i+vec3(1,0,0)), f.x), mix(hash(i+vec3(0,1,0)), hash(i+vec3(1,1,0)), f.x), f.y),
            mix(mix(hash(i+vec3(0,0,1)), hash(i+vec3(1,0,1)), f.x), mix(hash(i+vec3(0,1,1)), hash(i+vec3(1,1,1)), f.x), f.y),
            f.z
          );
        }
        void main() {
          float band = exp(-pow(vDir.y * 1.85 + vDir.z * 0.75, 2.0) * 5.5);
          float n = 0.6 * noise(vDir * 4.5) + 0.4 * noise(vDir * 10.5);
          vec3 deepSpace = vec3(0.008, 0.012, 0.026);
          vec3 coolNeb = vec3(0.035, 0.065, 0.145) * band * n;
          vec3 warmDust = vec3(0.11, 0.055, 0.03) * band * smoothstep(0.45, 0.85, n);
          gl_FragColor = vec4(deepSpace + coolNeb + warmDust, 1.0);
        }
      `,
    });
    scene.add(new THREE.Mesh(nebGeo, nebMat));
  })();

  // --- 2. SUN: SEAMLESS PHOTOSPHERE + NORMAL MAPPING + UMBRA AO + VOLUMETRIC CORONA ---
  const textureLoader = new THREE.TextureLoader();
  const sunTexture = textureLoader.load('assets/images/sun_texture.jpg', () => {
    sunTexture.wrapS = THREE.RepeatWrapping;
    sunTexture.wrapT = THREE.ClampToEdgeWrapping;
    sunTexture.generateMipmaps = false;
    sunTexture.minFilter = THREE.LinearFilter;
    sunTexture.magFilter = THREE.LinearFilter;
    sunMat.uniforms.hasTexture.value = true;
  });
  const sunNormal = textureLoader.load('assets/images/sun_normal.jpg', () => {
    sunNormal.wrapS = THREE.RepeatWrapping;
    sunNormal.wrapT = THREE.ClampToEdgeWrapping;
    sunNormal.generateMipmaps = false;
    sunNormal.minFilter = THREE.LinearFilter;
    sunNormal.magFilter = THREE.LinearFilter;
    sunMat.uniforms.hasNormal.value = true;
  });

  const sunGroup = new THREE.Group();
  scene.add(sunGroup);

  const sunGeo = new THREE.SphereGeometry(SUN_RADIUS, 64, 48);
  const sunMat = new THREE.ShaderMaterial({
    uniforms: {
      time: { value: 0 },
      flareIntensity: { value: 0.0 },
      flarePoint: { value: new THREE.Vector3(1, 0, 0) },
      sunTexture: { value: sunTexture },
      sunNormal: { value: sunNormal },
      hasTexture: { value: false },
      hasNormal: { value: false }
    },
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vPosition;
      void main() {
        vUv = uv;
        vNormal = normalize(normalMatrix * normal);
        vPosition = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float time;
      uniform float flareIntensity;
      uniform vec3 flarePoint;
      uniform sampler2D sunTexture;
      uniform sampler2D sunNormal;
      uniform bool hasTexture;
      uniform bool hasNormal;
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vPosition;

      float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float noise(vec2 p) {
        vec2 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
          mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
          f.y
        );
      }

      void main() {
        vec2 uv = vec2(fract(vUv.x + time * 0.0032), vUv.y);
        float w = 0.65 * noise(uv * 9.0 + vec2(time * 0.025, -time * 0.014))
                + 0.35 * noise(uv * 19.0 - vec2(time * 0.018, time * 0.028));

        vec3 col = mix(vec3(0.68, 0.14, 0.02), vec3(1.15, 0.72, 0.15), w);

        if (hasTexture) {
          vec3 tex = pow(texture2D(sunTexture, uv).rgb, vec3(1.12));
          col = mix(col, col * tex * 2.05, 0.80);
          float lum = dot(tex, vec3(0.299, 0.587, 0.114));
          // Bloom-triggering HDR active-region faculae (> 1.0 luminance)
          col += vec3(1.35, 0.95, 0.42) * smoothstep(0.68, 1.0, lum) * 0.52;
          // Deep sunspot umbra/penumbra ambient occlusion
          float spotAO = 1.0 - smoothstep(0.0, 0.24, tex.b);
          col *= (1.0 - spotAO * 0.76);
        }

        if (hasNormal) {
          vec2 nuv1 = vec2(fract(vUv.x * 2.0 - time * 0.0045), vUv.y);
          vec2 nuv2 = vec2(fract(vUv.x * 4.0 + time * 0.0025), vUv.y);
          vec3 n1 = texture2D(sunNormal, nuv1).rgb * 2.0 - 1.0;
          vec3 n2 = texture2D(sunNormal, nuv2).rgb * 2.0 - 1.0;
          vec3 n = normalize(n1 + n2 * 0.45);
          float relief = dot(n, normalize(vec3(0.32, 0.42, 1.0)));
          // Micro-granulation cavity AO + bright convection tops
          col *= (0.82 + 0.34 * relief);
        }

        float NdotV = max(dot(normalize(vNormal), vec3(0.0, 0.0, 1.0)), 0.0);
        col *= (0.34 + 0.66 * pow(NdotV, 0.44));
        // HDR fiery chromosphere rim (feeds UnrealBloomPass!)
        col += vec3(1.45, 0.55, 0.08) * pow(1.0 - NdotV, 3.0) * 0.75;

        float prox = 1.0 - smoothstep(0.0, 0.50, distance(normalize(vPosition), normalize(flarePoint)));
        col += vec3(1.8, 1.25, 0.55) * prox * flareIntensity * 2.4;

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });

  const sunMesh = new THREE.Mesh(sunGeo, sunMat);
  sunMesh.rotation.y = Math.PI * 0.5;
  sunGroup.add(sunMesh);

  // Volumetric radial solar corona glow (soft optical bloom halo)
  const coronaSpriteTex = makeRadialTexture([
    [0.0,  'rgba(255,215,120,0.90)'],
    [0.38, 'rgba(255,140,40,0.52)'],
    [0.54, 'rgba(215,72,12,0.18)'],
    [0.78, 'rgba(130,28,4,0.04)'],
    [1.0,  'rgba(0,0,0,0.0)']
  ], 256);
  const coronaSpriteMat = new THREE.SpriteMaterial({
    map: coronaSpriteTex,
    blending: THREE.AdditiveBlending,
    transparent: true,
    opacity: 0.82,
    depthWrite: false,
  });
  const coronaSprite = new THREE.Sprite(coronaSpriteMat);
  coronaSprite.scale.setScalar(SUN_RADIUS * 3.25);
  sunGroup.add(coronaSprite);

  // --- 3. L1 SYSTEM GROUP (Aditya-L1 + Earth + Swept Magnetosphere + Polar Auroras) ---
  const systemGroup = new THREE.Group();
  systemGroup.visible = false;
  scene.add(systemGroup);

  const SUN_SYS_X = -3.85;
  const L1_X = 0.75;
  const EARTH_X = 3.85;

  // Subtle Sun-L1-Earth reference axis
  systemGroup.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(SUN_SYS_X + SUN_RADIUS * 1.04, 0, 0),
      new THREE.Vector3(EARTH_X - 0.96, 0, 0),
    ]),
    new THREE.LineBasicMaterial({ color: 0xf7f4ea, transparent: true, opacity: 0.10 })
  ));

  // L1 Lissajous Halo Orbit ellipse
  const haloPts = [];
  for (let i = 0; i <= 72; i++) {
    const a = (i / 72) * Math.PI * 2;
    haloPts.push(new THREE.Vector3(L1_X + Math.cos(a) * 0.18, Math.sin(a) * 0.78, Math.cos(a) * 0.56));
  }
  systemGroup.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(haloPts),
    new THREE.LineBasicMaterial({ color: 0xd4a843, transparent: true, opacity: 0.38 })
  ));

  // Aditya-L1 container + HDR Telemetry Lock-On Beam & Pulse Ring
  const adityaGroup = new THREE.Group();
  adityaGroup.position.set(L1_X, 0.4, 0.3);
  systemGroup.add(adityaGroup);

  const l1PulseMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(1.8, 1.35, 0.55), // HDR for UnrealBloomPass!
    transparent: true,
    opacity: 0.0,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const l1PulseRing = new THREE.Mesh(new THREE.RingGeometry(0.50, 0.58, 36), l1PulseMat);
  l1PulseRing.rotation.y = Math.PI / 2;
  adityaGroup.add(l1PulseRing);

  // Glowing telemetry downlink tracer beam (Aditya-L1 -> Earth) when flare hits L1
  const beamGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(L1_X, 0, 0),
    new THREE.Vector3(EARTH_X - 0.85, 0, 0),
  ]);
  const beamMat = new THREE.LineBasicMaterial({
    color: new THREE.Color(1.6, 1.15, 0.45),
    transparent: true,
    opacity: 0.0,
    blending: THREE.AdditiveBlending,
  });
  const downlinkBeam = new THREE.Line(beamGeo, beamMat);
  systemGroup.add(downlinkBeam);

  // Earth + Rayleigh Atmosphere + Polar Aurora Rings + Dynamic Dipole Magnetosphere
  const earthGroup = new THREE.Group();
  earthGroup.position.set(EARTH_X, 0, 0);
  systemGroup.add(earthGroup);

  const earthSpinGroup = new THREE.Group();
  earthSpinGroup.rotation.z = THREE.MathUtils.degToRad(23.4);
  earthGroup.add(earthSpinGroup);

  // ISS-style Rayleigh atmospheric limb glow
  const atmoMat = new THREE.ShaderMaterial({
    uniforms: { impact: { value: 0.0 } },
    vertexShader: `
      varying vec3 vNormal;
      void main() {
        vNormal = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float impact;
      varying vec3 vNormal;
      void main() {
        float rim = pow(1.0 - max(dot(normalize(vNormal), vec3(0.0, 0.0, 1.0)), 0.0), 3.3);
        vec3 baseCol = vec3(0.32, 0.72, 1.25);
        vec3 stormCol = vec3(0.35, 1.45, 1.05);
        vec3 col = mix(baseCol, stormCol, clamp(impact, 0.0, 1.0));
        gl_FragColor = vec4(col, rim * (0.75 + impact * 0.70));
      }
    `,
    transparent: true,
    side: THREE.FrontSide,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  earthGroup.add(new THREE.Mesh(new THREE.SphereGeometry(0.90, 40, 32), atmoMat));

  // Polar Aurora Rings (North & South magnetic poles — ignite with HDR emerald/violet during CME impact!)
  const auroraMat = new THREE.ShaderMaterial({
    uniforms: { uTime: { value: 0 }, uImpact: { value: 0.15 } },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uImpact;
      varying vec2 vUv;
      void main() {
        float curtain = 0.55 + 0.45 * sin(vUv.x * 24.0 + uTime * 3.5) * cos(vUv.x * 13.0 - uTime * 2.2);
        float fade = sin(vUv.y * 3.14159);
        vec3 green = vec3(0.22, 1.55, 0.85);
        vec3 violet = vec3(0.85, 0.35, 1.45);
        vec3 col = mix(green, violet, vUv.y);
        gl_FragColor = vec4(col, curtain * fade * uImpact * 0.95);
      }
    `,
    transparent: true,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const northAurora = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.42, 0.16, 36, 1, true), auroraMat);
  northAurora.position.y = 0.80;
  const southAurora = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.34, 0.16, 36, 1, true), auroraMat);
  southAurora.position.y = -0.80;
  earthSpinGroup.add(northAurora, southAurora);

  // Dynamic Swept Dipole Magnetosphere Group (compresses sunward when CME hits!)
  const magGroup = new THREE.Group();
  earthGroup.add(magGroup);
  const magLineMat = new THREE.LineBasicMaterial({
    color: 0x5cb8f0,
    transparent: true,
    opacity: 0.30,
    blending: THREE.AdditiveBlending,
  });
  [{ scale: 1.52, tail: 0.36 }, { scale: 2.08, tail: 0.72 }].forEach(({ scale, tail }) => {
    for (let k = 0; k < 6; k++) {
      const phi = (k / 6) * Math.PI * 2 + 0.25;
      const pts = [];
      for (let i = 0; i <= 36; i++) {
        const th = (i / 36) * Math.PI;
        const r = scale * Math.sin(th) * Math.sin(th);
        const y = r * Math.cos(th);
        const rad = r * Math.sin(th);
        let x = Math.cos(phi) * rad;
        const z = Math.sin(phi) * rad;
        if (x < 0) x *= 0.68;
        else x *= (1.0 + tail * Math.sin(th));
        pts.push(new THREE.Vector3(x, y, z));
      }
      magGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), magLineMat));
    }
  });

  // Load Sketchfab/Blender PBR GLBs & boost PBR / Normal / AO response!
  if (typeof THREE.GLTFLoader === 'function') {
    const gltfLoader = new THREE.GLTFLoader();

    gltfLoader.load('assets/models/aditya_l1.glb', (gltf) => {
      const sc = gltf.scene;
      sc.traverse((child) => {
        if (child.isMesh && child.material) {
          const m = child.material;
          m.envMapIntensity = 1.65;
          if (m.normalMap) m.normalScale = new THREE.Vector2(1.5, 1.5);
          if (m.aoMap) m.aoMapIntensity = 1.35;
          m.needsUpdate = true;
        }
      });
      sc.scale.setScalar(0.86);
      sc.rotation.set(0.32, 0.58, -0.18);
      adityaGroup.add(sc);
    });

    gltfLoader.load('assets/models/earth.glb', (gltf) => {
      const er = gltf.scene;
      er.traverse((child) => {
        if (child.isMesh && child.material) {
          const m = child.material;
          m.envMapIntensity = 0.85;
          if (m.normalMap) m.normalScale = new THREE.Vector2(1.6, 1.6);
          if (m.roughnessMap) m.roughness = 0.85;
          m.needsUpdate = true;
        }
      });
      er.scale.setScalar(1.12);
      earthSpinGroup.add(er);
    });
  }

  // --- 4. CONTINUOUS SOLAR WIND PARTICLE STREAM (Deflects Around Earth's Bow Shock!) ---
  const WIND_N = 520;
  const windPos = new Float32Array(WIND_N * 3);
  const windSpd = new Float32Array(WIND_N);
  const windOffY = new Float32Array(WIND_N);
  const windOffZ = new Float32Array(WIND_N);
  for (let i = 0; i < WIND_N; i++) {
    windPos[i * 3] = SUN_SYS_X + SUN_RADIUS + Math.random() * (EARTH_X - SUN_SYS_X + 2.5);
    windOffY[i] = (Math.random() - 0.5) * 3.2;
    windOffZ[i] = (Math.random() - 0.5) * 2.6;
    windPos[i * 3 + 1] = windOffY[i];
    windPos[i * 3 + 2] = windOffZ[i];
    windSpd[i] = 0.025 + Math.random() * 0.032;
  }
  const windGeo = new THREE.BufferGeometry();
  windGeo.setAttribute('position', new THREE.BufferAttribute(windPos, 3));
  const windMat = new THREE.PointsMaterial({
    size: 0.09,
    map: flareSpriteTex,
    color: new THREE.Color(1.4, 0.92, 0.45),
    transparent: true,
    opacity: 0.55,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const solarWindPoints = new THREE.Points(windGeo, windMat);
  systemGroup.add(solarWindPoints);

  // --- 5. VOLUMETRIC PLASMA SMOKE PLUME SHADER (Turbulent Billowing CME Clouds!) ---
  const smokeMatTemplate = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: 0 },
      uColorA: { value: new THREE.Color(1.4, 0.58, 0.14) },
      uColorB: { value: new THREE.Color(0.55, 0.14, 0.06) },
      uSeed: { value: 0 },
    },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uOpacity;
      uniform vec3 uColorA;
      uniform vec3 uColorB;
      uniform float uSeed;
      varying vec2 vUv;

      float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float noise(vec2 p) {
        vec2 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
          mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
          f.y
        );
      }
      float fbm(vec2 p) {
        return 0.55 * noise(p) + 0.30 * noise(p * 2.1 + vec2(1.3, -0.8)) + 0.15 * noise(p * 4.2);
      }

      void main() {
        vec2 c = vUv - 0.5;
        float r = length(c) * 2.0;
        if (r > 1.0) discard;
        float n = fbm(vUv * 4.2 + vec2(-uTime * 0.45 + uSeed, uTime * 0.18));
        float cloud = smoothstep(1.0, 0.12, r) * smoothstep(0.22, 0.82, n);
        vec3 col = mix(uColorB, uColorA, smoothstep(0.35, 0.85, n));
        gl_FragColor = vec4(col, cloud * uOpacity);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  const smokePlaneGeo = new THREE.PlaneGeometry(1.0, 1.0);
  let activeSmoke = [];

  function spawnVolumetricPlume(intensity, inSystem) {
    const count = inSystem ? 10 : 6;
    for (let i = 0; i < count; i++) {
      const mat = smokeMatTemplate.clone();
      mat.uniforms.uSeed.value = Math.random() * 20.0;
      const mesh = new THREE.Mesh(smokePlaneGeo, mat);
      const basePos = inSystem
        ? new THREE.Vector3(SUN_SYS_X + SUN_RADIUS * 0.85, (Math.random() - 0.5) * 1.1, (Math.random() - 0.5) * 0.9)
        : sunMat.uniforms.flarePoint.value.clone().applyEuler(sunMesh.rotation).multiplyScalar(SUN_RADIUS * 1.02);
      mesh.position.copy(basePos);
      const vel = inSystem
        ? new THREE.Vector3(0.032 + Math.random() * 0.022, (Math.random() - 0.5) * 0.014, (Math.random() - 0.5) * 0.012)
        : basePos.clone().normalize().multiplyScalar(0.014 + Math.random() * 0.012);
      const targetParent = inSystem ? systemGroup : sunGroup;
      targetParent.add(mesh);
      activeSmoke.push({
        mesh,
        mat,
        parent: targetParent,
        vel,
        born: performance.now() + i * 70,
        duration: (inSystem ? 2500 : 1800) + Math.random() * 600,
        baseScale: 0.75 + intensity * 0.85,
        intensity,
      });
    }
  }

  // --- 6. MULTI-STAGE CINEMATIC CME SHOCKWAVE (X-ray Pulse + Turbulent Plasma Bow Front) ---
  let activeWaves = [];
  const waveBaseGeo = new THREE.SphereGeometry(1.0, 40, 24, -Math.PI * 0.25, Math.PI * 0.50, Math.PI * 0.25, Math.PI * 0.50);
  let l1PulseDecay = 0;
  let earthImpactDecay = 0;

  function spawnCmeAssembly(intensity, cls) {
    const now = performance.now();
    // Stage 1: Fast X-ray electromagnetic flash front (white-gold, blooms cleanly!)
    const xrayMat = new THREE.ShaderMaterial({
      uniforms: { uOpacity: { value: 0.0 } },
      vertexShader: `varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
      fragmentShader: `
        uniform float uOpacity; varying vec2 vUv;
        void main() {
          float rim = smoothstep(0.0, 0.22, vUv.x) * smoothstep(1.0, 0.78, vUv.x)
                    * smoothstep(0.0, 0.25, vUv.y) * smoothstep(1.0, 0.75, vUv.y);
          gl_FragColor = vec4(1.65, 1.45, 0.95, rim * uOpacity);
        }
      `,
      transparent: true, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const xrayMesh = new THREE.Mesh(waveBaseGeo, xrayMat);
    xrayMesh.position.set(SUN_SYS_X, 0, 0);
    xrayMesh.scale.setScalar(SUN_RADIUS * 1.02);
    systemGroup.add(xrayMesh);
    activeWaves.push({ mesh: xrayMesh, mat: xrayMat, born: now, duration: 950, intensity, isXray: true, hitL1: false, hitEarth: false });

    // Stage 2: Turbulent Plasma CME Bow Front (noise-warped fiery leading shock!)
    const cCore = cls === 'X' ? new THREE.Color(1.8, 1.1, 0.35)
                : cls === 'M' ? new THREE.Color(1.65, 0.65, 0.22)
                : new THREE.Color(1.2, 0.52, 0.28);
    const cmeMat = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uColor: { value: cCore }, uOpacity: { value: 0.0 } },
      vertexShader: `varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
      fragmentShader: `
        uniform float uTime; uniform vec3 uColor; uniform float uOpacity; varying vec2 vUv;
        float hash(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453); }
        float noise(vec2 p){
          vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);
          return mix(mix(hash(i),hash(i+vec2(1,0)),f.x), mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x), f.y);
        }
        void main() {
          float edge = smoothstep(0.0, 0.28, vUv.x) * smoothstep(1.0, 0.72, vUv.x)
                     * smoothstep(0.0, 0.30, vUv.y) * smoothstep(1.0, 0.70, vUv.y);
          float turb = 0.55 + 0.45 * noise(vUv * 10.0 + vec2(uTime * 2.4, -uTime * 1.2));
          // Bright shock ridge along the center crest
          float crest = 0.6 + 0.7 * exp(-pow((vUv.y - 0.5) * 3.5, 2.0));
          gl_FragColor = vec4(uColor * crest, edge * turb * uOpacity);
        }
      `,
      transparent: true, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const cmeMesh = new THREE.Mesh(waveBaseGeo, cmeMat);
    cmeMesh.position.set(SUN_SYS_X, 0, 0);
    cmeMesh.scale.setScalar(SUN_RADIUS * 1.02);
    systemGroup.add(cmeMesh);
    activeWaves.push({ mesh: cmeMesh, mat: cmeMat, born: now + 180, duration: 2450 + intensity * 450, intensity, isXray: false, hitL1: false, hitEarth: false });
  }

  // --- FLARE ARCS & POOLED HIGH-ENERGY SPARK PARTICLES ---
  let activeArcs = [];
  function createFlareArc(intensity, lonDeg, latDeg) {
    let startDir;
    if (typeof lonDeg === 'number' && Number.isFinite(lonDeg) && typeof latDeg === 'number' && Number.isFinite(latDeg)) {
      const lonRad = (lonDeg * Math.PI) / 180;
      const latRad = (latDeg * Math.PI) / 180;
      startDir = new THREE.Vector3(Math.cos(latRad) * Math.sin(lonRad), Math.sin(latRad), Math.cos(latRad) * Math.cos(lonRad)).normalize();
    } else {
      const a = Math.random() * Math.PI * 2, l = (Math.random() - 0.5) * Math.PI * 0.65;
      startDir = new THREE.Vector3(Math.cos(l) * Math.cos(a), Math.sin(l), Math.cos(l) * Math.sin(a)).normalize();
    }
    const worldDir = startDir.clone().applyEuler(sunMesh.rotation);
    const arcHeight = SUN_RADIUS * (0.28 + intensity * 0.58);
    const perpDir = new THREE.Vector3(-worldDir.y, worldDir.x, 0.12).normalize();
    const pts = [];
    for (let i = 0; i <= 28; i++) {
      const t = i / 28;
      pts.push(worldDir.clone().multiplyScalar(SUN_RADIUS + Math.sin(t * Math.PI) * arcHeight).add(perpDir.clone().multiplyScalar((t - 0.5) * arcHeight * 1.15)));
    }
    const tubeGeo = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 28, 0.022 * (1 + intensity), 6, false);
    const arcMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(1.75, 1.15, 0.38), // HDR bloom tracer!
      transparent: true, opacity: 0.95, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const arc = new THREE.Mesh(tubeGeo, arcMat);
    sunGroup.add(arc);

    const spriteMat = new THREE.SpriteMaterial({
      map: flareSpriteTex, blending: THREE.AdditiveBlending, transparent: true, opacity: 0.95, depthWrite: false,
    });
    const sprite = new THREE.Sprite(spriteMat);
    sprite.scale.setScalar(0.8 + intensity * 0.75);
    sprite.position.copy(worldDir.clone().multiplyScalar(SUN_RADIUS));
    sunGroup.add(sprite);

    sunMat.uniforms.flarePoint.value.copy(startDir);
    activeArcs.push({ mesh: arc, mat: arcMat, sprite, spriteMat, born: performance.now(), duration: 2000 + intensity * 1200 });
  }

  const MAX_PARTICLES = 320;
  const pPosArr = new Float32Array(MAX_PARTICLES * 3);
  const pVelArr = new Float32Array(MAX_PARTICLES * 3);
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute('position', new THREE.BufferAttribute(pPosArr, 3));
  const pMat = new THREE.PointsMaterial({
    size: 0.14,
    map: flareSpriteTex,
    color: new THREE.Color(1.7, 1.1, 0.42), // HDR sparks for bloom!
    transparent: true, opacity: 0.0, blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const particlePoints = new THREE.Points(pGeo, pMat);
  particlePoints.visible = false;
  sunGroup.add(particlePoints);
  let particleBorn = 0;
  const particleDur = 2400;

  function spawnParticles(dir, intensity) {
    const wDir = dir.clone().applyEuler(sunMesh.rotation).normalize();
    for (let i = 0; i < MAX_PARTICLES; i++) {
      const sx = wDir.x + (Math.random() - 0.5) * 0.85;
      const sy = wDir.y + (Math.random() - 0.5) * 0.85;
      const sz = wDir.z + (Math.random() - 0.5) * 0.85;
      const len = Math.hypot(sx, sy, sz) || 1;
      const nx = sx / len, ny = sy / len, nz = sz / len;
      pPosArr[i * 3] = nx * SUN_RADIUS;
      pPosArr[i * 3 + 1] = ny * SUN_RADIUS;
      pPosArr[i * 3 + 2] = nz * SUN_RADIUS;
      const spd = 0.015 + Math.random() * 0.032 * intensity;
      pVelArr[i * 3] = nx * spd;
      pVelArr[i * 3 + 1] = ny * spd;
      pVelArr[i * 3 + 2] = nz * spd;
    }
    pGeo.attributes.position.needsUpdate = true;
    particleBorn = performance.now();
    particlePoints.visible = true;
    pMat.opacity = 0.95;
  }

  // --- CONTROLS ---
  let currentZoom = 7.4;
  let targetZoom = 7.4;
  const MIN_ZOOM = 3.4;
  const MAX_ZOOM = 16.0;

  const btnSun = document.getElementById('solarModeSun');
  const btnSys = document.getElementById('solarModeSystem');
  const sysLegend = document.getElementById('solarSystemLegend');
  const subtitleEl = document.getElementById('solarSubtitle');

  function setViewMode(mode) {
    viewMode = mode === 'system' ? 'system' : 'sun';
    if (btnSun) btnSun.classList.toggle('active', viewMode === 'sun');
    if (btnSys) btnSys.classList.toggle('active', viewMode === 'system');
    if (sysLegend) sysLegend.classList.toggle('visible', viewMode === 'system');
    if (subtitleEl) {
      subtitleEl.textContent = viewMode === 'system'
        ? 'Sun → Aditya-L1 → Earth magnetosphere'
        : 'Sun · Aditya-L1 · Earth';
    }
    if (viewMode === 'system') {
      systemGroup.visible = true;
      targetZoom = 11.2;
      desiredLookAt.set(0.1, 0, 0);
    } else {
      targetZoom = 7.4;
      desiredLookAt.set(0, 0, 0);
    }
  }
  if (btnSun) btnSun.addEventListener('click', () => setViewMode('sun'));
  if (btnSys) btnSys.addEventListener('click', () => setViewMode('system'));

  const demoFlareBtn = document.getElementById('solarDemoFlareBtn');
  if (demoFlareBtn) {
    demoFlareBtn.addEventListener('click', () => {
      const classes = ['M4.2', 'X1.8', 'M7.5', 'X3.1'];
      const cls = classes[Math.floor(Math.random() * classes.length)];
      const now = new Date();
      const hhmm = now.toISOString().slice(11, 16);
      window.triggerSolarFlare(cls, {
        startTime: hhmm,
        peakTime: hhmm,
        duration: cls.startsWith('X') ? 24 : 12,
        solarRotation: (((now.getTime() / 86400000) % 27.2753) / 27.2753 * 360).toFixed(1) + '°',
        activeRegion: 'Demo Event',
        lon: viewMode === 'system' ? 75 : (Math.random() * 60 - 30),
        lat: Math.random() * 30 - 15,
      });
    });
  }

  let autoRotate = true;
  const autoRotEl = document.getElementById('autoRotateToggle');
  if (autoRotEl) autoRotEl.addEventListener('change', function () { autoRotate = this.checked; });

  let isDragging = false, lastX = 0, lastY = 0, lastDragEnd = 0;
  canvas.addEventListener('mousedown', (e) => { isDragging = true; lastX = e.clientX; lastY = e.clientY; canvas.style.cursor = 'grabbing'; });
  window.addEventListener('mousemove', (e) => {
    if (!isDragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    if (viewMode === 'sun') {
      sunMesh.rotation.y += dx * 0.005;
      sunMesh.rotation.x = Math.max(-1.2, Math.min(1.2, sunMesh.rotation.x + dy * 0.005));
    } else {
      systemGroup.rotation.y += dx * 0.004;
      systemGroup.rotation.x = Math.max(-0.5, Math.min(0.6, systemGroup.rotation.x + dy * 0.004));
    }
    lastX = e.clientX; lastY = e.clientY;
  });
  window.addEventListener('mouseup', () => {
    if (isDragging) { isDragging = false; lastDragEnd = performance.now(); canvas.style.cursor = 'grab'; }
  });

  const zoomBadge = document.getElementById('solarZoomBadge');
  let zoomTimer = null;
  function showZoomBadge(txt) {
    if (!zoomBadge) return;
    zoomBadge.textContent = txt || `${(7.4 / targetZoom).toFixed(1)}×`;
    zoomBadge.classList.add('visible');
    clearTimeout(zoomTimer);
    zoomTimer = setTimeout(() => zoomBadge.classList.remove('visible'), 1400);
  }
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    targetZoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, targetZoom + e.deltaY * 0.008));
    showZoomBadge();
  }, { passive: false });
  canvas.addEventListener('dblclick', () => {
    targetZoom = viewMode === 'system' ? 11.2 : 7.4;
    systemGroup.rotation.set(0, 0, 0);
    showZoomBadge();
  });

  const expandBtn = document.getElementById('solarExpandBtn');
  const widgetCard = document.getElementById('solarWidgetCard');
  if (expandBtn && widgetCard) {
    expandBtn.addEventListener('click', () => {
      if (!document.fullscreenElement) widgetCard.requestFullscreen().catch(() => {});
      else document.exitFullscreen();
    });
    document.addEventListener('fullscreenchange', () => {
      widgetCard.classList.toggle('is-fullscreen', document.fullscreenElement === widgetCard);
      setTimeout(resizeRenderer, 60);
      setTimeout(resizeRenderer, 220);
    });
  }

  // --- INTERSECTION OBSERVER (0% IDLE GPU) ---
  let isVisible = true;
  let rafId = null;
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      isVisible = entries[0].isIntersecting;
      if (isVisible && rafId === null) animate();
    }, { threshold: 0.02 });
    io.observe(wrapper);
  }

  // --- MAIN ANIMATION LOOP ---
  let flareDecay = 0;
  let baselineFlare = 0;

  function animate() {
    if (!isVisible) { rafId = null; return; }
    rafId = requestAnimationFrame(animate);

    const now = performance.now();
    const t = now * 0.001;

    if (starMat) starMat.uniforms.uTime.value = t;
    if (gradePass) {
      gradePass.uniforms.uTime.value = t;
      gradePass.uniforms.uFlareFlash.value = flareDecay;
    }

    const targetSunX = viewMode === 'system' ? SUN_SYS_X : 0;
    const targetSunScale = viewMode === 'system' ? 0.88 : 1.0;
    sunGroup.position.x += (targetSunX - sunGroup.position.x) * 0.08;
    const s = sunGroup.scale.x + (targetSunScale - sunGroup.scale.x) * 0.08;
    sunGroup.scale.setScalar(s);
    sunLight.position.copy(sunGroup.position);

    if (viewMode === 'sun' && Math.abs(sunGroup.position.x) < 0.05) {
      systemGroup.visible = false;
    }

    currentZoom += (targetZoom - currentZoom) * 0.08;
    desiredCamPos.set(
      viewMode === 'system' ? 0.25 : 0,
      viewMode === 'system' ? 2.10 : 0.20,
      currentZoom
    );
    camera.position.lerp(desiredCamPos, 0.08);
    camTarget.lerp(desiredLookAt, 0.08);
    camera.lookAt(camTarget);

    sunMat.uniforms.time.value = t;
    if (autoRotate && !isDragging && now - lastDragEnd > 1800) {
      sunMesh.rotation.y += 0.0013;
    }

    if (systemGroup.visible) {
      // Aditya-L1 Lissajous halo orbit
      const orbitA = t * 0.45;
      adityaGroup.position.set(
        L1_X + Math.cos(orbitA) * 0.18,
        Math.sin(orbitA) * 0.78,
        Math.cos(orbitA) * 0.56
      );
      earthSpinGroup.rotation.y += 0.0028;
      auroraMat.uniforms.uTime.value = t;

      // Update continuous solar wind particles + bow-shock deflection around Earth
      const speedBoost = 1.0 + flareDecay * 1.4;
      for (let i = 0; i < WIND_N; i++) {
        let x = windPos[i * 3] + windSpd[i] * speedBoost;
        let y = windOffY[i];
        let z = windOffZ[i];
        if (x > EARTH_X + 2.8) {
          x = SUN_SYS_X + SUN_RADIUS * 1.05;
          windOffY[i] = (Math.random() - 0.5) * 3.0;
          windOffZ[i] = (Math.random() - 0.5) * 2.4;
          y = windOffY[i]; z = windOffZ[i];
        }
        // Deflect smoothly around Earth's magnetopause bow shock
        const dx = x - (EARTH_X - 0.35);
        const radYZ = Math.hypot(y, z);
        if (dx > -1.3 && dx < 1.8 && radYZ < 1.45) {
          const push = (1.45 - radYZ) * Math.exp(-dx * dx * 0.7) * 0.85;
          const inv = 1.0 / (radYZ + 0.05);
          y += y * inv * push;
          z += z * inv * push;
        }
        windPos[i * 3] = x;
        windPos[i * 3 + 1] = y;
        windPos[i * 3 + 2] = z;
      }
      windGeo.attributes.position.needsUpdate = true;

      // Update Aditya-L1 sensor lock-on pulse & telemetry downlink beam
      if (l1PulseDecay > 0) {
        l1PulseDecay = Math.max(0, l1PulseDecay - 0.014);
        l1PulseMat.opacity = l1PulseDecay * 0.90;
        l1PulseRing.scale.setScalar(1.0 + (1.0 - l1PulseDecay) * 1.6);
        beamMat.opacity = l1PulseDecay * 0.65;
        const bp = downlinkBeam.geometry.attributes.position;
        bp.setXYZ(0, adityaGroup.position.x, adityaGroup.position.y, adityaGroup.position.z);
        bp.needsUpdate = true;
      }

      // Dynamic magnetopause compression & polar aurora storm
      if (earthImpactDecay > 0) {
        earthImpactDecay = Math.max(0, earthImpactDecay - 0.0085);
        atmoMat.uniforms.impact.value = earthImpactDecay;
        auroraMat.uniforms.uImpact.value = 0.15 + earthImpactDecay * 1.15;
        magLineMat.opacity = 0.28 + earthImpactDecay * 0.62;
        magLineMat.color.setHex(earthImpactDecay > 0.28 ? 0x62ffd4 : 0x5cb8f0);
        // Sunward compression of magnetosphere shell
        magGroup.scale.set(1.0 - earthImpactDecay * 0.14, 1.0 + earthImpactDecay * 0.06, 1.0 + earthImpactDecay * 0.06);
        magGroup.position.x = earthImpactDecay * 0.18;
      } else {
        auroraMat.uniforms.uImpact.value = 0.15;
      }
    }

    // Dynamic bloom & corona boost during flare (or live GOES baseline)
    if (flareDecay < baselineFlare) {
      flareDecay = Math.min(baselineFlare, flareDecay + 0.015);
    } else if (flareDecay > baselineFlare) {
      flareDecay = Math.max(baselineFlare, flareDecay - 0.0075);
    }
    if (flareDecay > 0 || baselineFlare > 0) {
      sunMat.uniforms.flareIntensity.value = flareDecay;
      coronaSpriteMat.opacity = 0.82 + flareDecay * 0.18;
      coronaSprite.scale.setScalar(SUN_RADIUS * (3.25 + flareDecay * 0.42));
      if (bloomPass) bloomPass.strength = 0.72 + flareDecay * 0.48;
    }

    // Update flare arcs
    activeArcs = activeArcs.filter((arc) => {
      const p = (now - arc.born) / arc.duration;
      if (p >= 1) {
        sunGroup.remove(arc.mesh); arc.mesh.geometry.dispose(); arc.mat.dispose();
        if (arc.sprite) { sunGroup.remove(arc.sprite); arc.spriteMat.dispose(); }
        return false;
      }
      const op = p < 0.25 ? (p / 0.25) * 0.95 : (1 - (p - 0.25) / 0.75) * 0.95;
      arc.mat.opacity = op;
      if (arc.sprite) arc.spriteMat.opacity = Math.max(0, (1 - p * 1.35) * 0.95);
      return true;
    });

    // Update volumetric plasma smoke plumes
    activeSmoke = activeSmoke.filter((sm) => {
      const elapsed = now - sm.born;
      if (elapsed < 0) return true;
      const p = elapsed / sm.duration;
      if (p >= 1) {
        sm.parent.remove(sm.mesh);
        sm.mat.dispose();
        return false;
      }
      sm.mesh.position.add(sm.vel);
      sm.mesh.lookAt(camera.position);
      sm.mesh.scale.setScalar(sm.baseScale * (0.65 + p * 2.1));
      sm.mat.uniforms.uTime.value = t;
      sm.mat.uniforms.uOpacity.value = Math.sin(p * Math.PI) * (0.28 + sm.intensity * 0.24);
      return true;
    });

    // Update flare spark particles
    if (particlePoints.visible) {
      const p = (now - particleBorn) / particleDur;
      if (p >= 1) {
        particlePoints.visible = false;
      } else {
        pMat.opacity = (1 - p) * 0.95;
        for (let i = 0; i < MAX_PARTICLES; i++) {
          pPosArr[i * 3] += pVelArr[i * 3];
          pPosArr[i * 3 + 1] += pVelArr[i * 3 + 1];
          pPosArr[i * 3 + 2] += pVelArr[i * 3 + 2];
        }
        pGeo.attributes.position.needsUpdate = true;
      }
    }

    // Update multi-stage CME shockwaves
    activeWaves = activeWaves.filter((w) => {
      const elapsed = now - w.born;
      if (elapsed < 0) return true;
      const p = elapsed / w.duration;
      if (p >= 1) {
        systemGroup.remove(w.mesh);
        w.mat.dispose();
        return false;
      }
      const radius = SUN_RADIUS * 1.02 + p * (EARTH_X - SUN_SYS_X + 0.8);
      w.mesh.scale.setScalar(radius);
      if (w.mat.uniforms.uTime) w.mat.uniforms.uTime.value = t;
      w.mat.uniforms.uOpacity.value = Math.sin(p * Math.PI) * (w.isXray ? 0.55 : (0.42 + w.intensity * 0.38));

      const frontX = SUN_SYS_X + radius;
      if (!w.hitL1 && frontX >= L1_X) {
        w.hitL1 = true;
        l1PulseDecay = Math.min(1.0, (w.isXray ? 0.75 : 0.6) + w.intensity * 0.35);
      }
      if (!w.isXray && !w.hitEarth && frontX >= EARTH_X - 0.95) {
        w.hitEarth = true;
        earthImpactDecay = Math.min(1.0, 0.5 + w.intensity * 0.5);
      }
      return true;
    });

    if (composer) composer.render();
    else renderer.render(scene, camera);
  }
  animate();

  // --- UI STATUS SYNC ---
  function updateFlareUI(data) {
    const classEl = document.getElementById('solarFlareClass');
    const typeEl = document.getElementById('solarFlareType');
    const startEl = document.getElementById('solarFlareStart');
    const peakEl = document.getElementById('solarFlarePeak');
    const durEl = document.getElementById('solarFlareDuration');
    const dotEl = document.getElementById('solarIntensityDot');
    const syncDot = document.getElementById('solarSyncDot');
    const syncText = document.getElementById('solarSyncText');
    const quietState = document.getElementById('solarQuietState');
    const activeState = document.getElementById('solarActiveState');

    if (quietState) quietState.style.display = 'none';
    if (activeState) activeState.style.display = 'grid';
    if (syncDot) syncDot.className = 'swc-sync-dot active';
    if (syncText) syncText.textContent = viewMode === 'system'
      ? 'X-ray flash & CME plasma wave propagating → L1 → Earth'
      : 'Synced with campaign timeline';

    const cls = (data.flareClass || '').charAt(0).toUpperCase();
    const typeMap = { B: 'Weak', C: 'Moderate', M: 'Strong', X: 'Extreme' };
    if (classEl) classEl.textContent = data.flareClass || 'QUIET';
    if (typeEl) typeEl.textContent = typeMap[cls] || 'Quiet';
    if (startEl) startEl.textContent = data.startTime || '—';
    if (peakEl) peakEl.textContent = data.peakTime || '—';
    if (durEl) durEl.textContent = data.duration ? `${data.duration} min` : '—';
    if (document.getElementById('solarRotationVal')) document.getElementById('solarRotationVal').textContent = data.solarRotation || '—';
    if (document.getElementById('activeRegionVal')) document.getElementById('activeRegionVal').textContent = data.activeRegion || 'Unassigned';

    const intensityMap = { B: '15%', C: '35%', M: '65%', X: '90%' };
    if (dotEl) dotEl.style.left = intensityMap[cls] || '5%';
  }

  function resetFlareUI() {
    const quietState = document.getElementById('solarQuietState');
    const activeState = document.getElementById('solarActiveState');
    if (quietState) quietState.style.display = 'flex';
    if (activeState) activeState.style.display = 'none';
    const dotEl = document.getElementById('solarIntensityDot');
    if (dotEl) dotEl.style.left = '5%';
    const syncDot = document.getElementById('solarSyncDot');
    if (syncDot) syncDot.className = 'swc-sync-dot paused';
    const syncText = document.getElementById('solarSyncText');
    if (syncText) syncText.textContent = 'Replay paused';
  }

  // --- PUBLIC API ---
  window.triggerSolarFlare = function (flareClass, flareData) {
    const cls = (flareClass || 'C').charAt(0).toUpperCase();
    const intensityMap = { B: 0.25, C: 0.5, M: 0.8, X: 1.0 };
    const intensity = intensityMap[cls] || 0.5;
    flareDecay = intensity;

    const lon = flareData && typeof flareData.lon === 'number' ? flareData.lon : null;
    const lat = flareData && typeof flareData.lat === 'number' ? flareData.lat : null;
    const arcCount = cls === 'X' ? 3 : cls === 'M' ? 2 : 1;
    for (let i = 0; i < arcCount; i++) {
      setTimeout(() => createFlareArc(intensity, lon != null ? lon + i * 5 : null, lat != null ? lat + i * 3 : null), i * 220);
    }
    spawnParticles(sunMat.uniforms.flarePoint.value.clone(), intensity);
    spawnVolumetricPlume(intensity, viewMode === 'system');
    if (viewMode === 'system') {
      spawnCmeAssembly(intensity, cls);
    }
    if (cls === 'X') {
      const overlay = document.getElementById('solarFlareOverlay');
      if (overlay) { overlay.classList.remove('flash'); void overlay.offsetWidth; overlay.classList.add('flash'); }
    }
    if (flareData) updateFlareUI({ flareClass, ...flareData });
  };

  window.setSolarLiveState = function (state) {
    if (!state) {
      baselineFlare = 0;
      sunMat.uniforms.flareIntensity.value = 0;
      coronaSpriteMat.opacity = 0.82;
      coronaSprite.scale.setScalar(SUN_RADIUS * 3.25);
      if (bloomPass) bloomPass.strength = 0.72;
      resetFlareUI();
      return;
    }

    const cls = (state.currentClass || 'B').charAt(0).toUpperCase();
    const baseMap = { A: 0.04, B: 0.08, C: 0.3, M: 0.6, X: 0.88 };
    baselineFlare = baseMap[cls] ?? 0.08;
    if (flareDecay < baselineFlare) flareDecay = baselineFlare;

    const syncDot = document.getElementById('solarSyncDot');
    const syncText = document.getElementById('solarSyncText');
    if (syncDot) syncDot.className = 'swc-sync-dot active';
    if (syncText) {
      syncText.textContent = viewMode === 'system'
        ? 'Live NOAA GOES · Sun → L1 → Earth synced'
        : `Synced with live NOAA GOES (${state.currentClass || '—'})`;
    }
    if (state.solarRotation && document.getElementById('solarRotationVal')) {
      document.getElementById('solarRotationVal').textContent = state.solarRotation;
    }
    if (state.activeRegion && document.getElementById('activeRegionVal')) {
      document.getElementById('activeRegionVal').textContent = state.activeRegion;
    }

    const dotEl = document.getElementById('solarIntensityDot');
    const intensityMap = { A: '8%', B: '18%', C: '38%', M: '68%', X: '92%' };
    if (dotEl) dotEl.style.left = intensityMap[cls] || '12%';

    if (state.latestFlare) {
      updateFlareUI({
        flareClass: state.latestFlare.cls,
        startTime: state.latestFlare.startTime,
        peakTime: state.latestFlare.peakTime,
        duration: state.latestFlare.duration,
        solarRotation: state.solarRotation,
        activeRegion: state.activeRegion,
      });
      if (syncText) {
        syncText.textContent = viewMode === 'system'
          ? 'Live NOAA GOES · Sun → L1 → Earth synced'
          : `Synced with live NOAA GOES (${state.currentClass || '—'})`;
      }
    }
  };

  window.setSolarReplayState = function (isPlaying) {
    const dot = document.getElementById('solarSyncDot');
    const text = document.getElementById('solarSyncText');
    if (isPlaying) {
      if (dot) dot.className = 'swc-sync-dot active';
      if (text) text.textContent = 'Synced with campaign timeline';
    } else {
      resetFlareUI();
    }
  };
})();
