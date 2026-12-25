/**
 * BatikVision — Living Candi & Beringin Atmosphere (Clouds, Birds, Sunbeams & Leaves)
 * -----------------------------------------------------------------------------------
 * Color-matched to the cel-shaded Candi & Beringin illustration:
 *  - Drifting warm-cream cel-shaded cumulus clouds gliding across the mint-cream sky
 *  - 20 soaring silhouette birds flying across the upper right sky above the temple spires
 *  - 30 olive, emerald & sunlit-gold Beringin leaves fluttering naturally from the left canopy
 *  - Subtle swaying golden sunbeams & floating light motes
 *  - Tack-sharp restrained Ken Burns & mouse/scroll parallax (scale 1.035 - 1.06)
 */
(() => {
  const canvas = document.getElementById("nusantara-canvas");
  const bgImage = document.getElementById("bg-scene-img");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let width = 0;
  let height = 0;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);
  let targetMX = 0;
  let targetMY = 0;
  let smoothMX = 0;
  let smoothMY = 0;
  let targetScrollPct = 0;
  let smoothScrollPct = 0;
  let rafId = null;

  // 1. Warm-cream cel-shaded cumulus clouds matching the painting's exact cream cloud tone
  const clouds = [
    { x: 0.14, y: 0.10, scale: 0.85, speed: 0.000046, alpha: 0.78, puffs: [[-54, 8, 26], [-20, -4, 36], [22, -9, 42], [58, 4, 28], [84, 12, 18]] },
    { x: 0.46, y: 0.08, scale: 0.72, speed: 0.000038, alpha: 0.72, puffs: [[-42, 6, 22], [-8, -6, 32], [28, -2, 28], [56, 8, 18]] },
    { x: 0.78, y: 0.14, scale: 0.96, speed: 0.000054, alpha: 0.76, puffs: [[-60, 10, 28], [-22, -6, 40], [20, -10, 44], [60, -1, 32], [88, 10, 20]] },
    { x: 0.96, y: 0.22, scale: 0.68, speed: 0.000035, alpha: 0.66, puffs: [[-40, 6, 20], [-6, -5, 29], [28, 1, 25], [52, 8, 16]] },
  ];

  // 2. Subtle warm golden sunbeams filtering down from top-left Beringin canopy
  const sunbeams = [
    { x: 0.10, width: 120, angle: 0.42, phase: 0.0, baseAlpha: 0.085 },
    { x: 0.25, width: 155, angle: 0.45, phase: 1.8, baseAlpha: 0.095 },
    { x: 0.40, width: 110, angle: 0.41, phase: 3.3, baseAlpha: 0.065 },
  ];

  // 3. 20 Soaring Silhouette Birds gliding across the temple sky
  const birds = Array.from({ length: 20 }, (_, i) => {
    const flock = i % 3;
    return {
      x: 0.46 + flock * 0.20 + (Math.random() - 0.5) * 0.22,
      y: 0.05 + flock * 0.075 + Math.random() * 0.11,
      scale: 0.52 + (i % 4) * 0.20,
      speedX: -(0.00012 + Math.random() * 0.00009),
      driftY: (Math.random() - 0.5) * 0.000024,
      flapSpeed: 0.0072 + Math.random() * 0.004,
      phase: Math.random() * Math.PI * 2,
      alpha: 0.55 + (i % 3) * 0.16,
    };
  });

  // 4. 30 Wind-blown Beringin leaves (olive, emerald, sunlit gold) fluttering in breeze gusts
  const leaves = Array.from({ length: 30 }, (_, i) => ({
    x: Math.random(),
    y: Math.random(),
    size: 5.2 + Math.random() * 5.8,
    vx: 0.00028 + Math.random() * 0.00032,
    vy: 0.00014 + Math.random() * 0.00022,
    angle: Math.random() * Math.PI * 2,
    spin: (Math.random() - 0.5) * 0.042,
    flutterPhase: Math.random() * Math.PI * 2,
    flutterFreq: 0.002 + Math.random() * 0.002,
    depth: 0.65 + Math.random() * 0.85,
    tone: i % 5 === 0 ? "gold" : i % 3 === 0 ? "brightOlive" : i % 2 === 0 ? "olive" : "emerald",
  }));

  // 5. Fine sunlit pollen motes
  const motes = Array.from({ length: 26 }, () => ({
    x: Math.random(),
    y: Math.random(),
    r: 1.2 + Math.random() * 1.9,
    vx: 0.00007 + Math.random() * 0.00009,
    vy: -(0.00004 + Math.random() * 0.00007),
    phase: Math.random() * Math.PI * 2,
  }));

  function resize() {
    width = window.innerWidth;
    height = window.innerHeight;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function updateScrollTarget() {
    const maxScroll = Math.max(document.documentElement.scrollHeight - window.innerHeight, 1);
    targetScrollPct = Math.min(Math.max(window.scrollY / maxScroll, 0), 1);
  }

  function updateSharpParallax(t) {
    if (!bgImage) return;
    if (reducedMotion) {
      bgImage.style.objectPosition = "center 46%";
      bgImage.style.transform = "scale(1.02)";
      return;
    }

    const posY = 40 + smoothScrollPct * 18;
    bgImage.style.objectPosition = `center ${posY.toFixed(2)}%`;

    const driftX = Math.sin(t * 0.00022) * 14;
    const driftY = Math.cos(t * 0.00018) * 6;
    const scale = 1.038 + smoothScrollPct * 0.024 + Math.sin(t * 0.0002) * 0.008;
    const tx = (driftX - smoothMX * 16).toFixed(2);
    const ty = (driftY - smoothMY * 9).toFixed(2);
    bgImage.style.transform = `translate3d(${tx}px, ${ty}px, 0) scale(${scale.toFixed(4)})`;
  }

  function drawSunbeams(t) {
    sunbeams.forEach((beam) => {
      const sway = Math.sin(t * 0.00055 + beam.phase) * 24;
      const alpha = beam.baseAlpha * (0.65 + 0.35 * Math.sin(t * 0.0008 + beam.phase));
      const startX = beam.x * width + sway + smoothMX * 10;
      const length = height * 1.1;

      ctx.save();
      ctx.translate(startX, -36);
      ctx.rotate(-beam.angle);
      const grad = ctx.createLinearGradient(0, 0, 0, length);
      grad.addColorStop(0, `rgba(255, 248, 210, ${alpha.toFixed(3)})`);
      grad.addColorStop(0.55, `rgba(255, 242, 192, ${(alpha * 0.45).toFixed(3)})`);
      grad.addColorStop(1, "rgba(255, 242, 192, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(-beam.width * 0.4, 0);
      ctx.lineTo(beam.width * 0.4, 0);
      ctx.lineTo(beam.width * 1.1, length);
      ctx.lineTo(-beam.width * 0.85, length);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    });
  }

  function drawCreamCloud(c, t) {
    if (!reducedMotion) {
      c.x += c.speed;
      if (c.x > 1.22) c.x = -0.22;
    }
    const cx = c.x * width + smoothMX * 12;
    const cy = c.y * height - smoothScrollPct * 40 + Math.sin(t * 0.00045 + c.scale * 3) * 3.5;

    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(c.scale, c.scale);
    ctx.globalAlpha = c.alpha;

    // Soft mint-sage cel shadow underside matching painting sky
    ctx.fillStyle = "#DCEAD8";
    ctx.beginPath();
    c.puffs.forEach(([px, py, pr]) => {
      ctx.moveTo(px + pr, py + 5);
      ctx.arc(px, py + 5, pr * 0.96, 0, Math.PI * 2);
    });
    ctx.fill();

    // Warm sunlit cream cloud body
    ctx.fillStyle = "#FFF7DC";
    ctx.beginPath();
    c.puffs.forEach(([px, py, pr]) => {
      ctx.moveTo(px + pr, py);
      ctx.arc(px, py, pr, 0, Math.PI * 2);
    });
    ctx.fill();

    ctx.restore();
  }

  function drawBirds(t) {
    birds.forEach((b) => {
      if (!reducedMotion) {
        b.x += b.speedX;
        b.y += b.driftY + Math.sin(t * 0.0015 + b.phase) * 0.000028;
        if (b.x < -0.08) {
          b.x = 1.08;
          b.y = 0.05 + Math.random() * 0.24;
        }
      }
      const bx = b.x * width + smoothMX * 14;
      const by = b.y * height - smoothScrollPct * 24 + smoothMY * 7;
      const wing = Math.sin(t * b.flapSpeed + b.phase) * 4.8 * b.scale;
      const span = 10.0 * b.scale;

      ctx.strokeStyle = `rgba(24, 38, 34, ${b.alpha})`;
      ctx.lineWidth = 1.65 * Math.max(b.scale, 0.72);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(bx - span, by - wing);
      ctx.quadraticCurveTo(bx - span * 0.42, by - 4.2 * b.scale, bx, by);
      ctx.quadraticCurveTo(bx + span * 0.42, by - 4.2 * b.scale, bx + span, by - wing);
      ctx.stroke();
    });
  }

  function drawLeaves(t) {
    const gust = 1 + Math.sin(t * 0.00065) * 0.42 + Math.sin(t * 0.0014) * 0.18;

    leaves.forEach((lf) => {
      if (!reducedMotion) {
        lf.x += lf.vx * gust * lf.depth;
        lf.y += lf.vy * lf.depth + Math.sin(t * lf.flutterFreq + lf.flutterPhase) * 0.00024;
        lf.angle += lf.spin * (0.7 + gust * 0.35);
        if (lf.x > 1.06 || lf.y > 1.06) {
          if (Math.random() < 0.65) {
            lf.x = Math.random() * 0.56;
            lf.y = -0.03 - Math.random() * 0.08;
          } else {
            lf.x = -0.04;
            lf.y = Math.random() * 0.52;
          }
        }
      }

      const lx = lf.x * width + smoothMX * 20 * lf.depth;
      const ly = lf.y * height + smoothMY * 12 * lf.depth;
      const flutterScaleY = 0.45 + 0.55 * Math.abs(Math.cos(t * lf.flutterFreq * 1.4 + lf.flutterPhase));

      ctx.save();
      ctx.translate(lx, ly);
      ctx.rotate(lf.angle);
      ctx.scale(1, flutterScaleY);

      if (lf.tone === "gold") {
        ctx.fillStyle = "rgba(220, 168, 76, 0.85)";
      } else if (lf.tone === "brightOlive") {
        ctx.fillStyle = "rgba(146, 184, 80, 0.84)";
      } else if (lf.tone === "olive") {
        ctx.fillStyle = "rgba(102, 146, 70, 0.80)";
      } else {
        ctx.fillStyle = "rgba(42, 92, 60, 0.76)";
      }

      const s = lf.size * lf.depth;
      ctx.beginPath();
      ctx.moveTo(-s, 0);
      ctx.quadraticCurveTo(0, -s * 0.66, s, 0);
      ctx.quadraticCurveTo(0, s * 0.66, -s, 0);
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = "rgba(255, 248, 220, 0.35)";
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      ctx.moveTo(-s * 0.72, 0);
      ctx.lineTo(s * 0.72, 0);
      ctx.stroke();

      ctx.restore();
    });
  }

  function drawMotes(t) {
    motes.forEach((m) => {
      if (!reducedMotion) {
        m.x += m.vx + Math.sin(t * 0.0009 + m.phase) * 0.00004;
        m.y += m.vy;
        if (m.x > 1.04) m.x = -0.04;
        if (m.y < -0.04) m.y = 1.04;
      }
      const alpha = 0.30 + 0.36 * Math.sin(t * 0.0028 + m.phase);
      ctx.fillStyle = `rgba(255, 246, 206, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(m.x * width + smoothMX * 14, m.y * height + smoothMY * 10, m.r, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  function render(t) {
    smoothMX += (targetMX - smoothMX) * 0.06;
    smoothMY += (targetMY - smoothMY) * 0.06;
    smoothScrollPct += (targetScrollPct - smoothScrollPct) * 0.08;

    ctx.clearRect(0, 0, width, height);
    updateSharpParallax(t);
    clouds.forEach((c) => drawCreamCloud(c, t));
    drawSunbeams(t);
    drawMotes(t);
    drawBirds(t);
    drawLeaves(t);

    if (!reducedMotion) {
      rafId = requestAnimationFrame(render);
    }
  }

  window.addEventListener("resize", () => {
    resize();
    updateScrollTarget();
  });
  window.addEventListener(
    "mousemove",
    (e) => {
      targetMX = (e.clientX / Math.max(window.innerWidth, 1) - 0.5) * 2;
      targetMY = (e.clientY / Math.max(window.innerHeight, 1) - 0.5) * 2;
    },
    { passive: true }
  );
  window.addEventListener("scroll", updateScrollTarget, { passive: true });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    } else if (!document.hidden && !reducedMotion && !rafId) {
      rafId = requestAnimationFrame(render);
    }
  });

  resize();
  updateScrollTarget();
  rafId = requestAnimationFrame(render);
})();
