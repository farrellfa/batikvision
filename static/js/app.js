/**
 * BatikVision — Interactive UI/UX Engine & Flask AI Client
 * Implements all 10 premium interaction patterns + Classifier, Webcam, Quiz, Gallery & Modals:
 *  1. Magnetic Button        6. Hover Feedback
 *  2. Spotlight Card         7. Dropdown Menu
 *  3. 3D Tilt Card           8. Custom Cursor
 *  4. Scroll Reveal          9. Smooth Scrolling
 *  5. Sticky Header         10. Back to Top Button
 */
(() => {
  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const isFinePointer = window.matchMedia("(hover: hover) and (pointer: fine)").matches;

  const motifsRaw = document.getElementById("motifs-data");
  const MOTIFS = motifsRaw ? JSON.parse(motifsRaw.textContent || "[]") : [];
  const MOTIF_MAP = Object.fromEntries(MOTIFS.map((m) => [m.id, m]));

  /* =========================================================================
     #8 CUSTOM LIQUID GOLD CURSOR (Desktop Pointer Only)
     ========================================================================= */
  const cursorDot = document.getElementById("cursor-dot");
  const cursorRing = document.getElementById("cursor-ring");
  if (isFinePointer && !prefersReducedMotion && cursorDot && cursorRing) {
    let cx = window.innerWidth / 2;
    let cy = window.innerHeight / 2;
    let rx = cx;
    let ry = cy;
    let cursorReady = false;

    window.addEventListener("mousemove", (e) => {
      cx = e.clientX;
      cy = e.clientY;
      cursorDot.style.left = `${cx}px`;
      cursorDot.style.top = `${cy}px`;
      if (!cursorReady) {
        cursorReady = true;
        document.body.classList.add("has-custom-cursor");
      }
    });

    const animateRing = () => {
      rx += (cx - rx) * 0.18;
      ry += (cy - ry) * 0.18;
      cursorRing.style.left = `${rx}px`;
      cursorRing.style.top = `${ry}px`;
      requestAnimationFrame(animateRing);
    };
    requestAnimationFrame(animateRing);

    const interactiveSel = "a, button, .drop-zone, .sample-chip, .gallery-tile, .chart-stage, input";
    document.addEventListener("mouseover", (e) => {
      if (e.target.closest(interactiveSel)) cursorRing.classList.add("is-hover");
    });
    document.addEventListener("mouseout", (e) => {
      if (e.target.closest(interactiveSel)) cursorRing.classList.remove("is-hover");
    });
    window.addEventListener("mousedown", () => cursorRing.classList.add("is-pressed"));
    window.addEventListener("mouseup", () => cursorRing.classList.remove("is-pressed"));
  }

  /* =========================================================================
     #1 MAGNETIC BUTTONS
     ========================================================================= */
  if (isFinePointer && !prefersReducedMotion) {
    document.querySelectorAll(".magnetic-btn").forEach((btn) => {
      const strength = parseFloat(btn.dataset.magnetic || "0.26");
      btn.addEventListener("mousemove", (e) => {
        const rect = btn.getBoundingClientRect();
        const dx = (e.clientX - (rect.left + rect.width / 2)) * strength;
        const dy = (e.clientY - (rect.top + rect.height / 2)) * strength;
        btn.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
      });
      btn.addEventListener("mouseleave", () => {
        btn.style.transform = "translate(0px, 0px)";
      });
    });
  }

  /* =========================================================================
     #2 SPOTLIGHT CARDS + #3 3D TILT CARDS
     ========================================================================= */
  if (isFinePointer && !prefersReducedMotion) {
    document.querySelectorAll(".spotlight-card").forEach((card) => {
      card.addEventListener("mousemove", (e) => {
        const rect = card.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        card.style.setProperty("--mx", `${x}px`);
        card.style.setProperty("--my", `${y}px`);
        card.style.setProperty("--spot-opacity", "1");

        if (card.classList.contains("tilt-card")) {
          const px = x / rect.width - 0.5;
          const py = y / rect.height - 0.5;
          const rotY = (px * 6).toFixed(2);
          const rotX = (-py * 6).toFixed(2);
          card.style.transform = `perspective(1000px) rotateX(${rotX}deg) rotateY(${rotY}deg) translateY(-2px)`;
        }
      });

      card.addEventListener("mouseleave", () => {
        card.style.setProperty("--spot-opacity", "0");
        if (card.classList.contains("tilt-card")) {
          card.style.transform = "perspective(1000px) rotateX(0deg) rotateY(0deg) translateY(0px)";
        }
      });
    });
  }

  /* =========================================================================
     #4 SCROLL REVEAL (IntersectionObserver)
     ========================================================================= */
  const revealEls = document.querySelectorAll("[data-reveal]");
  if (!prefersReducedMotion && "IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const delay = parseInt(entry.target.dataset.delay || "0", 10);
            setTimeout(() => entry.target.classList.add("is-visible"), delay);
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12, rootMargin: "0px 0px -40px 0px" }
    );
    revealEls.forEach((el) => observer.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add("is-visible"));
  }

  /* =========================================================================
     #5 STICKY HEADER + #9 ACTIVE SCROLL + #10 BACK TO TOP WITH PROGRESS RING
     ========================================================================= */
  const stickyHeader = document.getElementById("sticky-header");
  const scrollProgress = document.getElementById("scroll-progress");
  const backToTop = document.getElementById("back-to-top");
  const ringFill = document.getElementById("ring-fill");
  const navLinks = document.querySelectorAll(".nav-links > a.nav-link");
  const sections = ["top", "classifier", "favourites", "heritage", "gallery", "evaluation"]
    .map((id) => document.getElementById(id))
    .filter(Boolean);

  function onScrollUpdate() {
    const sy = window.scrollY;
    const maxScroll = Math.max(document.documentElement.scrollHeight - window.innerHeight, 1);
    const pct = Math.min(Math.max(sy / maxScroll, 0), 1);

    if (stickyHeader) stickyHeader.classList.toggle("scrolled", sy > 36);
    if (scrollProgress) scrollProgress.style.width = `${(pct * 100).toFixed(2)}%`;

    if (backToTop) {
      backToTop.classList.toggle("visible", sy > 420);
      if (ringFill) {
        const circumference = 132;
        ringFill.style.strokeDashoffset = (circumference * (1 - pct)).toFixed(1);
      }
    }

    const pos = sy + 180;
    sections.forEach((sec) => {
      if (pos >= sec.offsetTop && pos < sec.offsetTop + sec.offsetHeight) {
        navLinks.forEach((l) => {
          l.classList.toggle("active", l.getAttribute("href") === `#${sec.id}`);
        });
      }
    });
  }

  window.addEventListener("scroll", onScrollUpdate, { passive: true });
  onScrollUpdate();

  if (backToTop) {
    backToTop.addEventListener("click", () => {
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  }

  /* =========================================================================
     #7 DROPDOWN MENUS + MOBILE NAV
     ========================================================================= */
  const dropdowns = document.querySelectorAll(".nav-dropdown");
  dropdowns.forEach((dd) => {
    const trigger = dd.querySelector(".dropdown-trigger");
    trigger.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = !dd.classList.contains("open");
      dropdowns.forEach((other) => {
        other.classList.remove("open");
        other.querySelector(".dropdown-trigger")?.setAttribute("aria-expanded", "false");
      });
      if (willOpen) {
        dd.classList.add("open");
        trigger.setAttribute("aria-expanded", "true");
      }
    });
  });

  document.addEventListener("click", () => {
    dropdowns.forEach((dd) => {
      dd.classList.remove("open");
      dd.querySelector(".dropdown-trigger")?.setAttribute("aria-expanded", "false");
    });
  });

  const mobileBtn = document.getElementById("mobile-menu-btn");
  const navLinksWrap = document.getElementById("nav-links");
  if (mobileBtn && navLinksWrap) {
    mobileBtn.addEventListener("click", () => {
      navLinksWrap.classList.toggle("mobile-open");
    });
    navLinksWrap.querySelectorAll("a").forEach((a) => {
      a.addEventListener("click", () => navLinksWrap.classList.remove("mobile-open"));
    });
  }

  /* =========================================================================
     AI CLASSIFIER STUDIO (Upload, Camera, Instant Samples, Compare Mode)
     ========================================================================= */
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const dropPlaceholder = document.getElementById("drop-placeholder");
  const previewWrapper = document.getElementById("preview-wrapper");
  const previewImage = document.getElementById("preview-image");
  const fileLabel = document.getElementById("file-label");
  const clearBtn = document.getElementById("clear-btn");
  const predictForm = document.getElementById("predict-form");
  const predictBtn = document.getElementById("predict-btn");
  const btnText = predictBtn.querySelector(".btn-text");
  const spinner = predictBtn.querySelector(".spinner");
  const errorBox = document.getElementById("error-box");
  const resultEmpty = document.getElementById("result-empty");
  const resultContent = document.getElementById("result-content");
  const historyBar = document.getElementById("history-bar");
  const historyItems = document.getElementById("history-items");

  const modeButtons = document.querySelectorAll(".mode-btn");
  const sampleChips = document.querySelectorAll(".sample-chip");

  // Upload vs Camera tabs
  const tabUploadBtn = document.getElementById("tab-upload-btn");
  const tabCameraBtn = document.getElementById("tab-camera-btn");
  const uploadModePanel = document.getElementById("upload-mode-panel");
  const cameraModePanel = document.getElementById("camera-mode-panel");
  const cameraVideo = document.getElementById("camera-video");
  const cameraCanvas = document.getElementById("camera-canvas");
  const cameraPlaceholder = document.getElementById("camera-placeholder");
  const cameraControls = document.getElementById("camera-controls");
  const startCameraBtn = document.getElementById("start-camera-btn");
  const captureBtn = document.getElementById("capture-btn");
  const stopCameraBtn = document.getElementById("stop-camera-btn");

  let selectedMode = "resnet50";
  let selectedFile = null;
  let selectedSampleId = null;
  let cameraStream = null;
  const sessionHistory = [];

  function esc(str) {
    const div = document.createElement("div");
    div.textContent = String(str ?? "");
    return div.innerHTML;
  }

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.remove("hidden");
  }

  function hideError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function setLoading(isLoading) {
    predictBtn.disabled = isLoading || (!selectedFile && !selectedSampleId);
    spinner.classList.toggle("hidden", !isLoading);
    btnText.textContent = isLoading ? "Menganalisis Motif Batik..." : "Analisis Motif Batik";
  }

  function clearSampleSelection() {
    sampleChips.forEach((chip) => chip.classList.remove("selected"));
    selectedSampleId = null;
  }

  function showPreview(src, label) {
    previewImage.src = src;
    fileLabel.textContent = label;
    dropPlaceholder.classList.add("hidden");
    previewWrapper.classList.remove("hidden");
    predictBtn.disabled = false;
    hideError();
  }

  function resetSelection() {
    selectedFile = null;
    clearSampleSelection();
    fileInput.value = "";
    previewImage.src = "";
    previewWrapper.classList.add("hidden");
    dropPlaceholder.classList.remove("hidden");
    predictBtn.disabled = true;
    hideError();
  }

  function stopCamera() {
    if (cameraStream) {
      cameraStream.getTracks().forEach((tr) => tr.stop());
      cameraStream = null;
    }
    if (cameraVideo) cameraVideo.srcObject = null;
    cameraPlaceholder?.classList.remove("hidden");
    cameraControls?.classList.add("hidden");
  }

  tabUploadBtn?.addEventListener("click", () => {
    stopCamera();
    tabUploadBtn.classList.add("active");
    tabCameraBtn.classList.remove("active");
    uploadModePanel.classList.remove("hidden");
    cameraModePanel.classList.add("hidden");
  });

  tabCameraBtn?.addEventListener("click", () => {
    tabCameraBtn.classList.add("active");
    tabUploadBtn.classList.remove("active");
    cameraModePanel.classList.remove("hidden");
    uploadModePanel.classList.add("hidden");
    hideError();
  });

  startCameraBtn?.addEventListener("click", async () => {
    hideError();
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showError("Browser Anda tidak mendukung akses kamera langsung.");
        return;
      }
      cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
      });
      cameraVideo.srcObject = cameraStream;
      cameraPlaceholder.classList.add("hidden");
      cameraControls.classList.remove("hidden");
    } catch (_err) {
      showError("Izin kamera ditolak atau perangkat kamera tidak tersedia.");
    }
  });

  stopCameraBtn?.addEventListener("click", stopCamera);

  captureBtn?.addEventListener("click", () => {
    if (!cameraVideo.videoWidth) return;
    cameraCanvas.width = cameraVideo.videoWidth;
    cameraCanvas.height = cameraVideo.videoHeight;
    cameraCanvas.getContext("2d").drawImage(cameraVideo, 0, 0);
    cameraCanvas.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], "kamera_batik.jpg", { type: "image/jpeg" });
      stopCamera();
      tabUploadBtn.click();
      handleFile(file);
      submitPrediction();
    }, "image/jpeg", 0.92);
  });

  function handleFile(file) {
    if (!file) return;
    const validTypes = ["image/jpeg", "image/png", "image/webp"];
    const validExt = /\.(jpe?g|png|webp)$/i.test(file.name);
    if (!validTypes.includes(file.type) && !validExt) {
      showError("Format file harus .jpg, .jpeg, .png, atau .webp.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      showError("Ukuran file melebihi batas maksimal 10 MB.");
      return;
    }
    clearSampleSelection();
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      showPreview(e.target.result, `${file.name} (${(file.size / 1024).toFixed(0)} KB)`);
    };
    reader.readAsDataURL(file);
  }

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      modeButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      selectedMode = btn.dataset.mode;
    });
  });

  dropZone.addEventListener("click", (e) => {
    if (e.target === clearBtn) return;
    fileInput.click();
  });

  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });

  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files?.length > 0) handleFile(e.dataTransfer.files[0]);
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files?.length > 0) handleFile(fileInput.files[0]);
  });

  clearBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    resetSelection();
  });

  function triggerSamplePrediction(sampleId) {
    const chip = document.querySelector(`.sample-chip[data-sample-id="${sampleId}"]`);
    if (!chip) return;
    tabUploadBtn?.click();
    selectedFile = null;
    fileInput.value = "";
    clearSampleSelection();
    chip.classList.add("selected");
    selectedSampleId = sampleId;
    showPreview(chip.dataset.sampleUrl, `Sampel Uji: ${chip.dataset.sampleName}`);
    submitPrediction();
  }

  sampleChips.forEach((chip) => {
    chip.addEventListener("click", () => triggerSamplePrediction(chip.dataset.sampleId));
  });

  document.querySelectorAll("[data-quick-predict]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.quickPredict;
      document.getElementById("classifier")?.scrollIntoView({ behavior: "smooth" });
      setTimeout(() => triggerSamplePrediction(id), 350);
    });
  });

  function renderProbabilities(probs) {
    return probs
      .map(
        (item, idx) => `
      <div class="prob-row ${idx === 0 ? "top" : ""}">
        <div class="prob-row-top">
          <span class="prob-name">${esc(item.display_name)}</span>
          <span class="prob-val">${item.probability.toFixed(2)}%</span>
        </div>
        <div class="prob-track">
          <div class="prob-fill" style="width: ${Math.max(item.probability, 1.5)}%"></div>
        </div>
      </div>`
      )
      .join("");
  }

  function pushSessionHistory(pred) {
    sessionHistory.unshift(`${pred.display_name.replace("Batik ", "")} (${pred.confidence.toFixed(0)}%)`);
    if (sessionHistory.length > 5) sessionHistory.pop();
    historyItems.innerHTML = sessionHistory.map((h) => `<span class="history-pill">${esc(h)}</span>`).join("");
    historyBar.classList.remove("hidden");
  }

  function renderResult(data) {
    const p = data.primary;
    let compareHtml = "";
    let lowConfHtml = "";

    if (p.low_confidence) {
      lowConfHtml = `
        <div class="low-conf-banner">
          Keyakinan di bawah 65% — pastikan foto fokus pada pola kain batik yang terang atau termasuk dalam 5 motif target.
        </div>`;
    }

    if (data.mode === "compare" && data.secondary) {
      const s = data.secondary;
      const bannerClass = data.agreement ? "agree" : "differ";
      const bannerText = data.agreement
        ? `Kedua model sepakat memprediksi ${p.display_name}.`
        : `Perbedaan model: ResNet50 memprediksi ${p.display_name}, sedangkan Custom CNN memprediksi ${s.display_name}.`;

      compareHtml = `
        <div class="compare-banner ${bannerClass}">${esc(bannerText)}</div>
        <div class="compare-cards">
          <div class="compare-mini-card winner">
            <div class="cm-label">Transfer Learning ResNet50</div>
            <div class="cm-motif">${esc(p.display_name)}</div>
            <div class="cm-stats">${p.confidence.toFixed(2)}% · ${p.inference_ms} ms</div>
          </div>
          <div class="compare-mini-card">
            <div class="cm-label">Custom CNN</div>
            <div class="cm-motif">${esc(s.display_name)}</div>
            <div class="cm-stats">${s.confidence.toFixed(2)}% · ${s.inference_ms} ms</div>
          </div>
        </div>`;
    }

    resultContent.innerHTML = `
      ${lowConfHtml}
      ${compareHtml}
      <div class="pred-header">
        <div>
          <span class="pred-model-tag">${esc(p.model_label)} • ${p.inference_ms} ms</span>
          <h3 class="pred-title">${esc(p.display_name)}</h3>
          <div class="pred-region">
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.2">
              <path d="M12 21s-7-5.5-7-11a7 7 0 1114 0c0 5.5-7 11-7 11z" />
              <circle cx="12" cy="10" r="2.5" />
            </svg>
            ${esc(p.region)}
          </div>
        </div>
        <div class="confidence-pill ${p.low_confidence ? "warn" : ""}">
          <span class="conf-num">${p.confidence.toFixed(1)}%</span>
          <span class="conf-lbl">Keyakinan AI</span>
        </div>
      </div>

      <div class="philosophy-box">
        <h4>Filosofi &amp; Makna Budaya</h4>
        <p>${esc(p.philosophy)}</p>
      </div>

      <div class="cultural-mini-grid">
        <div class="cultural-mini">
          <strong>Ciri Visual Khas</strong>
          ${esc(p.visual_characteristics)}
        </div>
        <div class="cultural-mini">
          <strong>Penggunaan Tradisional</strong>
          ${esc(p.traditional_usage)}
        </div>
      </div>

      <div class="probs-block">
        <h4>Distribusi Probabilitas 5 Kelas (${esc(p.model_label)})</h4>
        ${renderProbabilities(p.probabilities)}
      </div>
    `;

    resultEmpty.classList.add("hidden");
    resultContent.classList.remove("hidden");
    pushSessionHistory(p);
  }

  async function submitPrediction() {
    if (!selectedFile && !selectedSampleId) return;
    hideError();
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append("model", selectedMode);
      if (selectedSampleId) {
        formData.append("sample_id", selectedSampleId);
      } else {
        formData.append("image", selectedFile);
      }
      const res = await fetch("/api/predict", { method: "POST", body: formData });
      const payload = await res.json();
      if (!res.ok) {
        showError(payload.error || "Terjadi kesalahan saat memproses citra.");
        return;
      }
      renderResult(payload);
    } catch (_err) {
      showError("Tidak dapat terhubung ke server Flask. Pastikan aplikasi berjalan.");
    } finally {
      setLoading(false);
    }
  }

  predictForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitPrediction();
  });

  /* =========================================================================
     INTERACTIVE MINI QUIZ: TEBAK MOTIF BATIK
     ========================================================================= */
  const quizImg = document.getElementById("quiz-img");
  const quizStepBadge = document.getElementById("quiz-step-badge");
  const quizHint = document.getElementById("quiz-hint");
  const quizOptions = document.getElementById("quiz-options");
  const quizFeedback = document.getElementById("quiz-feedback");
  const quizScoreEl = document.getElementById("quiz-score");
  const quizTotalEl = document.getElementById("quiz-total");
  const quizNextBtn = document.getElementById("quiz-next-btn");
  const quizResetBtn = document.getElementById("quiz-reset-btn");

  let quizOrder = [];
  let quizIndex = 0;
  let quizScore = 0;

  function shuffle(arr) {
    const copy = [...arr];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  }

  function renderQuizQuestion() {
    if (!MOTIFS.length || !quizOptions) return;
    const target = quizOrder[quizIndex];
    quizImg.src = target.sample_url;
    quizStepBadge.textContent = `Soal ${quizIndex + 1} / ${quizOrder.length}`;
    quizHint.textContent = `Asal: ${target.region} — "${target.visual_characteristics.slice(0, 95)}…"`;
    quizFeedback.classList.add("hidden");
    quizNextBtn.classList.add("hidden");
    quizResetBtn.classList.add("hidden");

    const distractors = shuffle(MOTIFS.filter((m) => m.id !== target.id)).slice(0, 3);
    const choices = shuffle([target, ...distractors]);

    quizOptions.innerHTML = "";
    choices.forEach((choice) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quiz-opt-btn";
      btn.textContent = choice.display_name;
      btn.addEventListener("click", () => handleQuizAnswer(btn, choice, target));
      quizOptions.appendChild(btn);
    });
  }

  function handleQuizAnswer(clickedBtn, choice, target) {
    const allBtns = quizOptions.querySelectorAll(".quiz-opt-btn");
    allBtns.forEach((b) => {
      b.disabled = true;
      if (b.textContent === target.display_name) b.classList.add("correct");
    });

    if (choice.id === target.id) {
      quizScore += 1;
      quizScoreEl.textContent = String(quizScore);
      quizFeedback.innerHTML = `<strong>Tepat!</strong> Ini adalah <strong>${esc(target.display_name)}</strong> (${esc(target.region)}).`;
    } else {
      clickedBtn.classList.add("wrong");
      quizFeedback.innerHTML = `<strong>Belum tepat.</strong> Jawaban yang benar adalah <strong>${esc(target.display_name)}</strong> (${esc(target.region)}).`;
    }
    quizFeedback.classList.remove("hidden");

    if (quizIndex < quizOrder.length - 1) {
      quizNextBtn.classList.remove("hidden");
    } else {
      quizFeedback.innerHTML += `<br />Kuis selesai. Skor akhir Anda: <strong>${quizScore}/${quizOrder.length}</strong> (ResNet50 mencatat 5/5 pada sampel uji).`;
      quizResetBtn.classList.remove("hidden");
    }
  }

  function startQuiz() {
    quizOrder = shuffle(MOTIFS);
    quizIndex = 0;
    quizScore = 0;
    if (quizScoreEl) quizScoreEl.textContent = "0";
    if (quizTotalEl) quizTotalEl.textContent = String(quizOrder.length);
    renderQuizQuestion();
  }

  quizNextBtn?.addEventListener("click", () => {
    quizIndex += 1;
    renderQuizQuestion();
  });
  quizResetBtn?.addEventListener("click", startQuiz);
  startQuiz();

  /* =========================================================================
     SCROLL-LINKED CHOREOGRAPHY:
       01. MULTI-LAYER PARALLAX ([data-parallax-speed])
       02. PINNED STORYTELLING SECTION (#heritage)
       03. SCROLL-LINKED HORIZONTAL SCROLL GALLERY (#gallery)
     ========================================================================= */
  const parallaxEls = Array.from(document.querySelectorAll("[data-parallax-speed]"));

  // 02. Pinned Section State
  const pinnedSteps = Array.from(document.querySelectorAll(".pinned-step"));
  const pinnedImg = document.getElementById("pinned-img");
  const pinnedBadge = document.getElementById("pinned-badge");
  const pinnedCounter = document.getElementById("pinned-counter");
  const pinnedTitle = document.getElementById("pinned-title");
  const pinnedCaption = document.getElementById("pinned-caption");
  const pinnedDots = Array.from(document.querySelectorAll("[data-pdot]"));
  let activePinIndex = 0;

  function activatePinStep(idx) {
    if (idx === activePinIndex || !pinnedSteps[idx]) return;
    activePinIndex = idx;
    const step = pinnedSteps[idx];

    pinnedSteps.forEach((el, i) => el.classList.toggle("is-active", i === idx));
    pinnedDots.forEach((d, i) => d.classList.toggle("active", i === idx));

    if (pinnedBadge) pinnedBadge.textContent = step.dataset.pinBadge || "";
    if (pinnedCounter) pinnedCounter.textContent = `0${idx + 1} / 0${pinnedSteps.length}`;
    if (pinnedTitle) pinnedTitle.textContent = step.dataset.pinTitle || "";
    if (pinnedCaption) pinnedCaption.textContent = step.dataset.pinCaption || "";

    if (pinnedImg && step.dataset.pinImg && pinnedImg.getAttribute("src") !== step.dataset.pinImg) {
      pinnedImg.classList.add("is-swapping");
      setTimeout(() => {
        pinnedImg.src = step.dataset.pinImg;
        pinnedImg.classList.remove("is-swapping");
      }, 150);
    }
  }

  // 03. Horizontal Scroll Section State
  const hSection = document.getElementById("gallery");
  const hViewport = document.getElementById("horizontal-viewport");
  const hTrack = document.getElementById("gallery-track");
  const hCounter = document.getElementById("hscroll-counter");
  const hBarFill = document.getElementById("hscroll-bar-fill");
  const hCards = Array.from(document.querySelectorAll(".h-card"));
  let hMaxShift = 0;
  let hTargetX = 0;
  let hCurrentX = 0;

  function isDesktopScrollMode() {
    return window.innerWidth > 980 && !prefersReducedMotion;
  }

  function recalcHorizontalRunway() {
    if (!hSection || !hTrack || !hViewport) return;
    if (!isDesktopScrollMode()) {
      hSection.style.height = "auto";
      hTrack.style.transform = "none";
      hMaxShift = 0;
      return;
    }
    hMaxShift = Math.max(hTrack.scrollWidth - hViewport.clientWidth, 0);
    // Runway height gives crisp 1:1 natural scroll speed across all 5 cards
    hSection.style.height = `${Math.round(window.innerHeight + hMaxShift * 1.05)}px`;
  }

  function updateScrollEffects() {
    const vh = window.innerHeight;

    // 01. Multi-layer Parallax Elements
    if (isDesktopScrollMode()) {
      parallaxEls.forEach((el) => {
        const speed = parseFloat(el.dataset.parallaxSpeed || "0");
        const rect = el.getBoundingClientRect();
        const centerOffset = rect.top + rect.height / 2 - vh / 2;
        const shiftY = Math.max(Math.min(centerOffset * speed, 42), -42);
        el.style.transform = `translate3d(0, ${shiftY.toFixed(1)}px, 0)`;
      });
    } else {
      parallaxEls.forEach((el) => {
        el.style.transform = "";
      });
    }

    // 02. Pinned Storytelling Active Chapter Detection
    if (pinnedSteps.length) {
      let bestIdx = activePinIndex;
      let bestDist = Infinity;
      const anchorY = vh * 0.42;
      pinnedSteps.forEach((step, i) => {
        const rect = step.getBoundingClientRect();
        const mid = rect.top + rect.height / 2;
        const dist = Math.abs(mid - anchorY);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = i;
        }
      });
      activatePinStep(bestIdx);
    }

    // 03. Horizontal Scroll Progress Computation
    if (hSection && hTrack && isDesktopScrollMode() && hMaxShift > 0) {
      const rect = hSection.getBoundingClientRect();
      const totalTravel = Math.max(hSection.offsetHeight - vh, 1);
      const progress = Math.min(Math.max(-rect.top / totalTravel, 0), 1);
      hTargetX = progress * hMaxShift;

      const cardIndex = Math.min(hCards.length, Math.max(1, Math.round(progress * (hCards.length - 1)) + 1));
      if (hCounter) hCounter.textContent = `0${cardIndex} / 0${hCards.length}`;
      if (hBarFill) hBarFill.style.width = `${(20 + progress * 80).toFixed(1)}%`;
    }
  }

  function animateHorizontalTrack() {
    if (hTrack && isDesktopScrollMode() && hMaxShift > 0) {
      hCurrentX += (hTargetX - hCurrentX) * 0.12;
      hTrack.style.transform = `translate3d(${-hCurrentX.toFixed(2)}px, 0, 0)`;
    }
    requestAnimationFrame(animateHorizontalTrack);
  }

  window.addEventListener("resize", () => {
    recalcHorizontalRunway();
    updateScrollEffects();
  });
  window.addEventListener("scroll", updateScrollEffects, { passive: true });
  recalcHorizontalRunway();
  updateScrollEffects();
  requestAnimationFrame(animateHorizontalTrack);

  // Horizontal arrow controls: scroll smoothly vertically on desktop, or horizontally on mobile
  function stepHorizontalGallery(direction) {
    if (!hSection || !hCards.length) return;
    if (!isDesktopScrollMode()) {
      hViewport?.scrollBy({ left: direction * 320, behavior: "smooth" });
      return;
    }
    const vh = window.innerHeight;
    const totalTravel = Math.max(hSection.offsetHeight - vh, 1);
    const stepScroll = totalTravel / Math.max(hCards.length - 1, 1);
    const currentProgress = Math.min(Math.max(-hSection.getBoundingClientRect().top / totalTravel, 0), 1);
    const currentIdx = Math.round(currentProgress * (hCards.length - 1));
    const nextIdx = Math.min(hCards.length - 1, Math.max(0, currentIdx + direction));
    const targetTop = hSection.offsetTop + nextIdx * stepScroll;
    window.scrollTo({ top: targetTop, behavior: "smooth" });
  }

  document.getElementById("gallery-prev")?.addEventListener("click", () => stepHorizontalGallery(-1));
  document.getElementById("gallery-next")?.addEventListener("click", () => stepHorizontalGallery(1));

  /* =========================================================================
     MOTIF DETAIL MODAL
     ========================================================================= */
  const motifModal = document.getElementById("motif-modal");
  const motifModalBody = document.getElementById("motif-modal-body");
  const motifModalClose = document.getElementById("motif-modal-close");

  function openMotifModal(id) {
    const m = MOTIF_MAP[id];
    if (!m || !motifModal) return;
    const swatches = (m.palette || [])
      .map((hex) => `<span class="swatch" style="background:${hex}"></span>`)
      .join("");
    motifModalBody.innerHTML = `
      <div class="motif-modal-grid">
        <img src="${esc(m.sample_url)}" alt="${esc(m.display_name)}" />
        <div class="motif-modal-content">
          <p class="section-label" style="margin-bottom:0.2rem">${esc(m.region)}</p>
          <h3 id="modal-motif-title">${esc(m.display_name)}</h3>
          <div class="palette-dots" style="margin-bottom:0.85rem">${swatches}</div>
          <p><strong>Filosofi:</strong> ${esc(m.philosophy)}</p>
          <p><strong>Ciri Visual:</strong> ${esc(m.visual_characteristics)}</p>
          <p><strong>Penggunaan Tradisional:</strong> ${esc(m.traditional_usage)}</p>
          <div style="margin-top:1.1rem">
            <button type="button" class="btn-primary" id="modal-predict-btn">
              Uji Motif Ini di BatikVision AI
            </button>
          </div>
        </div>
      </div>`;
    motifModal.classList.remove("hidden");
    document.getElementById("modal-predict-btn")?.addEventListener("click", () => {
      motifModal.classList.add("hidden");
      document.getElementById("classifier")?.scrollIntoView({ behavior: "smooth" });
      setTimeout(() => triggerSamplePrediction(id), 350);
    });
  }

  document.querySelectorAll("[data-open-motif]").forEach((el) => {
    el.addEventListener("click", () => openMotifModal(el.dataset.openMotif));
  });
  motifModalClose?.addEventListener("click", () => motifModal.classList.add("hidden"));
  motifModal?.addEventListener("click", (e) => {
    if (e.target === motifModal) motifModal.classList.add("hidden");
  });

  /* =========================================================================
     EVALUATION CHARTS TABS + CLICK-TO-ZOOM LIGHTBOX MODAL
     ========================================================================= */
  const chartTabs = document.querySelectorAll(".chart-tab");
  const activePlotImg = document.getElementById("active-plot-img");
  const activePlotCaption = document.getElementById("active-plot-caption");
  const chartStage = document.getElementById("chart-stage");
  const lightboxModal = document.getElementById("lightbox-modal");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxCaption = document.getElementById("lightbox-caption");
  const lightboxClose = document.getElementById("lightbox-close");

  chartTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      chartTabs.forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      if (activePlotImg) activePlotImg.src = `/static/plots/${tab.dataset.plot}`;
      if (activePlotCaption) activePlotCaption.textContent = tab.dataset.caption;
    });
  });

  chartStage?.addEventListener("click", () => {
    if (!activePlotImg || !lightboxModal) return;
    lightboxImg.src = activePlotImg.src;
    lightboxCaption.textContent = activePlotCaption?.textContent || "";
    lightboxModal.classList.remove("hidden");
  });

  lightboxClose?.addEventListener("click", () => lightboxModal.classList.add("hidden"));
  lightboxModal?.addEventListener("click", (e) => {
    if (e.target === lightboxModal) lightboxModal.classList.add("hidden");
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      motifModal?.classList.add("hidden");
      lightboxModal?.classList.add("hidden");
    }
  });
})();
