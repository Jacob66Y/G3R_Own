/* ==========================================================================
   G3R Project Page — Interactive Logic
   ========================================================================== */

(function () {
  "use strict";

  /* ------------------------------------------------------------------------
     1. Video Showcase with Graceful Animated Motion Preview Fallback
     ------------------------------------------------------------------------ */
  const VIDEO_CLIPS = {
    teaser: {
      src: "assets/videos/teaser_demo.mp4",
      poster: "assets/images/teaser.png",
      title: "Overview & In-Situ Compositional Reconstruction",
      caption:
        "From unposed RGB images, G³R reconstructs textured objects and background in situ using positive and negative 3D box prompts—no instance masks required.",
      hint: "assets/videos/teaser_demo.mp4",
    },
    scannet: {
      src: "assets/videos/scannet_flythrough.mp4",
      poster: "assets/images/scannet_comparison_3x5.png",
      title: "ScanNet++ Real-World Scene Reconstruction",
      caption:
        "Full-scene reconstruction with CuTR-predicted 3D boxes on cluttered ScanNet++ rooms, recovering fine object geometry and clean occluded background surfaces.",
      hint: "assets/videos/scannet_flythrough.mp4",
    },
    scrream: {
      src: "assets/videos/scrream_compositional.mp4",
      poster: "assets/images/scrream_obj.png",
      title: "SCRREAM Compositional Object Separation",
      caption:
        "Antithetical spatial prompts separate densely packed desk and bedroom objects cleanly without duplicated geometry or mask leakage.",
      hint: "assets/videos/scrream_compositional.mp4",
    },
    granularity: {
      src: "assets/videos/granularity_editing.mp4",
      poster: "assets/images/granularity_control.png",
      title: "Controllable Decomposition Granularity & Robustness",
      caption:
        "Swap coarse, fine, or jittered 3D bounding boxes at inference time to merge or split reconstructed components without retraining.",
      hint: "assets/videos/granularity_editing.mp4",
    },
  };

  function initVideoShowcase() {
    const videoEl = document.getElementById("showcase-video");
    const fallbackEl = document.getElementById("video-fallback");
    const fallbackImg = document.getElementById("video-fallback-img");
    const fallbackTitle = document.getElementById("video-fallback-title");
    const fallbackHint = document.getElementById("video-fallback-hint");
    const captionEl = document.getElementById("video-caption");
    const playToggle = document.getElementById("video-play-toggle");
    const tabBtns = document.querySelectorAll("[data-video-tab]");

    if (!videoEl || !fallbackEl) return;

    let isMotionPaused = false;

    function showFallback(clip) {
      videoEl.style.display = "none";
      fallbackImg.src = clip.poster;
      fallbackImg.alt = clip.title;
      fallbackTitle.textContent = clip.title;
      fallbackHint.textContent = "Drop " + clip.hint;
      fallbackEl.classList.add("active");
    }

    function showNativeVideo() {
      fallbackEl.classList.remove("active");
      videoEl.style.display = "block";
    }

    function loadClip(key) {
      const clip = VIDEO_CLIPS[key] || VIDEO_CLIPS.teaser;
      tabBtns.forEach((b) =>
        b.classList.toggle("active", b.dataset.videoTab === key)
      );
      captionEl.innerHTML =
        "<strong>" + clip.title + ":</strong> " + clip.caption;

      // Try loading native MP4; if unavailable, seamlessly switch to animated preview
      showFallback(clip);
      videoEl.pause();
      videoEl.poster = clip.poster;
      videoEl.src = clip.src;
      videoEl.load();

      videoEl.onloadeddata = () => {
        showNativeVideo();
        videoEl.play().catch(() => {});
      };
      videoEl.onerror = () => {
        showFallback(clip);
      };
    }

    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => loadClip(btn.dataset.videoTab));
    });

    if (playToggle) {
      playToggle.addEventListener("click", () => {
        isMotionPaused = !isMotionPaused;
        fallbackEl.classList.toggle("paused", isMotionPaused);
        playToggle.textContent = isMotionPaused ? "▶" : "❚❚";
        playToggle.setAttribute(
          "aria-label",
          isMotionPaused ? "Resume preview" : "Pause preview"
        );
      });
    }

    loadClip("teaser");
  }

  /* ------------------------------------------------------------------------
     2. Interactive Left-Right Image Comparison Sliders
     ------------------------------------------------------------------------ */
  class BeforeAfterSlider {
    constructor(config) {
      this.root = document.getElementById(config.rootId);
      if (!this.root) return;

      this.scenes = config.scenes;
      this.currentScene = Object.keys(this.scenes)[0];
      this.pos = 50;
      this.dragging = false;
      this.sweeping = false;
      this.sweepDir = 1;
      this.rafId = null;

      this.sliderEl = this.root.querySelector(".ba-slider");
      this.imgRight = this.root.querySelector(".ba-img-base");
      this.overlay = this.root.querySelector(".ba-overlay");
      this.imgLeft = this.root.querySelector(".ba-overlay img");
      this.divider = this.root.querySelector(".ba-divider");
      this.handle = this.root.querySelector(".ba-handle");
      this.labelLeft = this.root.querySelector(".ba-label-left");
      this.labelRight = this.root.querySelector(".ba-label-right");
      this.selectLeft = this.root.querySelector(".select-left");
      this.selectRight = this.root.querySelector(".select-right");
      this.sceneBtns = this.root.querySelectorAll("[data-scene]");
      this.sweepBtn = this.root.querySelector(".sweep-btn");
      this.noteEl = this.root.querySelector(".compare-note");

      this.bindEvents();
      this.setScene(this.currentScene);
      this.setPosition(50);
    }

    bindEvents() {
      const updateFromClientX = (clientX) => {
        const rect = this.sliderEl.getBoundingClientRect();
        const pct = ((clientX - rect.left) / rect.width) * 100;
        this.setPosition(Math.max(2, Math.min(98, pct)));
      };

      this.sliderEl.addEventListener("pointerdown", (e) => {
        this.stopSweep();
        this.dragging = true;
        this.sliderEl.classList.add("dragging");
        this.sliderEl.setPointerCapture(e.pointerId);
        updateFromClientX(e.clientX);
      });

      this.sliderEl.addEventListener("pointermove", (e) => {
        if (!this.dragging) return;
        updateFromClientX(e.clientX);
      });

      const endDrag = () => {
        this.dragging = false;
        this.sliderEl.classList.remove("dragging");
      };
      this.sliderEl.addEventListener("pointerup", endDrag);
      this.sliderEl.addEventListener("pointercancel", endDrag);

      this.sliderEl.addEventListener("keydown", (e) => {
        if (e.key === "ArrowLeft") {
          this.stopSweep();
          this.setPosition(Math.max(2, this.pos - 4));
        } else if (e.key === "ArrowRight") {
          this.stopSweep();
          this.setPosition(Math.min(98, this.pos + 4));
        }
      });

      this.sceneBtns.forEach((btn) => {
        btn.addEventListener("click", () => this.setScene(btn.dataset.scene));
      });

      this.selectLeft.addEventListener("change", () => this.updateImages());
      this.selectRight.addEventListener("change", () => this.updateImages());

      if (this.sweepBtn) {
        this.sweepBtn.addEventListener("click", () => {
          if (this.sweeping) this.stopSweep();
          else this.startSweep();
        });
      }
    }

    setScene(sceneKey) {
      const scene = this.scenes[sceneKey];
      if (!scene) return;
      this.currentScene = sceneKey;

      this.sceneBtns.forEach((btn) =>
        btn.classList.toggle("active", btn.dataset.scene === sceneKey)
      );

      // Populate left/right method dropdowns
      const prevLeft = this.selectLeft.value;
      const prevRight = this.selectRight.value;
      const keys = Object.keys(scene.methods);

      const populate = (sel, preferred, fallback) => {
        sel.innerHTML = "";
        keys.forEach((k) => {
          const opt = document.createElement("option");
          opt.value = k;
          opt.textContent = scene.methods[k].label;
          sel.appendChild(opt);
        });
        sel.value = keys.includes(preferred) ? preferred : fallback;
      };

      populate(this.selectLeft, prevLeft, scene.defaultLeft);
      populate(this.selectRight, prevRight, scene.defaultRight);

      if (this.noteEl) this.noteEl.textContent = scene.note;
      this.updateImages();
    }

    updateImages() {
      const scene = this.scenes[this.currentScene];
      const leftM = scene.methods[this.selectLeft.value];
      const rightM = scene.methods[this.selectRight.value];
      if (!leftM || !rightM) return;

      this.imgLeft.src = leftM.src;
      this.imgLeft.alt = scene.title + " - " + leftM.label;
      this.imgRight.src = rightM.src;
      this.imgRight.alt = scene.title + " - " + rightM.label;

      this.labelLeft.textContent = leftM.label;
      this.labelRight.textContent = rightM.label;
    }

    setPosition(pct) {
      this.pos = pct;
      const rightClip = 100 - pct;
      this.overlay.style.clipPath = `inset(0 ${rightClip}% 0 0)`;
      this.divider.style.left = `${pct}%`;
      this.handle.style.left = `${pct}%`;
    }

    startSweep() {
      this.sweeping = true;
      if (this.sweepBtn) {
        this.sweepBtn.classList.add("active");
        this.sweepBtn.textContent = "❚❚ Stop Auto-Sweep";
      }
      const step = () => {
        if (!this.sweeping) return;
        this.pos += this.sweepDir * 0.45;
        if (this.pos >= 86) {
          this.pos = 86;
          this.sweepDir = -1;
        } else if (this.pos <= 14) {
          this.pos = 14;
          this.sweepDir = 1;
        }
        this.setPosition(this.pos);
        this.rafId = requestAnimationFrame(step);
      };
      this.rafId = requestAnimationFrame(step);
    }

    stopSweep() {
      this.sweeping = false;
      if (this.rafId) cancelAnimationFrame(this.rafId);
      if (this.sweepBtn) {
        this.sweepBtn.classList.remove("active");
        this.sweepBtn.textContent = "⇄ Auto-Sweep";
      }
    }
  }

  function initSliders() {
    // Scene-level slider (ScanNet++)
    new BeforeAfterSlider({
      rootId: "scene-compare",
      scenes: {
        classroom: {
          title: "ScanNet++ Classroom",
          defaultLeft: "genrecon",
          defaultRight: "ours_mesh",
          note: "Notice the crisp chair backrest, thin metal legs, and clean table geometry compared to GenRecon and incomplete GT scan meshes.",
          methods: {
            genrecon: {
              label: "GenRecon",
              src: "assets/comparisons/scannet_classroom_genrecon.jpg",
            },
            ours_mesh: {
              label: "G³R (Ours, Instance Mesh)",
              src: "assets/comparisons/scannet_classroom_ours_mesh.jpg",
            },
            gt_mesh: {
              label: "GT Scan Mesh",
              src: "assets/comparisons/scannet_classroom_gt_mesh.jpg",
            },
            ours_textured: {
              label: "G³R (Ours, Textured)",
              src: "assets/comparisons/scannet_classroom_ours_textured.jpg",
            },
            gt_rgb: {
              label: "GT RGB Image",
              src: "assets/comparisons/scannet_classroom_gt_rgb.jpg",
            },
          },
        },
        dining: {
          title: "ScanNet++ Dining Room",
          defaultLeft: "genrecon",
          defaultRight: "ours_mesh",
          note: "G³R separates each chair, table, potted plant, and shelf items cleanly while recovering fine bookshelf contents lost in GenRecon.",
          methods: {
            genrecon: {
              label: "GenRecon",
              src: "assets/comparisons/scannet_dining_genrecon.jpg",
            },
            ours_mesh: {
              label: "G³R (Ours, Instance Mesh)",
              src: "assets/comparisons/scannet_dining_ours_mesh.jpg",
            },
            gt_mesh: {
              label: "GT Scan Mesh",
              src: "assets/comparisons/scannet_dining_gt_mesh.jpg",
            },
            ours_textured: {
              label: "G³R (Ours, Textured)",
              src: "assets/comparisons/scannet_dining_ours_textured.jpg",
            },
            gt_rgb: {
              label: "GT RGB Image",
              src: "assets/comparisons/scannet_dining_gt_rgb.jpg",
            },
          },
        },
        lab: {
          title: "ScanNet++ Lab Workstation",
          defaultLeft: "genrecon",
          defaultRight: "ours_mesh",
          note: "Even in dense workstation clutter, G³R reconstructs clean keyboard keys, monitors, and shelving that exceed even the noisy GT scan mesh.",
          methods: {
            genrecon: {
              label: "GenRecon",
              src: "assets/comparisons/scannet_lab_genrecon.jpg",
            },
            ours_mesh: {
              label: "G³R (Ours, Instance Mesh)",
              src: "assets/comparisons/scannet_lab_ours_mesh.jpg",
            },
            gt_mesh: {
              label: "GT Scan Mesh",
              src: "assets/comparisons/scannet_lab_gt_mesh.jpg",
            },
            ours_textured: {
              label: "G³R (Ours, Textured)",
              src: "assets/comparisons/scannet_lab_ours_textured.jpg",
            },
            gt_rgb: {
              label: "GT RGB Image",
              src: "assets/comparisons/scannet_lab_gt_rgb.jpg",
            },
          },
        },
      },
    });

    // Object-level slider (SCRREAM & ScanNet++)
    new BeforeAfterSlider({
      rootId: "object-compare",
      scenes: {
        scrream_desk: {
          title: "SCRREAM Desk",
          defaultLeft: "shaper",
          defaultRight: "ours",
          note: "Even with GT masks, WorldSculpt and ShapeR hallucinate duplicated keyboard geometry from mask boundaries, while G³R cleanly separates every object without masks.",
          methods: {
            shaper: {
              label: "ShapeR (w/ GT Mask)",
              src: "assets/comparisons/scrream_desk_shaper.jpg",
            },
            worldsculpt: {
              label: "WorldSculpt (w/ GT Mask)",
              src: "assets/comparisons/scrream_desk_worldsculpt.jpg",
            },
            mvsam3d: {
              label: "MV-SAM3D (w/ GT Mask)",
              src: "assets/comparisons/scrream_desk_mvsam3d.jpg",
            },
            ours: {
              label: "G³R (Ours, Mask-Free)",
              src: "assets/comparisons/scrream_desk_ours.jpg",
            },
            gt: {
              label: "Ground Truth",
              src: "assets/comparisons/scrream_desk_gt.jpg",
            },
          },
        },
        scrream_bedroom: {
          title: "SCRREAM Bedroom",
          defaultLeft: "worldsculpt",
          defaultRight: "ours",
          note: "G³R accurately reconstructs the small mug on the shelf and the crisp bed geometry in situ, whereas MV-SAM3D misses the mug and WorldSculpt distorts shapes.",
          methods: {
            worldsculpt: {
              label: "WorldSculpt (w/ GT Mask)",
              src: "assets/comparisons/scrream_bedroom_worldsculpt.jpg",
            },
            shaper: {
              label: "ShapeR (w/ GT Mask)",
              src: "assets/comparisons/scrream_bedroom_shaper.jpg",
            },
            mvsam3d: {
              label: "MV-SAM3D (w/ GT Mask)",
              src: "assets/comparisons/scrream_bedroom_mvsam3d.jpg",
            },
            ours: {
              label: "G³R (Ours, Mask-Free)",
              src: "assets/comparisons/scrream_bedroom_ours.jpg",
            },
            gt: {
              label: "Ground Truth",
              src: "assets/comparisons/scrream_bedroom_gt.jpg",
            },
          },
        },
        scannet_monitors: {
          title: "ScanNet++ Monitors",
          defaultLeft: "worldsculpt",
          defaultRight: "ours",
          note: "G³R recovers even the small cup beneath the monitor stand while keeping monitors, keyboard, and desk cleanly separated.",
          methods: {
            worldsculpt: {
              label: "WorldSculpt",
              src: "assets/comparisons/scannet_monitors_worldsculpt.jpg",
            },
            shaper: {
              label: "ShapeR",
              src: "assets/comparisons/scannet_monitors_shaper.jpg",
            },
            mvsam3d: {
              label: "MV-SAM3D",
              src: "assets/comparisons/scannet_monitors_mvsam3d.jpg",
            },
            ours: {
              label: "G³R (Ours, Mask-Free)",
              src: "assets/comparisons/scannet_monitors_ours.jpg",
            },
            gt: {
              label: "GT Mesh",
              src: "assets/comparisons/scannet_monitors_gt.jpg",
            },
            rgb: {
              label: "Input RGB",
              src: "assets/comparisons/scannet_monitors_rgb.jpg",
            },
          },
        },
        scannet_cart: {
          title: "ScanNet++ Cluttered Cart",
          defaultLeft: "shaper",
          defaultRight: "ours",
          note: "Tightly clustered bottles on a rolling cart: G³R cleanly separates individual bottles without merging or noisy artifacts.",
          methods: {
            shaper: {
              label: "ShapeR",
              src: "assets/comparisons/scannet_cart_shaper.jpg",
            },
            worldsculpt: {
              label: "WorldSculpt",
              src: "assets/comparisons/scannet_cart_worldsculpt.jpg",
            },
            mvsam3d: {
              label: "MV-SAM3D",
              src: "assets/comparisons/scannet_cart_mvsam3d.jpg",
            },
            ours: {
              label: "G³R (Ours, Mask-Free)",
              src: "assets/comparisons/scannet_cart_ours.jpg",
            },
            gt: {
              label: "GT Mesh",
              src: "assets/comparisons/scannet_cart_gt.jpg",
            },
            rgb: {
              label: "Input RGB",
              src: "assets/comparisons/scannet_cart_rgb.jpg",
            },
          },
        },
      },
    });
  }

  /* ------------------------------------------------------------------------
     3. Interactive Antithetical Spatial Prompting Explainer
     ------------------------------------------------------------------------ */
  function initPromptingExplainer() {
    const modeBtns = document.querySelectorAll("[data-prompt-mode]");
    const formulaEl = document.getElementById("prompt-formula");
    const svgChairBox = document.getElementById("svg-box-chair");
    const svgTableBox = document.getElementById("svg-box-table");
    const svgLampBox = document.getElementById("svg-box-lamp");
    const svgChunkBox = document.getElementById("svg-box-chunk");
    const svgChairMesh = document.getElementById("svg-mesh-chair");
    const svgTableMesh = document.getElementById("svg-mesh-table");
    const svgLampMesh = document.getElementById("svg-mesh-lamp");
    const svgBgMesh = document.getElementById("svg-mesh-bg");
    const svgOutputLabel = document.getElementById("svg-output-label");

    if (!modeBtns.length || !svgChairBox) return;

    function setBoxStyle(el, role) {
      if (!el) return;
      if (role === "pos") {
        el.setAttribute("stroke", "#2f855a");
        el.setAttribute("fill", "rgba(79, 138, 91, 0.16)");
        el.setAttribute("stroke-dasharray", "none");
        el.setAttribute("stroke-width", "3");
        el.style.opacity = "1";
      } else if (role === "neg") {
        el.setAttribute("stroke", "#c85a50");
        el.setAttribute("fill", "rgba(210, 133, 124, 0.16)");
        el.setAttribute("stroke-dasharray", "6 4");
        el.setAttribute("stroke-width", "2.5");
        el.style.opacity = "1";
      } else {
        el.style.opacity = "0";
      }
    }

    function applyMode(mode) {
      modeBtns.forEach((b) =>
        b.classList.toggle("active", b.dataset.promptMode === mode)
      );

      if (mode === "object") {
        setBoxStyle(svgChairBox, "pos");
        setBoxStyle(svgTableBox, "neg");
        setBoxStyle(svgLampBox, "neg");
        setBoxStyle(svgChunkBox, "hidden");
        svgChairMesh.style.opacity = "1";
        svgTableMesh.style.opacity = "0.14";
        svgLampMesh.style.opacity = "0.14";
        svgBgMesh.style.opacity = "0.18";
        svgOutputLabel.textContent = "Output: Chair Mesh (in situ, neighbors excluded)";
        formulaEl.innerHTML =
          `<span class="tag-pos">B⁺ = {Chair}</span> &nbsp;|&nbsp; <span class="tag-neg">B⁻ = {Table, Lamp}</span> → Reconstructs Chair cleanly`;
      } else if (mode === "background") {
        setBoxStyle(svgChairBox, "neg");
        setBoxStyle(svgTableBox, "neg");
        setBoxStyle(svgLampBox, "neg");
        setBoxStyle(svgChunkBox, "pos");
        svgChairMesh.style.opacity = "0.12";
        svgTableMesh.style.opacity = "0.12";
        svgLampMesh.style.opacity = "0.12";
        svgBgMesh.style.opacity = "1";
        svgOutputLabel.textContent = "Output: Background + Unboxed Content (synchronized chunks)";
        formulaEl.innerHTML =
          `<span class="tag-pos">B⁺ = {Scene Chunk Sₖ}</span> &nbsp;|&nbsp; <span class="tag-neg">B⁻ = B_obj</span> → Leaves out all boxed objects`;
      } else if (mode === "group") {
        setBoxStyle(svgChairBox, "hidden");
        setBoxStyle(svgTableBox, "pos");
        setBoxStyle(svgLampBox, "pos");
        setBoxStyle(svgChunkBox, "hidden");
        svgChairMesh.style.opacity = "0.14";
        svgTableMesh.style.opacity = "1";
        svgLampMesh.style.opacity = "1";
        svgBgMesh.style.opacity = "0.18";
        svgOutputLabel.textContent = "Output: Merged Group (Table + Lamp as 1 component)";
        formulaEl.innerHTML =
          `<span class="tag-pos">B⁺ = {Coarse Box(Table + Lamp)}</span> &nbsp;|&nbsp; <span class="tag-neg">B⁻ = {Chair}</span> → Zero-shot merge`;
      }
    }

    modeBtns.forEach((btn) =>
      btn.addEventListener("click", () => applyMode(btn.dataset.promptMode))
    );
    applyMode("object");
  }

  /* ------------------------------------------------------------------------
     4. Dynamic Quantitative Data Visualizations (Chart.js)
     ------------------------------------------------------------------------ */
  const COLORS = {
    ours: "#314452",
    oursAccent: "#57948b",
    coral: "#d2857c",
    gold: "#d9ac63",
    blue: "#6e90b2",
    lavender: "#8e7ca5",
    muted: "#94a3b8",
  };

  let activeChart = null;
  let currentTab = "object";
  let objMetric = "cd";
  let sceneDataset = "scannetpp";
  let sceneGroup = "3d";
  let effScale = "log";

  function destroyChart() {
    if (activeChart) {
      activeChart.destroy();
      activeChart = null;
    }
  }

  function renderChart() {
    const canvas = document.getElementById("benchmark-chart");
    const subcontrols = document.getElementById("viz-subcontrols");
    const insight = document.getElementById("viz-insight");
    const tableContainer = document.getElementById("viz-table-container");
    if (!canvas) return;

    destroyChart();

    if (currentTab === "object") {
      subcontrols.innerHTML = `
        <div class="viz-subpills">
          <button class="subpill ${objMetric === "cd" ? "active" : ""}" data-obj-m="cd">Chamfer Distance (CD ↓)</button>
          <button class="subpill ${objMetric === "f2" ? "active" : ""}" data-obj-m="f2">F-Score @ 2cm (F@2 ↑)</button>
          <button class="subpill ${objMetric === "nc" ? "active" : ""}" data-obj-m="nc">Normal Consistency (NC ↑)</button>
        </div>
        <span style="font-size:0.82rem;color:#526274;">SCRREAM · 11 scenes · 170 object instances · 32 input views</span>
      `;
      subcontrols.querySelectorAll("[data-obj-m]").forEach((b) =>
        b.addEventListener("click", () => {
          objMetric = b.dataset.objM;
          renderChart();
        })
      );

      insight.innerHTML =
        "<strong>Key Takeaway:</strong> Without any input instance masks, <strong>G³R</strong> achieves <strong>0.0168 CD</strong> / <strong>0.7387 F@2</strong> / <strong>0.8114 NC</strong>—outperforming ShapeR even when ShapeR is supplied with <em>ground-truth</em> masks (<strong>-22.2% CD</strong>, <strong>+6.2% F@2</strong>).";

      const labels = [
        "MV-SAM3D (PR)",
        "WorldSculpt (PR)",
        "ShapeR (PR)",
        "MV-SAM3D (GT)",
        "WorldSculpt (GT)",
        "ShapeR (GT)",
        "G³R (Ours, Obj)",
        "GenRecon (Crop)",
        "GGGS (Crop)",
        "VGGT (Crop)",
        "G³R (Ours, Scene)",
      ];

      const seriesMap = {
        cd: {
          label: "Chamfer Distance (m, lower is better ↓)",
          data: [0.0356, 0.0266, 0.0242, 0.0287, 0.0297, 0.0216, 0.0168, 0.0586, 0.0270, 0.0219, 0.0153],
        },
        f2: {
          label: "F-Score @ 2cm (higher is better ↑)",
          data: [0.5402, 0.6233, 0.6526, 0.5899, 0.6469, 0.6765, 0.7387, 0.3088, 0.5999, 0.6875, 0.7719],
        },
        nc: {
          label: "Normal Consistency (higher is better ↑)",
          data: [0.7163, 0.7624, 0.7686, 0.7433, 0.7722, 0.7814, 0.8114, 0.5117, 0.6419, 0.7045, 0.8316],
        },
      };

      const bgColors = labels.map((l) =>
        l.includes("G³R (Ours, Scene)")
          ? COLORS.oursAccent
          : l.includes("G³R")
          ? COLORS.ours
          : l.includes("(GT)")
          ? COLORS.blue
          : l.includes("(Crop)")
          ? COLORS.gold
          : COLORS.muted
      );

      if (window.Chart) {
        activeChart = new Chart(canvas, {
          type: "bar",
          data: {
            labels,
            datasets: [
              {
                label: seriesMap[objMetric].label,
                data: seriesMap[objMetric].data,
                backgroundColor: bgColors,
                borderRadius: 7,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 650, easing: "easeOutQuart" },
            plugins: {
              legend: { display: true, position: "top" },
            },
            scales: {
              y: { beginAtZero: true, grid: { color: "#eef2f6" } },
              x: { grid: { display: false }, ticks: { maxRotation: 30, minRotation: 15 } },
            },
          },
        });
      }

      tableContainer.innerHTML = `
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr><th>Method</th><th>Seg. Mask</th><th>CD ↓</th><th>F@2 ↑</th><th>NC ↑</th></tr>
            </thead>
            <tbody>
              <tr class="group-row"><td colspan="5">Object-centric</td></tr>
              <tr><td>MV-SAM3D</td><td>PR</td><td>0.0356</td><td>0.5402</td><td>0.7163</td></tr>
              <tr><td>WorldSculpt</td><td>PR</td><td>0.0266</td><td>0.6233</td><td>0.7624</td></tr>
              <tr><td>ShapeR</td><td>PR</td><td class="r3">0.0242</td><td class="r3">0.6526</td><td>0.7686</td></tr>
              <tr><td>MV-SAM3D</td><td>GT</td><td>0.0287</td><td>0.5899</td><td>0.7433</td></tr>
              <tr><td>WorldSculpt</td><td>GT</td><td>0.0297</td><td>0.6469</td><td class="r3">0.7722</td></tr>
              <tr><td>ShapeR</td><td>GT</td><td class="r2">0.0216</td><td class="r2">0.6765</td><td class="r2">0.7814</td></tr>
              <tr class="ours-row"><td>G³R (Ours)</td><td>None</td><td class="r1">0.0168</td><td class="r1">0.7387</td><td class="r1">0.8114</td></tr>
              <tr class="group-row"><td colspan="5">Scene-centric (object crops)</td></tr>
              <tr><td>VGGT</td><td>None</td><td class="r2">0.0219</td><td class="r2">0.6875</td><td class="r2">0.7045</td></tr>
              <tr><td>GGGS</td><td>None</td><td class="r3">0.0270</td><td class="r3">0.5999</td><td class="r3">0.6419</td></tr>
              <tr><td>GenRecon</td><td>None</td><td>0.0586</td><td>0.3088</td><td>0.5117</td></tr>
              <tr class="ours-row"><td>G³R (Ours, assembled)</td><td>None</td><td class="r1">0.0153</td><td class="r1">0.7719</td><td class="r1">0.8316</td></tr>
            </tbody>
          </table>
        </div>
      `;
    } else if (currentTab === "scene") {
      subcontrols.innerHTML = `
        <div class="viz-subpills">
          <button class="subpill ${sceneDataset === "scannetpp" ? "active" : ""}" data-sc-d="scannetpp">ScanNet++ (50 scenes)</button>
          <button class="subpill ${sceneDataset === "scrream" ? "active" : ""}" data-sc-d="scrream">SCRREAM (11 scenes)</button>
        </div>
        <div class="viz-subpills">
          <button class="subpill ${sceneGroup === "3d" ? "active" : ""}" data-sc-g="3d">3D Geometry (CD / F@10 / NC)</button>
          <button class="subpill ${sceneGroup === "2d" ? "active" : ""}" data-sc-g="2d">2D Rendering (RMSE / SqRel / Ang.)</button>
        </div>
      `;
      subcontrols.querySelectorAll("[data-sc-d]").forEach((b) =>
        b.addEventListener("click", () => {
          sceneDataset = b.dataset.scD;
          renderChart();
        })
      );
      subcontrols.querySelectorAll("[data-sc-g]").forEach((b) =>
        b.addEventListener("click", () => {
          sceneGroup = b.dataset.scG;
          renderChart();
        })
      );

      insight.innerHTML =
        sceneDataset === "scannetpp"
          ? "<strong>ScanNet++ (CuTR boxes):</strong> G³R ranks <strong>1st on 5 of 6 metrics</strong>—reducing 3D CD by <strong>24.9%</strong> vs GenRecon and cutting normal angular error from <strong>27.3° (VGGT)</strong> down to <strong>15.3°</strong>."
          : "<strong>SCRREAM:</strong> G³R ranks <strong>1st on every single 2D and 3D metric</strong>—reducing 3D CD by <strong>44.1%</strong> vs VGGT (0.0829 vs 0.1483) and achieving <strong>0.8012</strong> normal consistency.";

      const methods = ["VGGT", "GGGS", "GenRecon", "G³R (Ours)"];
      const d =
        sceneDataset === "scannetpp"
          ? {
              rmse: [0.2696, 0.3202, 0.2854, 0.2149],
              sqrel: [0.1066, 0.1726, 0.1097, 0.0907],
              ang: [27.324, 37.2437, 18.6615, 15.3167],
              cd: [0.0617, 0.1006, 0.0774, 0.0581],
              f10: [0.8804, 0.7971, 0.7497, 0.8557],
              nc: [0.7355, 0.6258, 0.7501, 0.8219],
            }
          : {
              rmse: [0.1197, 0.1270, 0.1775, 0.1011],
              sqrel: [0.0135, 0.0125, 0.0273, 0.0077],
              ang: [18.3775, 40.1303, 15.5717, 10.7524],
              cd: [0.1483, 0.1511, 0.1377, 0.0829],
              f10: [0.7789, 0.7958, 0.6076, 0.8098],
              nc: [0.6945, 0.5885, 0.6493, 0.8012],
            };

      const datasets =
        sceneGroup === "3d"
          ? [
              { label: "F@10 ↑", data: d.f10, backgroundColor: COLORS.blue, borderRadius: 6 },
              { label: "Normal Consistency ↑", data: d.nc, backgroundColor: COLORS.oursAccent, borderRadius: 6 },
              { label: "3D CD × 5 ↓ (scaled)", data: d.cd.map((v) => +(v * 5).toFixed(4)), backgroundColor: COLORS.coral, borderRadius: 6 },
            ]
          : [
              { label: "Depth RMSE ↓", data: d.rmse, backgroundColor: COLORS.blue, borderRadius: 6 },
              { label: "Depth SqRel ↓", data: d.sqrel, backgroundColor: COLORS.gold, borderRadius: 6 },
              { label: "Normal Ang. Error / 100 ↓", data: d.ang.map((v) => +(v / 100).toFixed(4)), backgroundColor: COLORS.coral, borderRadius: 6 },
            ];

      if (window.Chart) {
        activeChart = new Chart(canvas, {
          type: "bar",
          data: { labels: methods, datasets },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 600 },
            scales: {
              y: { beginAtZero: true, grid: { color: "#eef2f6" } },
              x: { grid: { display: false } },
            },
          },
        });
      }

      tableContainer.innerHTML = `
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Dataset / Method</th>
                <th>RMSE ↓</th><th>SqRel ↓</th><th>Ang. (°) ↓</th>
                <th>CD ↓</th><th>F@10 ↑</th><th>NC ↑</th>
              </tr>
            </thead>
            <tbody>
              <tr class="group-row"><td colspan="7">ScanNet++ (50 test scenes)</td></tr>
              <tr><td>VGGT</td><td class="r2">0.2696</td><td class="r2">0.1066</td><td class="r3">27.3240</td><td class="r2">0.0617</td><td class="r1">0.8804</td><td class="r3">0.7355</td></tr>
              <tr><td>GGGS</td><td>0.3202</td><td>0.1726</td><td>37.2437</td><td>0.1006</td><td class="r3">0.7971</td><td>0.6258</td></tr>
              <tr><td>GenRecon</td><td class="r3">0.2854</td><td class="r3">0.1097</td><td class="r2">18.6615</td><td class="r3">0.0774</td><td>0.7497</td><td class="r2">0.7501</td></tr>
              <tr class="ours-row"><td>G³R (Ours)</td><td class="r1">0.2149</td><td class="r1">0.0907</td><td class="r1">15.3167</td><td class="r1">0.0581</td><td class="r2">0.8557</td><td class="r1">0.8219</td></tr>
              <tr class="group-row"><td colspan="7">SCRREAM (11 scenes)</td></tr>
              <tr><td>VGGT</td><td class="r2">0.1197</td><td class="r3">0.0135</td><td class="r3">18.3775</td><td class="r3">0.1483</td><td class="r3">0.7789</td><td class="r2">0.6945</td></tr>
              <tr><td>GGGS</td><td class="r3">0.1270</td><td class="r2">0.0125</td><td>40.1303</td><td>0.1511</td><td class="r2">0.7958</td><td>0.5885</td></tr>
              <tr><td>GenRecon</td><td>0.1775</td><td>0.0273</td><td class="r2">15.5717</td><td class="r2">0.1377</td><td>0.6076</td><td class="r3">0.6493</td></tr>
              <tr class="ours-row"><td>G³R (Ours)</td><td class="r1">0.1011</td><td class="r1">0.0077</td><td class="r1">10.7524</td><td class="r1">0.0829</td><td class="r1">0.8098</td><td class="r1">0.8012</td></tr>
            </tbody>
          </table>
        </div>
      `;
    } else if (currentTab === "ablation") {
      subcontrols.innerHTML = `
        <span style="font-size:0.86rem;font-weight:600;color:#314452;">Component Ablation & Box Perturbation Study on SCRREAM</span>
        <span style="font-size:0.82rem;color:#526274;">NI: Noise Inversion · NB: Negative Box Prompts · GF: Geometric Features (TSDF)</span>
      `;

      insight.innerHTML =
        "<strong>Ablation Highlights:</strong> Adding <strong>Negative Boxes (NB)</strong> cuts CD by <strong>19.7%</strong> (0.0209 → 0.0168) and boosts F@2 by <strong>+3.9%</strong>. Even under severe <strong>Box Jitter (±10° rot, ±10% trans, 0.9–1.1× scale)</strong>, G³R (0.0190 CD) still beats every baseline with GT masks!";

      if (window.Chart) {
        activeChart = new Chart(canvas, {
          type: "bar",
          data: {
            labels: [
              "G³R (Full)",
              "w/o Noise Inv. (NI)",
              "Box Jitter (±10°/10%)",
              "w/o Neg. Boxes (NB)",
              "w/o Geo. Feat. (GF)",
              "ShapeR (GT Mask)",
            ],
            datasets: [
              {
                label: "F@2 ↑",
                data: [0.7387, 0.7299, 0.7306, 0.7111, 0.5974, 0.6765],
                backgroundColor: COLORS.oursAccent,
                borderRadius: 6,
              },
              {
                label: "Normal Consistency ↑",
                data: [0.8114, 0.8209, 0.8079, 0.8012, 0.7639, 0.7814],
                backgroundColor: COLORS.blue,
                borderRadius: 6,
              },
              {
                label: "CD × 20 ↓ (scaled)",
                data: [0.0168, 0.0174, 0.0190, 0.0209, 0.0280, 0.0216].map((v) => +(v * 20).toFixed(4)),
                backgroundColor: COLORS.coral,
                borderRadius: 6,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 600 },
            scales: {
              y: { beginAtZero: true, grid: { color: "#eef2f6" } },
              x: { grid: { display: false } },
            },
          },
        });
      }

      tableContainer.innerHTML = `
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr><th>Variant</th><th>CD ↓</th><th>F@2 ↑</th><th>NC ↑</th><th>Takeaway</th></tr>
            </thead>
            <tbody>
              <tr class="ours-row"><td>G³R (Full)</td><td class="r1">0.0168</td><td class="r1">0.7387</td><td class="r2">0.8114</td><td style="text-align:left;">Best overall geometry & alignment</td></tr>
              <tr><td>w/o Noise Inversion (NI)</td><td class="r2">0.0174</td><td class="r3">0.7299</td><td class="r1">0.8209</td><td style="text-align:left;">Slight misalignment without NI</td></tr>
              <tr><td>Box Jitter (±10° / ±10% / 0.9–1.1×)</td><td class="r3">0.0190</td><td class="r2">0.7306</td><td class="r3">0.8079</td><td style="text-align:left;">Still beats all GT-mask baselines</td></tr>
              <tr><td>w/o Negative Boxes (NB)</td><td>0.0209</td><td>0.7111</td><td>0.8012</td><td style="text-align:left;">NB reduces CD by 19.7%</td></tr>
              <tr><td>w/o Geometric Features (GF)</td><td>0.0280</td><td>0.5974</td><td>0.7639</td><td style="text-align:left;">TSDF provides crisp small-object cues</td></tr>
            </tbody>
          </table>
        </div>
      `;
    } else if (currentTab === "efficiency") {
      subcontrols.innerHTML = `
        <div class="viz-subpills">
          <button class="subpill ${effScale === "log" ? "active" : ""}" data-eff-s="log">Logarithmic Scale (Recommended)</button>
          <button class="subpill ${effScale === "linear" ? "active" : ""}" data-eff-s="linear">Linear Scale (Excl. DecomVoxel)</button>
        </div>
        <span style="font-size:0.82rem;color:#526274;">Workload: 20 scene chunks + 50 objects · 120 ms / nominal step</span>
      `;
      subcontrols.querySelectorAll("[data-eff-s]").forEach((b) =>
        b.addEventListener("click", () => {
          effScale = b.dataset.effS;
          renderChart();
        })
      );

      insight.innerHTML =
        "<strong>One-Step DMD2 Distillation:</strong> G³R reconstructs <strong>both 20 scene chunks AND 50 objects in 16.8s</strong> normalized SS time—<strong>4.3× faster</strong> than WorldSculpt (72s), <strong>8.9× faster</strong> than ShapeR (150s), and <strong>1,785× faster</strong> than DecomVoxel (30,000s)!";

      const allItems = [
        { name: "G³R (Ours: 20 chunks + 50 objs)", t: 16.8, color: COLORS.oursAccent },
        { name: "GenRecon (20 chunks only)", t: 28.8, color: COLORS.blue },
        { name: "WorldSculpt (50 objs only)", t: 72.0, color: COLORS.gold },
        { name: "ShapeR (50 objs only)", t: 150.0, color: COLORS.gold },
        { name: "3D-Fixer (50 objs only)", t: 300.0, color: COLORS.coral },
        { name: "T3lescope (1,930 cells†)", t: 2779.2, color: COLORS.coral },
        { name: "DecomVoxel (50 objs, SDS)", t: 30000.0, color: COLORS.lavender },
      ];
      const shown = effScale === "linear" ? allItems.slice(0, 6) : allItems;

      if (window.Chart) {
        activeChart = new Chart(canvas, {
          type: "bar",
          data: {
            labels: shown.map((x) => x.name),
            datasets: [
              {
                label: "Normalized SS Time T (seconds, lower is better ↓)",
                data: shown.map((x) => x.t),
                backgroundColor: shown.map((x) => x.color),
                borderRadius: 7,
              },
            ],
          },
          options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 650 },
            scales: {
              x: {
                type: effScale === "log" ? "logarithmic" : "linear",
                grid: { color: "#eef2f6" },
                title: { display: true, text: "Normalized Time (seconds)" },
              },
              y: { grid: { display: false } },
            },
          },
        });
      }

      tableContainer.innerHTML = `
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr><th>Method</th><th>Chunks (N)</th><th>Objects (M)</th><th>FM</th><th>SDS</th><th>NI</th><th>Total Steps (I)</th><th>Time T (s) ↓</th></tr>
            </thead>
            <tbody>
              <tr><td>GenRecon</td><td>20</td><td>--</td><td>12</td><td>--</td><td>--</td><td>240</td><td class="r2">28.8</td></tr>
              <tr><td>T3lescope</td><td>1,930†</td><td>--</td><td>12</td><td>--</td><td>--</td><td>23,160</td><td>2,779.2</td></tr>
              <tr><td>WorldSculpt</td><td>--</td><td>50</td><td>12</td><td>--</td><td>--</td><td>600</td><td class="r3">72.0</td></tr>
              <tr><td>ShapeR</td><td>--</td><td>50</td><td>25</td><td>--</td><td>--</td><td>1,250</td><td>150.0</td></tr>
              <tr><td>3D-Fixer</td><td>--</td><td>50</td><td>25×2</td><td>--</td><td>--</td><td>2,500</td><td>300.0</td></tr>
              <tr><td>DecomVoxel</td><td>--</td><td>50</td><td>--</td><td>5,000</td><td>--</td><td>250,000</td><td>30,000.0</td></tr>
              <tr class="ours-row"><td>G³R (Ours)</td><td>20</td><td>50</td><td>1</td><td>--</td><td>1</td><td class="r1">140</td><td class="r1">16.8</td></tr>
            </tbody>
          </table>
        </div>
      `;
    }
  }

  function initBenchmarkViz() {
    const tabBtns = document.querySelectorAll("[data-viz-tab]");
    if (!tabBtns.length) return;
    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        currentTab = btn.dataset.vizTab;
        tabBtns.forEach((b) =>
          b.classList.toggle("active", b.dataset.vizTab === currentTab)
        );
        renderChart();
      });
    });
    renderChart();
  }

  /* ------------------------------------------------------------------------
     5. Lightbox, BibTeX Copy & Active Nav Highlight
     ------------------------------------------------------------------------ */
  function initLightbox() {
    const lightbox = document.getElementById("lightbox");
    const lightboxImg = document.getElementById("lightbox-img");
    if (!lightbox || !lightboxImg) return;

    document.querySelectorAll("[data-zoomable]").forEach((img) => {
      img.addEventListener("click", () => {
        lightboxImg.src = img.src;
        lightboxImg.alt = img.alt;
        lightbox.classList.add("open");
      });
    });

    lightbox.addEventListener("click", () => lightbox.classList.remove("open"));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") lightbox.classList.remove("open");
    });
  }

  function initBibtexCopy() {
    const btn = document.getElementById("copy-bibtex");
    const pre = document.getElementById("bibtex-code");
    if (!btn || !pre) return;

    btn.addEventListener("click", () => {
      navigator.clipboard.writeText(pre.textContent.trim()).then(() => {
        const orig = btn.textContent;
        btn.textContent = "✓ Copied!";
        setTimeout(() => (btn.textContent = orig), 1800);
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initVideoShowcase();
    initSliders();
    initPromptingExplainer();
    initBenchmarkViz();
    initLightbox();
    initBibtexCopy();
  });
})();
