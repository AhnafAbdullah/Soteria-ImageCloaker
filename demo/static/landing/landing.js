(function () {
  const texts = {
    en: { navProtect: "Protect", navEditing: "AI editing test", navLimits: "What it can and cannot do", menu: "Menu",
      tagline: "Protect a photo before you share it.", enter: "Enter",
      chip0: "One pass, no upload to third parties", chip1: "Survives JPEG and messaging apps", chip2: "English / Urdu" },
    ur: { navProtect: "محفوظ کریں", navEditing: "اے آئی ایڈیٹنگ ٹیسٹ", menu: "مینو",
      navLimits: "کیا کر سکتا ہے اور کیا نہیں", tagline: "تصویر شیئر کرنے سے پہلے محفوظ کریں۔",
      enter: "داخل ہوں", chip0: "ایک بار میں", chip1: "جے پیگ اور میسجنگ ایپس کے بعد بھی", chip2: "English / Urdu" }
  };
  const params = new URLSearchParams(location.search);
  let lang = params.get("lang") || localStorage.getItem("soteria_lang") || "en";
  if (!texts[lang]) lang = "en";

  function applyLanguage() {
    document.documentElement.lang = lang;
    document.body.lang = lang;
    document.body.dir = lang === "ur" ? "rtl" : "ltr";
    document.querySelectorAll("[data-i18n]").forEach(el => {
      el.textContent = texts[lang][el.dataset.i18n] || el.textContent;
    });
    document.getElementById("language").textContent = lang === "en" ? "EN" : "UR";
    document.querySelectorAll('a[href^="/protect"],a[href^="/editing"],a[href^="/limits"]').forEach(a => {
      const url = new URL(a.href);
      url.searchParams.set("lang", lang);
      a.href = url.pathname + url.search;
    });
  }
  applyLanguage();
  document.getElementById("language").addEventListener("click", () => {
    lang = lang === "en" ? "ur" : "en";
    localStorage.setItem("soteria_lang", lang);
    applyLanguage();
  });

  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const wrap = document.getElementById("wordmark-wrap");
  const wordmark = document.getElementById("wordmark");
  const cursorLight = document.getElementById("cursor-light");
  let x = 0, y = 0;

  if (!reduced) {
    if (window.gsap) {
      const timeline = gsap.timeline({ defaults: { ease: "power3.out" } });
      timeline.from(".wordmark", { y: 32, filter: "blur(10px)", opacity: 0, duration: 1.05 })
        .to(".tagline", { opacity: 1, y: 0, duration: .55 }, "-=.45")
        .to(".hero-actions, .landing-chips", { opacity: 1, duration: .45 }, "-=.25")
        .to(".landing-nav", { opacity: 1, duration: .45 }, "-=.3");

      gsap.set(cursorLight, { xPercent: -50, yPercent: -50, opacity: 0 });
      if (matchMedia("(hover: hover)").matches) {
        const qx = gsap.quickTo(cursorLight, "x", { duration: .22, ease: "power3.out" });
        const qy = gsap.quickTo(cursorLight, "y", { duration: .22, ease: "power3.out" });
        wrap.addEventListener("pointermove", event => {
          qx(event.clientX); qy(event.clientY);
          const rect = wrap.getBoundingClientRect();
          x = event.clientX - rect.left;
          y = event.clientY - rect.top;
          wordmark.style.setProperty("--x", x + "px");
          wordmark.style.setProperty("--y", y + "px");
          wordmark.style.setProperty("--light-x", x + "px");
          wordmark.style.setProperty("--light-y", y + "px");
          wordmark.classList.add("lit");
        });
        wrap.addEventListener("pointerleave", () => {
          gsap.to(cursorLight, { opacity: 0, duration: .18 });
          wordmark.classList.remove("lit");
        });
        wrap.addEventListener("pointerenter", () => {
          gsap.to(cursorLight, { opacity: .81, duration: .18 });
        });
      }
    } else {
      document.querySelectorAll(".landing-nav,.tagline,.hero-actions,.landing-chips").forEach(el => el.style.opacity = "1");
    }
  }

  const canvas = document.getElementById("particles");
  const ctx = canvas.getContext("2d");
  let particles = [], visible = true;
  function resize() {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = innerWidth * dpr;
    canvas.height = innerHeight * dpr;
    canvas.style.width = innerWidth + "px";
    canvas.style.height = innerHeight + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const count = Math.min(130, Math.max(45, Math.floor(innerWidth * innerHeight / 18000)));
    particles = Array.from({ length: reduced ? 0 : count }, () => ({
      x: Math.random() * innerWidth, y: Math.random() * innerHeight,
      r: Math.random() * 1.35 + .25, vx: (Math.random() - .5) * .10, vy: (Math.random() - .5) * .10,
      phase: Math.random() * Math.PI * 2
    }));
  }
  function draw() {
    if (!visible || reduced) return;
    ctx.clearRect(0, 0, innerWidth, innerHeight);
    ctx.globalAlpha = 1;
    ctx.fillStyle = "rgba(245, 248, 255, .58)";
    particles.forEach(p => {
      p.x += p.vx; p.y += p.vy;
      if (p.x < 0) p.x = innerWidth; if (p.x > innerWidth) p.x = 0;
      if (p.y < 0) p.y = innerHeight; if (p.y > innerHeight) p.y = 0;
      ctx.globalAlpha = .42 + .58 * ((Math.sin(performance.now() * .0012 + p.phase) + 1) * .5);
      ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2); ctx.fill();
    });
    requestAnimationFrame(draw);
  }
  addEventListener("resize", resize);
  document.addEventListener("visibilitychange", () => { visible = !document.hidden; if (visible) draw(); });
  resize();
  if (!reduced) draw();
})();
