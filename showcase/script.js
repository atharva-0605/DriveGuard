(() => {
  // Optional YouTube walkthrough URL. Leave empty to keep the Demo Video section hidden.
  const DEMO_YOUTUBE_URL = '';

  // 1. Mobile navigation toggle
  const menuBtn = document.querySelector('.mobile-menu-btn');
  const mobileNav = document.getElementById('mobile-nav');
  if (menuBtn && mobileNav) {
    menuBtn.addEventListener('click', () => {
      const expanded = menuBtn.getAttribute('aria-expanded') === 'true';
      menuBtn.setAttribute('aria-expanded', String(!expanded));
      mobileNav.hidden = expanded;
    });

    mobileNav.querySelectorAll('a').forEach((link) => {
      link.addEventListener('click', () => {
        menuBtn.setAttribute('aria-expanded', 'false');
        mobileNav.hidden = true;
      });
    });
  }

  // 2. Optional YouTube embed (only activated for genuine YouTube watch/share URLs)
  function extractYouTubeId(rawUrl) {
    if (!rawUrl || typeof rawUrl !== 'string') return null;
    try {
      const parsed = new URL(rawUrl.trim());
      if (parsed.hostname === 'youtu.be') {
        const id = parsed.pathname.replace(/^\/+/, '').split('/')[0];
        return /^[A-Za-z0-9_-]{11}$/.test(id) ? id : null;
      }
      if (parsed.hostname.endsWith('youtube.com')) {
        const v = parsed.searchParams.get('v');
        if (v && /^[A-Za-z0-9_-]{11}$/.test(v)) return v;
        const parts = parsed.pathname.split('/').filter(Boolean);
        if (parts[0] === 'embed' && /^[A-Za-z0-9_-]{11}$/.test(parts[1] || '')) {
          return parts[1];
        }
      }
    } catch {
      return null;
    }
    return null;
  }

  const demoSection = document.getElementById('demo-video');
  const configuredUrl = DEMO_YOUTUBE_URL || demoSection?.getAttribute('data-youtube-url') || '';
  const youtubeId = extractYouTubeId(configuredUrl);
  if (demoSection && youtubeId) {
    const mount = demoSection.querySelector('[data-video-mount]');
    if (mount) {
      const iframe = document.createElement('iframe');
      iframe.src = `https://www.youtube-nocookie.com/embed/${youtubeId}?rel=0`;
      iframe.title = 'DriveGuard Local System Demonstration';
      iframe.loading = 'lazy';
      iframe.allow =
        'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture';
      iframe.allowFullscreen = true;
      mount.appendChild(iframe);
      demoSection.hidden = false;
      document.querySelectorAll('[data-demo-nav], [data-demo-cta]').forEach((el) => {
        el.hidden = false;
      });
    }
  }

  // 2b. Copy Setup Commands button with clipboard feedback
  document.querySelectorAll('[data-copy-target]').forEach((button) => {
    button.addEventListener('click', async () => {
      const selector = button.getAttribute('data-copy-target');
      const target = selector ? document.querySelector(selector) : null;
      const text = target?.textContent?.trim() || '';
      if (!text) return;

      let copied = false;
      if (navigator.clipboard && window.isSecureContext) {
        try {
          await navigator.clipboard.writeText(text);
          copied = true;
        } catch {
          copied = false;
        }
      }
      if (!copied) {
        const helper = document.createElement('textarea');
        helper.value = text;
        helper.setAttribute('readonly', '');
        helper.style.position = 'fixed';
        helper.style.opacity = '0';
        document.body.appendChild(helper);
        helper.select();
        try {
          copied = document.execCommand('copy');
        } catch {
          copied = false;
        }
        document.body.removeChild(helper);
      }

      if (copied) {
        const original = button.textContent;
        button.textContent = 'Copied!';
        button.classList.add('is-copied');
        window.setTimeout(() => {
          button.textContent = original;
          button.classList.remove('is-copied');
        }, 2000);
      }
    });
  });

  // 3. Expandable Screenshot & Architecture Lightbox
  const lightbox = document.getElementById('lightbox');
  const lightboxImg = document.getElementById('lightbox-img');
  const lightboxTitle = document.getElementById('lightbox-caption');
  let lastFocusedElement = null;

  function openLightbox(src, title, alt) {
    if (!lightbox || !lightboxImg || !lightboxTitle) return;
    lastFocusedElement = document.activeElement;
    lightboxImg.src = src;
    lightboxImg.alt = alt || title || 'Expanded DriveGuard preview';
    lightboxTitle.textContent = title || 'Preview';
    lightbox.hidden = false;
    document.body.style.overflow = 'hidden';
    const closeBtn = lightbox.querySelector('.lightbox-close');
    if (closeBtn instanceof HTMLElement) closeBtn.focus();
  }

  function closeLightbox() {
    if (!lightbox || lightbox.hidden) return;
    lightbox.hidden = true;
    document.body.style.overflow = '';
    if (lightboxImg) lightboxImg.src = '';
    if (lastFocusedElement instanceof HTMLElement) lastFocusedElement.focus();
  }

  document.querySelectorAll('[data-lightbox-src]').forEach((trigger) => {
    trigger.addEventListener('click', () => {
      const src = trigger.getAttribute('data-lightbox-src');
      const title = trigger.getAttribute('data-lightbox-title') || '';
      const img = trigger.querySelector('img');
      if (src) openLightbox(src, title, img?.alt || title);
    });
  });

  document.querySelectorAll('[data-lightbox-close]').forEach((el) => {
    el.addEventListener('click', closeLightbox);
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') closeLightbox();
  });

  // 4. Subtle scroll reveal when IntersectionObserver is supported
  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (!prefersReduced && 'IntersectionObserver' in window) {
    const cards = Array.from(document.querySelectorAll('.reveal'));
    const observer = new IntersectionObserver(
      (entries, obs) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.remove('is-waiting');
            obs.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08 }
    );
    cards.forEach((card) => {
      const rect = card.getBoundingClientRect();
      if (rect.top > window.innerHeight * 0.92) {
        card.classList.add('is-waiting');
        observer.observe(card);
      }
    });
  }
})();
