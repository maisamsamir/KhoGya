// Small progressive enhancements; every form works without JS too.
(function () {
  const pad = n => String(n).padStart(2, "0");
  const fmt = d => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;

  // Time-window shortcuts. "now" comes from the server in campus time (PKT).
  document.querySelectorAll(".chips").forEach(box => {
    const now = new Date(box.dataset.now);
    const form = box.closest("form");
    const from = form.querySelector("[name=time_from]"), to = form.querySelector("[name=time_to]");
    if (!from.value) { from.value = fmt(new Date(now - 3 * 3600e3)); to.value = fmt(now); }
    box.addEventListener("click", e => {
      const h = e.target.dataset.h; if (!h) return;
      let start = h === "today" ? new Date(now.getFullYear(), now.getMonth(), now.getDate(), 7, 0) : new Date(now - h * 3600e3);
      from.value = fmt(start); to.value = fmt(now);
    });
  });

  // One place vs route
  const syncMode = () => {
    const checked = document.querySelector("[name=_mode]:checked"); if (!checked) return;
    const route = checked.value === "route";
    const to = document.querySelector(".route-to");
    to.hidden = !route;
    if (!route) to.querySelector("select").value = "";
    document.querySelector(".lbl-from").textContent = route ? "From" : "Place";
  };
  document.querySelectorAll("[name=_mode]").forEach(r => r.addEventListener("change", syncMode));
  syncMode();

  // Programme, batch and CMS ID are for students only
  const school = document.getElementById("school");
  if (school) {
    const sync = () => {
      const staff = school.value === "Staff / Faculty";
      document.querySelectorAll(".student-only").forEach(el => {
        el.hidden = staff;
        el.querySelectorAll("input,select").forEach(i => i.required = !staff);
      });
    };
    school.addEventListener("change", sync); sync();
  }

  // Close the account menu when clicking elsewhere
  document.addEventListener("click", e => {
    document.querySelectorAll("details.menu[open]").forEach(d => { if (!d.contains(e.target)) d.open = false; });
  });

  // Place search box. It only narrows the list: a place is picked for you only when exactly one place
  // fits what you typed. Text that fits nothing never picks anything, and the form won't send until
  // a place is chosen from the list (see "place" in the form checks below).
  const STOP = new Set(["near", "the", "at", "in", "of", "by", "on", "to", "and", "outside", "inside", "behind", "front"]);
  const placeWords = v => v.toLowerCase().split(/[^a-z0-9]+/).filter(w => w && !STOP.has(w));
  const placeFits = (o, words) => words.every(w => o.textContent.toLowerCase().includes(w));
  document.querySelectorAll(".place-filter").forEach(inp => {
    const fs = inp.closest("fieldset");
    const hint = document.createElement("div"); hint.className = "place-hint"; hint.hidden = true;
    inp.insertAdjacentElement("afterend", hint);
    fs.querySelectorAll("select.place").forEach(s => s.addEventListener("change", () => {
      s.dataset.picked = "user";                       // chosen by hand from the list
      if (inp.classList.contains("invalid")) clearErr(inp);
    }));
    const apply = () => {
      const words = placeWords(inp.value);
      const from = fs.querySelector("select[name=loc_from]");
      const hits = [...from.options].filter(o => o.value && placeFits(o, words));
      fs.querySelectorAll("select.place").forEach(s => {
        [...s.options].forEach(o => { if (o.value) o.hidden = !!(words.length && hits.length && !placeFits(o, words) && !o.selected); });
        s.querySelectorAll("optgroup").forEach(g => { g.hidden = ![...g.children].some(o => !o.hidden); });
      });
      if (words.length && hits.length === 1) { from.value = hits[0].value; from.dataset.picked = "auto"; }
      else if (from.value && (from.dataset.picked === "auto" || (words.length && !placeFits(from.selectedOptions[0], words)))) {
        from.value = ""; delete from.dataset.picked;   // never leave a place showing that doesn't fit what was typed
      }
      if (words.length && !hits.length) {
        hint.textContent = `"${inp.value.trim()}" isn't on the list. Pick the closest place from the list, and write the detail under "Exact spot".`;
        hint.hidden = false;
      } else if (words.length && hits.length > 1 && !from.value) {
        hint.textContent = `${hits.length} places fit. Pick one from the list below.`; hint.hidden = false;
      } else hint.hidden = true;
    };
    inp.addEventListener("input", apply);
  });

  // Enter in a box shouldn't send a long form; only the button does (new lines in text areas still work)
  document.querySelectorAll("form[data-no-enter]").forEach(f => f.addEventListener("keydown", e => {
    if (e.key !== "Enter" || e.target.tagName === "TEXTAREA" || e.target.tagName === "BUTTON") return;
    if (e.target.matches("input") && !["submit", "button", "file"].includes(e.target.type)) {
      e.preventDefault();
      const els = [...f.querySelectorAll("input:not([type=hidden]):not([disabled]), select, textarea")]
        .filter(el => !el.closest("[hidden]") && el.offsetParent !== null);
      const next = els[els.indexOf(e.target) + 1]; if (next) next.focus();   // move to the next box instead
    }
  }));

  // Photos: pick several at once or add more over several picks, with previews and a remove button.
  // The chosen files are kept in a list and put back into the input, so a new pick adds instead of replacing.
  document.querySelectorAll("input[type=file][name=photos]").forEach(inp => {
    const form = inp.closest("form"), box = form.querySelector(".previews");
    const MAX = +(inp.dataset.max || 3), existing = +(inp.dataset.existing || 0);
    let files = [];
    const room = () => MAX - (existing - form.querySelectorAll("input[name=remove_photo]:checked").length);
    const note = document.createElement("div"); note.className = "photo-note"; box.insertAdjacentElement("afterend", note);
    const sync = () => {
      const dt = new DataTransfer(); files.forEach(f => dt.items.add(f)); inp.files = dt.files;
      box.innerHTML = "";
      files.forEach((f, i) => {
        const fig = document.createElement("figure"), img = new Image(), x = document.createElement("button");
        img.src = URL.createObjectURL(f); img.alt = f.name;
        x.type = "button"; x.className = "rm"; x.setAttribute("aria-label", "Remove " + f.name); x.textContent = "×";
        x.addEventListener("click", () => { files.splice(i, 1); sync(); });
        fig.append(img, x); box.appendChild(fig);
      });
      const left = room() - files.length;
      note.textContent = !files.length || MAX === 1 ? "" : left > 0 ? `${files.length} added. You can add ${left} more.` : `That's the maximum of ${MAX} photos.`;
      inp.classList.remove("invalid"); const m = inp.nextElementSibling; if (m && m.classList.contains("field-msg")) m.remove();
    };
    // Phone photos are often 3-8 MB. Shrink them in the browser to at most 1600 px (what the server keeps anyway)
    // so they upload in a fraction of the time. If the browser can't read a format (e.g. some HEIC), send it as is.
    const shrink = async f => {
      try {
        if (!window.createImageBitmap || f.size < 400 * 1024) return f;
        const bmp = await createImageBitmap(f, { imageOrientation: "from-image" });
        const k = Math.min(1, 1600 / Math.max(bmp.width, bmp.height));
        const c = document.createElement("canvas"); c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
        c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height); bmp.close && bmp.close();
        const blob = await new Promise(res => c.toBlob(res, "image/jpeg", 0.85));
        if (!blob || blob.size >= f.size) return f;
        const out = new File([blob], f.name.replace(/\.[^.]+$/, "") + ".jpg", { type: "image/jpeg" });
        out.origKey = f.name + ":" + f.size;
        return out;
      } catch (_) { return f; }
    };
    const keyOf = f => f.origKey || (f.name + ":" + f.size);
    inp.addEventListener("change", async () => {
      const picked0 = [...inp.files].filter(f => f.type.startsWith("image/") || /\.(jpe?g|png|webp|heic|heif|gif)$/i.test(f.name));
      const fresh0 = picked0.filter(f => !files.some(g => keyOf(g) === f.name + ":" + f.size));
      const fresh = await Promise.all(fresh0.map(shrink));
      const space = Math.max(0, room() - files.length);
      files = MAX === 1 ? fresh.slice(0, 1) : files.concat(fresh.slice(0, space));   // one-photo forms: a new pick replaces
      sync();
      if (MAX === 1 && fresh.length > 1) note.textContent = "A found item takes just one photo, so only the first was kept.";
      else if (MAX > 1 && fresh.length > space) note.textContent = `Only ${MAX} photos in total, so ${fresh.length - space} ${fresh.length - space === 1 ? "wasn't" : "weren't"} added.`;
    });
    form.querySelectorAll("input[name=remove_photo]").forEach(c => c.addEventListener("change", sync));
  });

  const LOADED = Date.now();
  // Form checks: point at the exact field that needs fixing instead of reloading the page
  const MSG = {
    category: "Pick a category.", title: "Give the item a short name, like \"black Casio calculator\".",
    loc_from: "Say where you found it.", time_from: "Enter when it started.", time_to: "Enter when it ended.",
    photos: "Add at least one photo of the item.", first_name: "Enter your first name.", surname: "Enter your surname.",
    phone: "Enter a valid phone number, like 0300 1234567.", school: "Choose your school.",
    program: "Enter your degree programme / department, like BSCS or BEE.",
    batch: "Choose your batch (the year you joined NUST).",
    cms_id: "Enter your CMS ID: the 5–7 digit number on your NUST student card.",
    email: "Enter your email address.", topic: "Choose what it's about.", message: "Tell us a little more (at least a sentence).", when: "Enter when the handover happened. It can't be in the future or before the item went missing.", code: "Enter the 6-digit code from the email.",
  };
  const anchorOf = el => el.closest(".pw-wrap") || el;
  const clearErr = el => {
    el.classList.remove("invalid");
    const m = anchorOf(el).nextElementSibling; if (m && m.classList.contains("field-msg")) m.remove();
  };
  const showErr = (el, msg) => {
    clearErr(el); void el.offsetWidth; el.classList.add("invalid");   // reflow so the shake replays
    const d = document.createElement("div"); d.className = "field-msg"; d.textContent = msg;
    anchorOf(el).insertAdjacentElement("afterend", d);
    if (el.classList.contains("place-filter")) { const h = el.parentNode.querySelector(".place-hint"); if (h) h.hidden = true; }
  };
  const problem = (el, form) => {
    const v = el.value, name = el.name;
    if (el.type === "file") {
      const files = [...el.files], existing = +(el.dataset.existing || 0);
      const removed = form.querySelectorAll("input[name=remove_photo]:checked").length;
      const max = +(el.dataset.max || 3);
      if (max === 1 && files.length > 1) return "A found item takes just one photo.";
      if (files.length > max || existing - removed + files.length > max) return `Up to ${max} photos in total.`;
      const big = files.find(f => f.size > 8 * 1024 * 1024); if (big) return big.name + " is larger than 8 MB.";
      if (el.required && !files.length) return MSG.photos;
      if (existing && form.dataset.kind === "found" && existing - removed + files.length === 0)
        return "A found report needs at least one photo.";
      return "";
    }
    if (el.validity.valueMissing) return MSG[name] || (el.tagName === "SELECT" ? "Please choose one." : "Please fill this in.");
    if (!el.checkValidity()) return (el.validity.rangeUnderflow || el.validity.rangeOverflow) && MSG[name] ? MSG[name] : (MSG[name] || el.validationMessage);
    if (name === "first_name" || name === "surname") { if (v.trim().length < 1) return MSG[name]; }
    if (name === "phone" && v) { const n = v.replace(/\D/g, "").length; if (n < 10 || n > 15) return MSG.phone; }
    if (name === "password" && (el.required || v)) {
      const min = +(el.getAttribute("minlength") || 8);
      if (v.length < min) return "Use at least " + min + " characters for your password.";
    }
    if (name === "password2") {
      const p1 = form.querySelector("input[name=password]");
      if (p1 && (p1.value || v) && p1.value !== v) return "The two passwords don't match.";
    }
    if (el.classList.contains("place-filter") && placeWords(v).length) {
      const from = form.querySelector("select[name=loc_from]");
      if (!from.value || (from.dataset.picked !== "user" && !placeFits(from.selectedOptions[0], placeWords(v))))
        return `"${v.trim()}" isn't a place on the list. Pick a place from the list below, and put extra detail in "Exact spot".`;
    }
    if (name === "time_from" && v) {
      const to = form.querySelector("[name=time_to]").value, t1 = new Date(v), t2 = to ? new Date(to) : null;
      const ch = form.querySelector(".chips[data-now]");  // server clock (campus time), not the device's
      const nowT = ch ? new Date(ch.dataset.now).getTime() + (Date.now() - LOADED) : Date.now();
      if (t1 - nowT > 10 * 60000) return "The time can't be in the future.";
      if (t2 && Math.abs(t2 - t1) > 14 * 86400000) return "Keep the time window under 14 days.";
    }
    return "";
  };
  document.querySelectorAll("form[method=post]").forEach(form => {
    form.noValidate = true;
    const fields = () => [...form.elements].filter(el => (el.name || el.classList.contains("place-filter")) && !el.disabled && el.type !== "hidden"
      && el.type !== "radio" && el.type !== "checkbox" && !el.closest("[hidden]") && el.tagName !== "BUTTON");
    form.addEventListener("submit", e => {
      if (e.submitter && e.submitter.formNoValidate) return;   // e.g. "Not mine" next to the claim box
      let first = null;
      fields().forEach(el => { const m = problem(el, form); if (m) { showErr(el, m); first = first || el; } else clearErr(el); });
      if (first) {
        e.preventDefault(); e.stopImmediatePropagation();
        first.scrollIntoView({ behavior: "smooth", block: "center" }); first.focus({ preventScroll: true });
      }
    });
    form.addEventListener("input", e => { if (e.target.classList.contains("invalid")) clearErr(e.target); });
    form.addEventListener("change", e => { if (e.target.classList.contains("invalid")) clearErr(e.target); });
    // The server sent the form back: mark the field it complained about
    const f = form.dataset.errField, msg = form.dataset.errMsg;
    if (msg) {
      const el = f && form.querySelector(`[name="${f}"]`);
      if (el && !el.closest("[hidden]")) { showErr(el, msg); setTimeout(() => { el.scrollIntoView({ block: "center" }); el.focus({ preventScroll: true }); }, 50); }
      else { const d = document.createElement("div"); d.className = "flash err"; d.textContent = msg; form.prepend(d); }
    }
  });

  // Busy state on submit (matching can take a few seconds)
  document.querySelectorAll("form").forEach(f => f.addEventListener("submit", () => {
    const b = f.querySelector("button[data-busy]"); if (b) { setTimeout(() => { b.disabled = true; b.textContent = b.dataset.busy; }, 0); }
    if (f.id === "reportForm") showFinding(f.dataset.kind);
  }));

  // Success messages (green ✓) fade away after 5 seconds; errors and info stay until the page changes
  document.querySelectorAll(".flash.ok").forEach(el => setTimeout(() => {
    const h = el.offsetHeight;
    const fade = el.animate([{ opacity: 1, height: h + "px", marginBottom: "12px" }, { opacity: 0, height: "0px", marginBottom: "0px", paddingTop: "0px", paddingBottom: "0px" }],
      { duration: 400, easing: "ease-in" });
    fade.onfinish = () => el.remove();
  }, 5000));

  // "Finding matches" screen while the server compares the report (a few seconds on the free server)
  function showFinding(kind) {
    const lost = kind === "lost";
    const steps = lost
      ? ["Reading your description", "Comparing photos", "Checking places and times", "Ranking the top 3"]
      : ["Saving your report privately", "Comparing with lost reports", "Checking places and times", "Telling likely owners"];
    const box = document.createElement("div"); box.className = "finding"; box.setAttribute("role", "status");
    const inner = document.createElement("div"); inner.className = "finding-box";
    const h = document.createElement("h3"); h.textContent = lost ? "Looking for your item…" : "Saving what you found…";
    const p = document.createElement("p"); p.textContent = "This takes a few seconds.";
    inner.append(h, p);
    const rows = steps.map(t => { const d = document.createElement("div"); d.className = "fstep"; d.append(document.createElement("i"), t); inner.append(d); return d; });
    const bar = document.createElement("div"); bar.className = "fbar"; const fill = document.createElement("i"); bar.append(fill); inner.append(bar);
    box.append(inner); document.body.append(box);
    let i = 0;
    const tick = () => {
      rows.forEach((r, k) => { r.className = "fstep" + (k < i ? " done" : k === i ? " now" : ""); });
      fill.style.width = Math.min(92, 8 + i * 24) + "%";
      if (i < rows.length - 1) { i++; setTimeout(tick, 900); }
    };
    tick();
  }
  // Coming back with the browser's Back button: don't leave the screen up
  window.addEventListener("pageshow", e => { if (e.persisted) document.querySelectorAll(".finding").forEach(x => x.remove()); });

  // Show / hide password
  const EYE = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>';
  const EYE_OFF = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17.9 17.9A10.4 10.4 0 0 1 12 19c-6.5 0-10-7-10-7a18.4 18.4 0 0 1 5-5.9M9.9 5.2A9.6 9.6 0 0 1 12 5c6.5 0 10 7 10 7a18.6 18.6 0 0 1-2.2 3.2M14.1 14.1a3 3 0 1 1-4.2-4.2M2 2l20 20"/></svg>';
  document.querySelectorAll("input[type=password]").forEach(inp => {
    const wrap = document.createElement("span"); wrap.className = "pw-wrap";
    inp.parentNode.insertBefore(wrap, inp); wrap.appendChild(inp);
    const b = document.createElement("button"); b.type = "button"; b.className = "pw-toggle";
    b.setAttribute("aria-label", "Show password"); b.innerHTML = EYE; wrap.appendChild(b);
    b.addEventListener("click", () => {
      const show = inp.type === "password"; inp.type = show ? "text" : "password";
      b.innerHTML = show ? EYE_OFF : EYE; b.setAttribute("aria-label", show ? "Hide password" : "Show password");
      inp.focus();
    });
  });

  // Help page: search the questions, and open the one a "Need help?" link points to
  const faqSearch = document.getElementById("faqSearch");
  if (faqSearch) {
    const items = [...document.querySelectorAll("details.faq")], none = document.querySelector(".faq-none");
    faqSearch.addEventListener("input", () => {
      const words = faqSearch.value.toLowerCase().split(/\s+/).filter(Boolean);
      let shown = 0;
      items.forEach(d => {
        const ok = words.every(w => d.textContent.toLowerCase().includes(w));
        d.hidden = !ok; if (ok) shown++;
        d.open = !!(words.length && ok && shown <= 3);
      });
      document.querySelectorAll(".faq-group").forEach(g => { g.hidden = ![...g.querySelectorAll("details.faq")].some(d => !d.hidden); });
      none.hidden = shown > 0;
    });
    const openHash = () => {
      const d = location.hash.startsWith("#faq-") && document.querySelector(location.hash);
      if (d) { d.open = true; d.classList.add("flashy"); d.scrollIntoView({ block: "center" }); setTimeout(() => d.classList.remove("flashy"), 1600); }
    };
    window.addEventListener("hashchange", openHash); openHash();
  }
})();
