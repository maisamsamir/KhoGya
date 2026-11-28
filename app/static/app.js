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

  // Filter the place lists as you type
  document.querySelectorAll(".place-filter").forEach(inp => inp.addEventListener("input", () => {
    const q = inp.value.trim().toLowerCase();
    inp.closest("fieldset").querySelectorAll("select.place option").forEach(o => {
      if (!o.value) return;
      o.hidden = q && !o.textContent.toLowerCase().includes(q);
    });
    if (q) inp.closest("fieldset").querySelectorAll("select.place").forEach(s => {
      if (s.closest("[hidden]")) return;
      const first = [...s.options].find(o => o.value && !o.hidden);
      if (first && (!s.value || s.selectedOptions[0].hidden)) s.value = first.value;
    });
  }));

  // Photo previews and limit
  document.querySelectorAll("input[type=file][name=photos]").forEach(inp => inp.addEventListener("change", () => {
    const box = inp.closest("form").querySelector(".previews"); box.innerHTML = "";
    if (inp.files.length > 3) { alert("Up to 3 photos, please."); inp.value = ""; return; }
    [...inp.files].forEach(f => { const i = new Image(); i.src = URL.createObjectURL(f); box.appendChild(i); });
  }));

  // Busy state on submit (matching can take a few seconds)
  document.querySelectorAll("form").forEach(f => f.addEventListener("submit", () => {
    const b = f.querySelector("button[data-busy]"); if (b) { setTimeout(() => { b.disabled = true; b.textContent = b.dataset.busy; }, 0); }
  }));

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
})();
