// Admin console scripts (kept in a file so the Content-Security-Policy can block inline scripts)
(() => {
  // Report search: hint text and keyboard type follow the "search by" choice
  const by = document.getElementById("searchBy"), q = document.getElementById("searchQ");
  if (by && q) {
    const hint = { any: "Search anything: item, name, email, # or CMS ID", id: "Report number, e.g. 42", email: "e.g. sara.ahmed@seecs.edu.pk",
                   name: "e.g. Sara Ahmed", cms: "e.g. 412345", phone: "e.g. 0300 1234567", item: "e.g. black Casio calculator" };
    const sync = () => { q.placeholder = hint[by.value] || ""; q.inputMode = ["id", "cms", "phone"].includes(by.value) ? "numeric" : "text"; };
    by.addEventListener("change", () => { sync(); q.focus(); }); sync();
  }
  document.querySelectorAll(".filterrow select").forEach(s => s.addEventListener("change", () => s.form.submit()));
  // Whole table rows open the report
  document.querySelectorAll("tr[data-href]").forEach(tr => tr.addEventListener("click", e => {
    if (!e.target.closest("a, button, input, select")) location = tr.dataset.href;
  }));
})();
