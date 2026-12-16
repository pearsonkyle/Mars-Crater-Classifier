// Site bar shared by every page: brand, the three sections, the theme switch and the code link.
// A page has <header id="sitebar" data-active="explore" data-root="../"></header>.
export const SECTIONS = [
  { id: "explore", label: "Explore", href: "", title: "What the crater record of brain coral terrain says" },
  { id: "analyze", label: "Analyze", href: "analyze/", title: "Detect, label and count craters in your own images; model ages" },
  { id: "methods", label: "Methods", href: "methods/", title: "Methods, validation, training and references" },
];
export const REPO = "https://github.com/pearsonkyle/Mars-Crater-Classifier";

const stored = () => { try { return localStorage.getItem("mcc-theme"); } catch { return null; } };
if (stored() === "light") document.documentElement.dataset.theme = "light";

export function mountNav(el = document.getElementById("sitebar")) {
  if (!el) return;
  const root = el.dataset.root || "./", cur = el.dataset.active;
  el.className = "sitebar";
  const brand = document.createElement("a");
  brand.className = "sitebrand"; brand.href = root;
  brand.innerHTML = '<span class="brand-mark"></span><b><span class="full">Mars Crater </span>Classifier</b>';
  const nav = document.createElement("nav");
  nav.setAttribute("aria-label", "Sections");
  for (const s of SECTIONS) {
    const a = document.createElement("a");
    a.className = "sitelink" + (s.id === cur ? " on" : "");
    a.href = root + s.href; a.textContent = s.label; a.title = s.title;
    if (s.id === cur) a.setAttribute("aria-current", "page");
    nav.append(a);
  }
  const code = document.createElement("a");
  code.className = "sitelink"; code.href = REPO; code.textContent = "Code";
  nav.append(code);
  const theme = document.createElement("button");
  theme.className = "sitebtn"; theme.type = "button";
  const label = () => { theme.textContent = document.documentElement.dataset.theme === "light" ? "Dark" : "Light"; };
  label();
  theme.title = "Switch between the dark and light theme";
  theme.addEventListener("click", () => {
    const light = document.documentElement.dataset.theme !== "light";
    if (light) document.documentElement.dataset.theme = "light"; else delete document.documentElement.dataset.theme;
    try { localStorage.setItem("mcc-theme", light ? "light" : "dark"); } catch { /* private mode */ }
    label();
  });
  el.replaceChildren(brand, nav, theme);
}

/** Tabs: buttons with data-tab inside .tabs; panels with id tab-<name>. Keeps the choice in the URL hash. */
export function mountTabs(container, onShow = () => {}) {
  const buttons = [...container.querySelectorAll("button[data-tab]")];
  const show = (name) => {
    for (const b of buttons) {
      const on = b.dataset.tab === name;
      b.setAttribute("aria-selected", String(on));
      document.getElementById(`tab-${b.dataset.tab}`).hidden = !on;
    }
    onShow(name);
  };
  for (const b of buttons) b.addEventListener("click", () => { history.replaceState(null, "", `#${b.dataset.tab}`); show(b.dataset.tab); });
  const want = location.hash.slice(1).split("-")[0];
  show(buttons.some((b) => b.dataset.tab === want) ? want : buttons[0].dataset.tab);
  return show;
}
