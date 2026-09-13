/* Minimal stand-in for the Claude Design runtime (support.js), which the handoff does not
   include. Implements just what "Reverie Prototype.dc.html" uses so it can be rendered for
   screenshot comparison: <x-dc> templates with {{ expr }} bindings in attributes and text,
   <sc-if value>, <sc-for list as>, style objects, onClick/onChange handlers, <helmet>, and a
   DCLogic base class with state/setState/props/data()/renderVals().
   It is a test harness, not a faithful re-implementation: sc-if/sc-for render their children
   without a wrapper element. */
(function () {
  "use strict";
  class DCLogic {
    constructor(props) { this.props = props; this.state = this.state || {}; }
    setState(patch) { this.state = {...this.state, ...patch}; schedule(); }
  }
  window.DCLogic = DCLogic;

  let root, tpl, instance, pending = false;
  const schedule = () => { if (!pending) { pending = true; queueMicrotask(() => { pending = false; render(); }); } };
  const evalIn = (expr, scope) => new Function("scope", `with (scope) { return (${expr}); }`)(scope);
  const BIND = /\{\{\s*([\s\S]+?)\s*\}\}/g;
  const whole = s => { const m = /^\s*\{\{\s*([\s\S]+?)\s*\}\}\s*$/.exec(s); return m && m[1]; };
  const kebab = k => k.replace(/[A-Z]/g, c => "-" + c.toLowerCase());
  const styleText = v => typeof v === "string" ? v
    : Object.entries(v || {}).map(([k, x]) => `${kebab(k)}:${x}`).join(";");

  function build(node, scope, out) {
    if (node.nodeType === Node.TEXT_NODE) {
      out.appendChild(document.createTextNode(node.nodeValue.replace(BIND, (_, e) => {
        const v = evalIn(e, scope); return v == null || v === false ? "" : String(v);
      })));
      return;
    }
    if (node.nodeType !== Node.ELEMENT_NODE) return;
    const tag = node.localName;
    if (tag === "sc-if") {
      if (evalIn(whole(node.getAttribute("value")), scope)) node.childNodes.forEach(c => build(c, scope, out));
      return;
    }
    if (tag === "sc-for") {
      const list = evalIn(whole(node.getAttribute("list")), scope) || [];
      const as = node.getAttribute("as");
      list.forEach(item => {
        const inner = Object.create(scope); inner[as] = item;
        node.childNodes.forEach(c => build(c, inner, out));
      });
      return;
    }
    const el = document.createElement(tag);
    for (const {name, value} of [...node.attributes]) {
      if (name.startsWith("hint-")) continue;
      const expr = whole(value);
      const v = expr ? evalIn(expr, scope) : value;
      if (name === "onclick") el.addEventListener("click", e => v && v(e));
      else if (name === "onchange") el.addEventListener("input", e => v && v(e.target.value, e));
      else if (name === "style") el.setAttribute("style", styleText(v));
      else if (name === "value") { el.value = v ?? ""; if (tag === "textarea") el.textContent = v ?? ""; }
      else if (v !== false && v != null) el.setAttribute(name, v === true ? "" : v);
    }
    node.childNodes.forEach(c => build(c, scope, el));
    out.appendChild(el);
  }

  function render() {
    const vals = instance.renderVals();
    const frag = document.createDocumentFragment();
    tpl.content.childNodes.forEach(c => build(c, vals, frag));
    root.replaceChildren(frag);
  }

  document.addEventListener("DOMContentLoaded", () => {
    const xdc = document.querySelector("x-dc");
    const helmet = xdc.querySelector("helmet");
    if (helmet) { [...helmet.children].forEach(c => document.head.appendChild(c)); helmet.remove(); }
    tpl = document.createElement("template");
    tpl.innerHTML = xdc.innerHTML;
    root = document.createElement("div");
    root.id = "dc-root";
    xdc.replaceWith(root);
    const script = document.querySelector("script[data-dc-script]");
    const spec = JSON.parse(script.dataset.props || "{}");
    const props = {};
    for (const [k, v] of Object.entries(spec)) if (v && typeof v === "object" && "default" in v) props[k] = v.default;
    const Component = new Function("DCLogic", `${script.textContent}; return Component;`)(DCLogic);
    instance = new Component(props);
    window.__dc = instance;
    render();
  });
})();
