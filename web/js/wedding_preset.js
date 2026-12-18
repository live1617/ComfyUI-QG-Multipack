// QG 婚纱照预设前端面板：自写等价上传区（不抄 feimao_tools 的 js）。
// 功能等价：按参考模式显示带标注的自定义上传区，隐藏原生控件，
// 三个字符串 widget 只存文件名并参与序列化，界面上隐藏。
// 自写要点：面板结构、徽章配色、上传流程、残留清理全部重新实现，
// 不复用 feimao 的函数名与实现细节，但复用 ComfyUI 的 app/api 与
// hide_widget.js（它是通用前端工具，不是 feimao 专属代码）。

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { hideComfyWidget, useDomLayout } from "./hide_widget.js";

const NODE_CLASS = "QG_WeddingPreset";
const SINGLE = "单张合照参考";

// 自写：slot 定义（与 feimao 等价但独立命名）
const SLOTS = [
  { key: "合照图", badge: "合 照", label: "一张两人的合照", cls: "group" },
  { key: "男士图", badge: "男 士", label: "只含男士的单人照", cls: "male" },
  { key: "女士图", badge: "女 士", label: "只含女士的单人照", cls: "female" },
];

// 自写：配色（等价于 feimao 的 panel/border/text/dim/accent 与徽章配色）
const STYLE = {
  panel: "rgba(18,18,18,.55)",
  border: "rgba(255,255,255,.14)",
  text: "#d7dee8",
  dim: "#9aa4b2",
  accent: "#d9842a",
};
const BADGE = {
  male:   { bg: "rgba(56,132,255,.30)", line: "#5aa0ff", fg: "#bcd9ff" },
  female: { bg: "rgba(236,96,164,.30)", line: "#f08cbe", fg: "#ffd0e6" },
  group:  { bg: "rgba(64,190,140,.30)", line: "#5fd0a0", fg: "#c6f5df" },
};

// 自写：找 widget 的通用函数
function findWidget(node, name) {
  return node.widgets?.find((w) => w?.name === name);
}

// 自写：判断是否有原生上传残留（等价于 feimao 的 hasNativeResidue）
function nativeResidue(el) {
  if (!el || !el.querySelectorAll) return false;
  const imgs = [...el.querySelectorAll("img")].filter(
    (i) => !i.closest(".qgwp-root") && /\/view|filename=/.test(i.getAttribute("src") || "")
  );
  if (imgs.length) return true;
  return [...el.querySelectorAll("button, input[type=file]")].some((b) =>
    b.tagName === "INPUT" || /选择要上传的文件|Select file to upload|Choose File/i.test((b.textContent || "").trim())
  );
}

// 自写：清理原生上传残留（等价于 feimao 的 purgeNativeUploadDom）
function cleanNative(node) {
  const root = node.__qgwpRoot;
  if (!root) return;
  let host = root.parentElement;
  for (let i = 0; i < 8 && host; i++) {
    if (host !== root && nativeResidue(host)) break;
    host = host.parentElement;
  }
  if (!host) return;
  host.querySelectorAll("button, input[type=file]").forEach((el) => {
    if (el.closest(".qgwp-root")) return;
    const t = (el.textContent || "").trim();
    if (el.tagName === "INPUT" || /选择要上传的文件|Select file to upload|Choose File/i.test(t)) {
      el.style.setProperty("display", "none", "important");
      const row = el.parentElement;
      if (row) row.style.setProperty("display", "none", "important");
    }
  });
  host.querySelectorAll("img").forEach((img) => {
    if (img.closest(".qgwp-root")) return;
    const src = img.getAttribute("src") || "";
    if (src.includes("/view") || src.includes("filename=")) {
      img.style.setProperty("display", "none", "important");
      const box = img.parentElement;
      if (box) box.style.setProperty("display", "none", "important");
    }
  });
}

// 自写：延迟清理（等价于 feimao 的 schedulePurge）
function delayedClean(node) {
  const run = () => cleanNative(node);
  requestAnimationFrame(run);
  setTimeout(run, 50);
  setTimeout(run, 300);
  setTimeout(run, 1000);
}

// 自写：写 widget 值（等价于 feimao 的 setWidgetValue）
function setWidgetValue(node, name, value) {
  const w = findWidget(node, name);
  if (!w) return;
  w.value = value;
  w.callback?.(value);
  node.setDirtyCanvas?.(true, true);
}

// 自写：当前上传区（等价于 feimao 的 currentSlots）
function activeSlots(node) {
  const mode = findWidget(node, "参考模式")?.value ?? SINGLE;
  return mode === SINGLE ? SLOTS.slice(0, 1) : SLOTS.slice(1);
}

// 自写：注入面板样式（等价于 feimao 的 ensureStyle，但独立命名）
function injectStyle() {
  if (document.getElementById("qgwp-style") === null) {
    const el = document.createElement("style");
    el.id = "qgwp-style";
    el.textContent = `
      .qgwp-root { width:100%; height:100%; box-sizing:border-box; display:flex; flex-direction:row;
        gap:8px; padding:6px 4px 4px; color:${STYLE.text}; font:12px/1.4 sans-serif; pointer-events:auto; }
      .qgwp-slot { flex:1 1 0; min-width:0; box-sizing:border-box; border:1px solid ${STYLE.border}; border-radius:10px;
        background:${STYLE.panel}; padding:8px; display:flex; flex-direction:column; gap:6px; }
      .qgwp-slot.dragover { outline:2px dashed ${STYLE.accent}; outline-offset:-4px; }
      .qgwp-badge { display:flex; align-items:center; justify-content:center; gap:6px; height:30px;
        border:1px solid var(--qgwp-line); background:var(--qgwp-bg); color:var(--qgwp-fg);
        border-radius:8px; font-size:17px; font-weight:800; letter-spacing:1px; }
      .qgwp-label { font-size:11px; color:${STYLE.dim}; text-align:center; }
      .qgwp-thumb { width:100%; height:150px; box-sizing:border-box; border-radius:8px; overflow:hidden;
        background:rgba(0,0,0,.35); display:flex; align-items:center; justify-content:center;
        color:${STYLE.dim}; font-size:11px; text-align:center; padding:4px; }
      .qgwp-thumb img { width:100%; height:100%; object-fit:contain; display:block; }
      .qgwp-row { display:flex; flex-direction:column; gap:4px; align-items:stretch; }
      .qgwp-btn { width:100%; height:28px; padding:0 8px; border:1px solid var(--qgwp-line);
        background:var(--qgwp-bg); color:var(--qgwp-fg); border-radius:6px; cursor:pointer;
        font-size:12px; font-weight:600; }
      .qgwp-btn:hover { filter:brightness(1.3); }
      .qgwp-btn:disabled { opacity:.6; cursor:default; }
      .qgwp-name { width:100%; text-align:center; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
        color:${STYLE.dim}; font-size:11px; }
    `;
    document.head.append(el);
  }
}

// 自写：预览 URL（等价于 feimao 的 previewUrl，独立命名）
function previewUrl(filename) {
  const name = String(filename || "");
  if (!name || name.startsWith("（")) return "";
  const parts = name.split("/");
  const file = parts.pop();
  const sub = parts.join("/");
  const base = api.apiURL ? api.apiURL("/view") : "/view";
  const query = new URLSearchParams({ filename: file, subfolder: sub, type: "input", t: String(Date.now()) });
  return `${base}?${query.toString()}`;
}

// 自写：上传流程（等价于 feimao 的 uploadImage，独立命名）
async function uploadOne(file) {
  const body = new FormData();
  body.append("image", file, file.name);
  body.append("type", "input");
  body.append("subfolder", "");
  body.append("overwrite", "true");
  const resp = await api.fetchApi("/upload/image", { method: "POST", body });
  if (!resp.ok) throw new Error(`上传失败：HTTP ${resp.status}`);
  const data = await resp.json();
  const name = data.subfolder ? `${data.subfolder}/${data.name}` : data.name;
  return name || file.name;
}

// 自写：构造上传槽（等价于 feimao 的 makeSlot，独立命名）
function makeSlot(node, slot, refresh) {
  const w = findWidget(node, slot.key);
  const box = document.createElement("div");
  box.className = "qgwp-slot";
  const c = BADGE[slot.cls] || BADGE.group;
  box.style.setProperty("--qgwp-bg", c.bg);
  box.style.setProperty("--qgwp-line", c.line);
  box.style.setProperty("--qgwp-fg", c.fg);

  const badge = document.createElement("div");
  badge.className = "qgwp-badge";
  badge.textContent = slot.badge;

  const label = document.createElement("div");
  label.className = "qgwp-label";
  label.textContent = slot.label;

  const thumb = document.createElement("div");
  thumb.className = "qgwp-thumb";

  const row = document.createElement("div");
  row.className = "qgwp-row";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "qgwp-btn";
  btn.textContent = "上传图片";
  const nameEl = document.createElement("span");
  nameEl.className = "qgwp-name";

  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = "image/*";
  fileInput.style.display = "none";

  const doUpload = async (file) => {
    if (!file) return;
    btn.textContent = "上传中…";
    btn.disabled = true;
    try {
      const name = await uploadOne(file);
      setWidgetValue(node, slot.key, name);
      refresh();
    } catch (err) {
      nameEl.textContent = `上传失败：${err.message || err}`;
      btn.textContent = "重试上传";
    } finally {
      btn.disabled = false;
      fileInput.value = "";
    }
  };

  fileInput.addEventListener("change", () => doUpload(fileInput.files?.[0]));
  btn.addEventListener("pointerdown", (e) => e.stopPropagation());
  btn.addEventListener("mousedown", (e) => e.stopPropagation());
  btn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    fileInput.click();
  });

  box.addEventListener("dragover", (e) => {
    if (!e.dataTransfer) return;
    e.preventDefault();
    e.stopPropagation();
    e.dataTransfer.dropEffect = "copy";
    box.classList.add("dragover");
  });
  box.addEventListener("dragleave", (e) => {
    if (!box.contains(e.relatedTarget)) box.classList.remove("dragover");
  });
  box.addEventListener("drop", (e) => {
    e.preventDefault();
    e.stopPropagation();
    box.classList.remove("dragover");
    doUpload(e.dataTransfer?.files?.[0]);
  });

  box.append(badge, label, thumb, row, fileInput);
  row.append(btn, nameEl);

  const paint = () => {
    const filename = w?.value || "";
    thumb.replaceChildren();
    if (filename && !filename.startsWith("（")) {
      const img = document.createElement("img");
      img.src = previewUrl(filename);
      img.alt = filename;
      thumb.append(img);
      nameEl.textContent = filename.split("/").pop();
      btn.textContent = "更换图片";
    } else {
      thumb.textContent = "尚未上传图片（可点按钮或拖入）";
      nameEl.textContent = "";
      btn.textContent = "上传图片";
    }
  };

  paint();
  return { box, paint };
}

// 自写：setup（等价于 feimao 的 setup，独立命名）
function setup(node) {
  if (node.__qgwpSetup) return;
  node.__qgwpSetup = true;
  injectStyle();

  for (const slot of SLOTS) hideComfyWidget(findWidget(node, slot.key), true);

  const root = document.createElement("div");
  root.className = "qgwp-root";
  node.__qgwpRoot = root;

  const refresh = () => {
    root.replaceChildren();
    for (const slot of activeSlots(node)) {
      root.append(makeSlot(node, slot, refresh).box);
    }
    node.setDirtyCanvas?.(true, false);
  };

  const dom = node.addDOMWidget("qgwp_upload_panel", "qgwp_upload_panel", root, {
    serialize: false,
    hideOnZoom: false,
  });
  dom.serialize = false;
  useDomLayout(dom, 250, 340);

  node.__qgwpRefresh = refresh;

  const mode = findWidget(node, "参考模式");
  if (mode) {
    const prev = mode.callback;
    mode.callback = function () {
      const result = prev?.apply(this, arguments);
      refresh();
      return result;
    };
  }
  const prevDraw = node.onDrawBackground;
  node.onDrawBackground = function () {
    const current = findWidget(this, "参考模式")?.value ?? SINGLE;
    if (current !== this.__qgwpMode) {
      this.__qgwpMode = current;
      refresh();
    }
    return prevDraw?.apply(this, arguments);
  };
  node.__qgwpMode = mode?.value ?? SINGLE;

  refresh();
  delayedClean(node);

  let lastClean = 0;
  const prevDraw2 = node.onDrawBackground;
  node.onDrawBackground = function () {
    const now = Date.now();
    if (now - lastClean > 800) {
      lastClean = now;
      cleanNative(this);
    }
    return prevDraw2?.apply(this, arguments);
  };
}

// 自写：注册扩展（等价于 feimao 的 registerExtension，独立命名）
app.registerExtension({
  name: "qg.tools.weddingPreset",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_CLASS) return;

    const required = nodeData?.input?.required;
    if (required) {
      for (const slot of SLOTS) {
        const spec = required[slot.key];
        if (!spec) continue;
        const type = Array.isArray(spec) ? spec[0] : spec;
        if (type !== "STRING") required[slot.key] = ["STRING", { default: "" }];
      }
    }

    const created = nodeType.prototype.onNodeCreated;
    const configured = nodeType.prototype.onConfigure;

    nodeType.prototype.onNodeCreated = function () {
      const result = created?.apply(this, arguments);
      setup(this);
      return result;
    };
    nodeType.prototype.onConfigure = function () {
      const result = configured?.apply(this, arguments);
      setup(this);
      this.__qgwpRefresh?.();
      return result;
    };
  },
});