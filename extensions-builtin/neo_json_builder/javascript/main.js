onUiLoaded(() => {
    const tab = document.getElementById("sd-forge-json-builder");

    const t2i_prompt = document.getElementById("txt2img_prompt").querySelector("textarea");
    const t2i_width = document.getElementById("txt2img_width").querySelector("input");
    const t2i_height = document.getElementById("txt2img_height").querySelector("input");

    const i2i_prompt = document.getElementById("img2img_prompt").querySelector("textarea");
    const i2i_width = document.getElementById("img2img_width").querySelector("input");
    const i2i_height = document.getElementById("img2img_height").querySelector("input");

    const LABELS = ["object", "character", "text"];
    const CANVAS_TYPES = ["single", "multi_panel", "collage"];

    const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
    const round16 = (v) => Math.max(16, Math.round(v / 16) * 16);

    let idCounter = 0;

    const state = {
        width: 1024,
        height: 1024,
        summary: { caption: "", meta: "", extra: "", canvas: "single" },
        items: [],
    };

    const listRefs = new Map();
    const canvasRefs = new Map();

    const MIN_ZOOM = 0.25;
    const MAX_ZOOM = 2;
    const view = { scale: 1, panX: 0, panY: 0 };

    function h(tag, attrs = {}, children = []) {
        const el = document.createElement(tag);
        for (const [k, v] of Object.entries(attrs)) {
            if (k === "class") el.className = v;
            else if (k === "style") Object.assign(el.style, v);
            else if (k === "dataset") Object.assign(el.dataset, v);
            else if (k === "value" || k === "checked") el[k] = v;
            else if (k.startsWith("on")) el.addEventListener(k.slice(2).toLowerCase(), v);
            else el.setAttribute(k, v);
        }
        for (const c of [].concat(children)) {
            if (c === null || c === undefined) continue;
            el.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
        }
        return el;
    }

    function autoGrow(el) {
        if (el?.tagName !== "TEXTAREA") return;
        el.style.height = "auto";
        const cs = getComputedStyle(el);
        const borders = parseFloat(cs.borderTopWidth) + parseFloat(cs.borderBottomWidth);
        el.style.height = `${el.scrollHeight + borders}px`;
    }


    function defaultBbox() {
        const m = Math.round(Math.min(state.width, state.height) * 0.1);
        const s = Math.round(Math.min(state.width, state.height) * 0.3);
        return [m, m, m + s, m + s];
    }

    function newItem() {
        return { id: ++idCounter, label: "object", caption: "", text: "", bbox: defaultBbox() };
    }

    state.items.push(newItem());

    // ----- canvas -----

    const canvasSection = h("div", { class: "jb-canvas" });
    const stage = h("div", { class: "jb-stage" });
    canvasSection.appendChild(stage);

    // ----- side panel -----

    const getHWBtn = h("button", { type: "button", class: "jb-tool", title: "Fetch image from gallery, or width/height from UI" }, ["📐"]);
    const switchHWBtn = h("button", { type: "button", class: "jb-tool", title: "Swap Width and Height" }, ["⇄"]);
    const widthInput = h("input", { type: "number", class: "jb-width", min: "16", step: "16", value: state.width });
    const heightInput = h("input", { type: "number", class: "jb-height", min: "16", step: "16", value: state.height });
    const sendPrompt = h("div", { class: "jb-row-send" }, [h("button", { type: "button" }, ["⮢ to prompt"])]);
    // ----- save / load -----

    const loadImageBtn = h("button", { type: "button", class: "jb-tool", title: "Load image" }, ["🖼️"]);
    const loadPromptBtn = h("button", { type: "button", class: "jb-tool", title: "Load prompt" }, ["📄"]);
    const loadJsonBtn = h("button", { type: "button" }, ["Load"]);
    const saveJsonBtn = h("button", { type: "button" }, ["Save"]);
    const saveLoadSection = h("div", { class: "jb-row-save-load" }, [loadImageBtn, loadPromptBtn, loadJsonBtn, h("label", {}, ["JSON"]), saveJsonBtn]);

    const resolutionSection = h("div", { class: "jb-row" }, [getHWBtn, h("label", {}, ["Width"]), widthInput, switchHWBtn, h("label", {}, ["Height"]), heightInput]);

    const sumCaption = h("textarea", { class: "jb-sum-caption scroll-hide", placeholder: "global caption", rows: "1" });
    const sumMeta = h("textarea", { class: "jb-sum-caption scroll-hide", placeholder: "style, genre", rows: "1" });
    const canvasRadioInputs = [];
    const canvasRadios = CANVAS_TYPES.map((t) => {
        const id = `jb-canvas-${t}`;
        const radio = h("input", { type: "radio", name: "jb-canvas", value: t, id, checked: state.summary.canvas === t });
        radio.addEventListener("change", () => {
            if (radio.checked) state.summary.canvas = t;
        });
        canvasRadioInputs.push(radio);
        return h("label", { class: "jb-radio", for: id }, [radio, t]);
    });

    const summarySection = h("div", { class: "jb-section" }, [
        h("div", { class: "jb-row" }, canvasRadios),
        h("label", { class: "jb-fld-label", for: "jb-sum-caption" }, ["Caption"]),
        sumCaption, sumMeta
    ]);
    sumCaption.id = "jb-sum-caption";

    const addBtn = h("button", { type: "button", class: "jb-add" }, ["Add Item"]);
    const clearBtn = h("button", { type: "button", class: "jb-clear" }, ["Clear All"]);
    const listEl = h("div", { class: "jb-list" });
    const listSection = h("div", { class: "jb-section jb-list-section" }, [h("div", { class: "jb-list-toolbar" }, [addBtn, clearBtn]), listEl]);

    const dialogInput = h("textarea", { class: "jb-dialog-input", placeholder: "Compiled Prompt or Layout Draft", spellcheck: "false" });
    const dialogWidth = h("input", { type: "number", min: "16", step: "16", class: "jb-dialog-width" });
    const dialogHeight = h("input", { type: "number", min: "16", step: "16", class: "jb-dialog-height" });
    const dialogClose = h("button", { type: "button", class: "jb-dialog-close", title: "Close" }, ["\u00D7"]);
    const dialogLoad = h("button", { type: "button", class: "jb-dialog-load" }, ["Load"]);
    const modal = h("div", { class: "jb-modal jb-hidden" }, [
        h("div", { class: "jb-dialog" }, [
            dialogClose,
            h("div", { class: "jb-dialog-body" }, [dialogInput, h("div", { class: "jb-dialog-dims" }, [h("label", {}, ["Width"]), dialogWidth, h("label", {}, ["Height"]), dialogHeight])]),
            dialogLoad,
        ]),
    ]);

    const fileInput = h("input", { type: "file", accept: ".json,application/json", class: "jb-file" });
    fileInput.style.display = "none";
    const imageInput = h("input", { type: "file", accept: "image/*", class: "jb-file" });
    imageInput.style.display = "none";

    const topRow = h("div", { class: "jb-top" }, [resolutionSection, sendPrompt, saveLoadSection]);
    const side = h("div", { class: "jb-side" }, [topRow, summarySection, listSection]);
    const root = h("div", { id: "json_builder_root", class: "jb-root" }, [canvasSection, side, modal, imageInput, fileInput]);

    tab.textContent = "";
    tab.appendChild(root);

    function loadDraft(draft) {
        state.width = draft.width;
        state.height = draft.height;
        state.summary.caption = draft.summary.caption;
        state.summary.meta = draft.summary.meta.join(", ");
        state.summary.canvas = draft.summary.canvas;
        state.summary.extra = "";
        state.items = draft.items.map((item) => ({
            id: ++idCounter,
            label: item.label,
            caption: item.caption,
            text: item.text || "",
            bbox: item.bbox.slice(),
        }));

        widthInput.value = state.width;
        heightInput.value = state.height;
        sumCaption.value = state.summary.caption;
        sumMeta.value = state.summary.meta;

        autoGrow(sumCaption);
        autoGrow(sumMeta);
        canvasRadioInputs.forEach((radio) => {
            radio.checked = radio.value === state.summary.canvas;
        });

        fitStage();
        renderAll();
    }

    function openDialog() {
        loadPromptBtn.classList.remove("jb-invalid");
        dialogInput.value = "";
        dialogWidth.value = state.width;
        dialogHeight.value = state.height;
        modal.classList.remove("jb-hidden");
        dialogInput.focus();
    }

    function closeDialog() {
        modal.classList.add("jb-hidden");
    }

    function handleDialogLoad() {
        text = dialogInput.value.trim();
        if (text === "") {
            closeDialog();
            return;
        }

        // trim before/after json
        start = 0;
        end = text.length - 1;
        while (text[start] !== "{" && start < end) ++start;
        while (text[end]   !== "}" && end > start) --end;

        if (start == end) {
            closeDialog();
            return;
        }
        else {
            text = text.slice(start, end+1)
        }
        
        try {
            const draft = decompilePrompt(text, parseFloat(dialogWidth.value), parseFloat(dialogHeight.value));
            loadDraft(draft);
        } catch {
            loadPromptBtn.classList.add("jb-invalid");
        }
        closeDialog();
    }

    getHWBtn.addEventListener("click", getHW);
    switchHWBtn.addEventListener("click", switchHW);
    loadPromptBtn.addEventListener("click", openDialog);
    dialogClose.addEventListener("click", closeDialog);
    dialogLoad.addEventListener("click", handleDialogLoad);

    saveJsonBtn.addEventListener("click", () => {
        const name = prompt("Save JSON as", "layout.json");
        if (name === null || name.trim() === "") return;
        const blob = new Blob([JSON.stringify(buildJson(), null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const link = h("a", { href: url, download: name.trim() });
        document.body.appendChild(link);
        link.click();
        link.remove();
        URL.revokeObjectURL(url);
    });

    loadJsonBtn.addEventListener("click", () => {
        loadJsonBtn.classList.remove("jb-invalid");
        fileInput.value = "";
        fileInput.click();
    });

    fileInput.addEventListener("change", () => {
        const file = fileInput.files?.[0];
        if (!file) return;
        const reader = new FileReader();
        reader.addEventListener("load", () => {
            try {
                const draft = decompilePrompt(reader.result, NaN, NaN);
                loadDraft(draft);
            } catch {
                loadJsonBtn.classList.add("jb-invalid");
            }
        });
        reader.readAsText(file);
    });

    loadImageBtn.addEventListener("click", () => {
        imageInput.value = "";
        imageInput.click();
    });

    imageInput.addEventListener("change", function(event) {
        const image = event.target.files[0];
        if (!image) return;

        if (image.type.startsWith("image/")) {
            const imageURL = URL.createObjectURL(image);
            const img = new Image();

            img.onload = function() {
                const width = round16(img.naturalWidth);
                const height = round16(img.naturalHeight);
                widthInput.value = width;
                heightInput.value = height;
                applyResolution(width, height);

                stage.style.backgroundImage = `linear-gradient(to right, color-mix(in srgb, var(--border-color-primary) 60%, transparent) 1px, transparent 1px), linear-gradient(to bottom, color-mix(in srgb, var(--border-color-primary) 60%, transparent) 1px, transparent 1px), url("${imageURL}")`;
                stage.style.backgroundSize = "16px 16px, 16px 16px, cover";
            };

            img.src = imageURL;
        }
    });


    // ----- canvas sizing -----

    function fitStage() {
        const inset = 32;
        const cw = Math.max(1, canvasSection.clientWidth - inset);
        const ch = Math.max(1, canvasSection.clientHeight - inset);
        const ratio = state.width / state.height;
        let w = cw;
        let hgt = cw / ratio;
        if (hgt > ch) {
            hgt = ch;
            w = ch * ratio;
        }
        stage.style.width = w + "px";
        stage.style.height = hgt + "px";
        clampPan();
        resetView();
    }

    function applyView() {
        stage.style.transform = `translate(${view.panX}px, ${view.panY}px) scale(${view.scale})`;
        stage.style.setProperty("--jb-text-scale", String(1 / Math.max(1, view.scale)));
    }

    function clampAxis(pan, canvasSize, stageSize) {
        const diff = (stageSize - canvasSize) / 2;
        return diff >= 0 ? clamp(pan, -diff, diff) : clamp(pan, diff, -diff);
    }

    function clampPan() {
        const c = canvasSection.getBoundingClientRect();
        const r = stage.getBoundingClientRect();
        view.panX = clampAxis(view.panX, c.width, r.width);
        view.panY = clampAxis(view.panY, c.height, r.height);
    }

    function zoomAt(clientX, clientY, factor) {
        const next = clamp(view.scale * factor, MIN_ZOOM, MAX_ZOOM);
        const ratio = next / view.scale;
        if (ratio === 1) return;
        const r = stage.getBoundingClientRect();
        view.panX += (clientX - (r.left + r.width / 2)) * (1 - ratio);
        view.panY += (clientY - (r.top + r.height / 2)) * (1 - ratio);
        view.scale = next;
        applyView();
        clampPan();
        applyView();
    }

    function resetView() {
        view.scale = 1;
        view.panX = 0;
        view.panY = -48;
        applyView();
    }

    function startPan(e) {
        const sx = e.clientX;
        const sy = e.clientY;
        const px = view.panX;
        const py = view.panY;
        stage.classList.add("jb-panning");
        function move(ev) {
            view.panX = px + (ev.clientX - sx);
            view.panY = py + (ev.clientY - sy);
            clampPan();
            applyView();
        }
        function up() {
            window.removeEventListener("pointermove", move);
            window.removeEventListener("pointerup", up);
            stage.classList.remove("jb-panning");
        }
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
    }

    stage.addEventListener(
        "wheel",
        (e) => {
            e.preventDefault();
            zoomAt(e.clientX, e.clientY, e.deltaY < 0 ? 1.2 : 1 / 1.2);
        },
        { passive: false },
    );

    stage.addEventListener("pointerdown", (e) => {
        if (e.button !== 1) return;
        e.preventDefault();
        startPan(e);
    });

    stage.addEventListener("dblclick", (e) => {
        if (e.target.closest(".jb-box")) return;
        resetView();
    });

    function updateBoxPosition(item) {
        const ref = canvasRefs.get(item.id);
        if (!ref) return;
        const [x1, y1, x2, y2] = item.bbox;
        ref.el.style.left = (x1 / state.width) * 100 + "%";
        ref.el.style.top = (y1 / state.height) * 100 + "%";
        ref.el.style.width = ((x2 - x1) / state.width) * 100 + "%";
        ref.el.style.height = ((y2 - y1) / state.height) * 100 + "%";
    }

    function syncListNums(item) {
        const ref = listRefs.get(item.id);
        if (!ref) return;
        ref.numInputs.forEach((inp, i) => {
            if (document.activeElement !== inp) inp.value = item.bbox[i];
        });
    }

    function makeEditable(item, field) {
        const ta = h("textarea", { class: "jb-field", placeholder: field, readonly: "", spellcheck: "false" });
        ta.value = item[field] || "";
        ta.addEventListener("dblclick", () => {
            ta.readOnly = false;
            ta.focus();
        });
        ta.addEventListener("blur", () => {
            ta.readOnly = true;
        });
        ta.addEventListener("input", () => {
            item[field] = ta.value;
            const ref = listRefs.get(item.id);
            if (!ref) return;
            const inp = field === "caption" ? ref.captionInput : ref.textInput;
            if (inp && document.activeElement !== inp) {
                inp.value = ta.value;
                autoGrow(inp);
            }
        });
        return ta;
    }

    function startDrag(item, e) {
        const ref = canvasRefs.get(item.id);
        const rect = stage.getBoundingClientRect();
        const scaleX = state.width / rect.width;
        const scaleY = state.height / rect.height;
        const sx = e.clientX;
        const sy = e.clientY;
        const [x1, y1, x2, y2] = item.bbox;
        const w = x2 - x1;
        const hgt = y2 - y1;
        let moved = false;

        function move(ev) {
            const dx = (ev.clientX - sx) * scaleX;
            const dy = (ev.clientY - sy) * scaleY;
            if (!moved && Math.hypot(dx, dy) < 3) return;
            moved = true;
            ref.el.classList.add("jb-active");
            const nx1 = clamp(Math.round(x1 + dx), 0, state.width - w);
            const ny1 = clamp(Math.round(y1 + dy), 0, state.height - hgt);
            item.bbox = [nx1, ny1, nx1 + w, ny1 + hgt];
            updateBoxPosition(item);
            syncListNums(item);
        }

        function up() {
            window.removeEventListener("pointermove", move);
            window.removeEventListener("pointerup", up);
            ref.el.classList.remove("jb-active");
        }

        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
    }

    function startResize(item, e) {
        e.stopPropagation();
        const ref = canvasRefs.get(item.id);
        const rect = stage.getBoundingClientRect();
        const scaleX = state.width / rect.width;
        const scaleY = state.height / rect.height;
        const sx = e.clientX;
        const sy = e.clientY;
        const [x1, y1, x2, y2] = item.bbox;
        ref.el.classList.add("jb-active");

        function move(ev) {
            const nx2 = clamp(Math.round(x2 + (ev.clientX - sx) * scaleX), x1 + 16, state.width);
            const ny2 = clamp(Math.round(y2 + (ev.clientY - sy) * scaleY), y1 + 16, state.height);
            item.bbox = [x1, y1, nx2, ny2];
            updateBoxPosition(item);
            syncListNums(item);
        }

        function up() {
            window.removeEventListener("pointermove", move);
            window.removeEventListener("pointerup", up);
            ref.el.classList.remove("jb-active");
        }

        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
    }

    function createBox(item) {
        const el = h("div", { class: "jb-box", dataset: { id: String(item.id) } });
        el.appendChild(h("div", { class: "jb-box-tag" }, [item.label]));

        const caption = makeEditable(item, "caption");
        el.appendChild(caption);

        let text = null;
        if (item.label === "text") {
            text = makeEditable(item, "text");
            text.classList.add("jb-box-text");
            el.appendChild(text);
        }

        const handle = h("div", { class: "jb-box-handle" });
        handle.addEventListener("pointerdown", (ev) => {
            if (ev.button !== 0) return;
            startResize(item, ev);
        });
        el.appendChild(handle);

        el.addEventListener("pointerdown", (ev) => {
            if (ev.button !== 0) return;
            if (ev.target === handle) return;
            if (ev.target.tagName === "TEXTAREA" && !ev.target.readOnly) return;
            ev.preventDefault();
            startDrag(item, ev);
        });

        canvasRefs.set(item.id, { el, caption, text });
        updateBoxPosition(item);
        return el;
    }

    function renderCanvas() {
        stage.textContent = "";
        canvasRefs.clear();
        for (const item of state.items) stage.appendChild(createBox(item));
    }

    // ----- list -----

    function createRow(item) {
        const row = h("div", { class: "jb-item", dataset: { id: String(item.id) } });

        const top = h("div", { class: "jb-item-top" });
        const radios = LABELS.map((label) => {
            const id = `jb-${item.id}-${label}`;
            const radio = h("input", {
                type: "radio",
                name: `jb-label-${item.id}`,
                value: label,
                id,
                checked: item.label === label,
            });
            radio.addEventListener("change", () => {
                if (radio.checked) {
                    item.label = label;
                    renderAll();
                }
            });
            return h("label", { class: "jb-radio", for: id }, [radio, label]);
        });
        top.append(...radios);

        const placeholders = ["x1", "y1", "x2", "y2"];
        const nums = h("div", { class: "jb-item-nums" });
        const numInputs = item.bbox.map((value, i) => {
            if (i === 0) {
                nums.appendChild(h("label", {}, ["↖"]));
            }
            if (i === 2) {
                nums.appendChild(h("label", {}, ["↘"]));
            }
            const inp = h("input", { type: "number", class: "jb-num", placeholder: placeholders[i], value });
            inp.addEventListener("input", () => {
                const v = parseFloat(inp.value);
                if (!Number.isNaN(v)) {
                    item.bbox[i] = v;
                    updateBoxPosition(item);
                }
            });
            nums.appendChild(inp);
            return inp;
        });
        top.appendChild(nums);


        const remove = h("button", { type: "button", class: "jb-remove", title: "Remove" }, ["\u00D7"]);
        remove.addEventListener("click", () => removeItem(item.id));
        top.appendChild(remove);
        row.appendChild(top);

        const caption = h("textarea", { class: "jb-item-caption scroll-hide", placeholder: "caption", rows: "1", value: item.caption });
        caption.addEventListener("input", () => {
            item.caption = caption.value;
            autoGrow(caption);
            const ref = canvasRefs.get(item.id);
            if (ref && document.activeElement !== ref.caption) ref.caption.value = caption.value;
        });
        row.appendChild(caption);

        let textInput = null;
        if (item.label === "text") {
            textInput = h("input", { type: "text", class: "jb-item-text", placeholder: "text", value: item.text });
            textInput.addEventListener("input", () => {
                item.text = textInput.value;
                const ref = canvasRefs.get(item.id);
                if (ref?.text && document.activeElement !== ref.text) ref.text.value = textInput.value;
            });
            row.appendChild(textInput);
        }

        listRefs.set(item.id, { row, captionInput: caption, textInput, numInputs });
        return row;
    }

    function renderList() {
        listEl.textContent = "";
        listRefs.clear();
        for (const item of state.items) listEl.appendChild(createRow(item));
    }

    function renderAll() {
        renderList();
        renderCanvas();
    }

    function addItem() {
        state.items.push(newItem());
        renderAll();
    }

    function removeItem(id) {
        const index = state.items.findIndex((it) => it.id === id);
        if (index >= 0) state.items.splice(index, 1);
        if (state.items.length === 0) state.items.push(newItem());
        renderAll();
    }

    function clearItems() {
        state.items = [newItem()];
        renderAll();
    }

    // ----- inputs -----

    function applyResolution(w, h) {
        state.width = w;
        state.height = h;
        fitStage();
        renderCanvas();
    }

    function clampItemsToCanvas() {
        for (const item of state.items) {
            const bw = Math.min(item.bbox[2] - item.bbox[0], state.width);
            const bh = Math.min(item.bbox[3] - item.bbox[1], state.height);
            const x1 = clamp(item.bbox[0], 0, state.width - bw);
            const y1 = clamp(item.bbox[1], 0, state.height - bh);
            item.bbox = [x1, y1, x1 + bw, y1 + bh];
            syncListNums(item);
        }
        renderCanvas();
    }

    widthInput.addEventListener("input", () => {
        const v = parseInt(widthInput.value, 10);
        if (v > 0) applyResolution(v, state.height);
    });
    widthInput.addEventListener("change", clampItemsToCanvas);

    heightInput.addEventListener("input", () => {
        const v = parseInt(heightInput.value, 10);
        if (v > 0) applyResolution(state.width, v);
    });
    heightInput.addEventListener("change", clampItemsToCanvas);

    sumCaption.addEventListener("input", () => {
        state.summary.caption = sumCaption.value;
        autoGrow(sumCaption);
    });
    sumMeta.addEventListener("input", () => {
        state.summary.meta = sumMeta.value;
        autoGrow(sumMeta);
    });

    addBtn.addEventListener("click", addItem);
    clearBtn.addEventListener("click", clearItems);

    // ----- submit -----

    function buildJson() {
        const meta = state.summary.meta
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean);
        const summary = {};
        if (meta.length) summary.meta = meta;
        summary.canvas = state.summary.canvas;
        summary.caption = state.summary.caption;
        return {
            width: state.width,
            height: state.height,
            bbox_coord_space: "abs",
            bbox_format: "xyxy",
            summary,
            items: state.items.map((item) => {
                const out = { label: item.label, caption: item.caption, bbox: item.bbox.map((n) => Math.round(n)) };
                if (item.label === "text") out.text = item.text;
                return out;
            }),
        };
    }

    function validate() {
        root.querySelectorAll(".jb-invalid").forEach((el) => {
            el.classList.remove("jb-invalid");
        });
        const invalid = [];

        if (state.summary.caption.trim() === "") invalid.push(sumCaption);

        for (const item of state.items) {
            const list = listRefs.get(item.id);
            const canvas = canvasRefs.get(item.id);

            if (item.caption.trim() === "") {
                if (list) invalid.push(list.captionInput);
                if (canvas) invalid.push(canvas.caption);
            }
            if (item.label === "text" && item.text.trim() === "") {
                if (list?.textInput) invalid.push(list.textInput);
                if (canvas?.text) invalid.push(canvas.text);
            }
        }

        invalid.forEach((el) => {
            el.classList.add("jb-invalid");
        });
        return invalid.length === 0;
    }

    function submit() {
        which = get_uiCurrentTab().id;
        if (which != "tab_txt2img-button" && which != "tab_img2img-button") return;

        if (!validate()) return;
        let prompt = null;

        try {
            prompt = compilePrompt(JSON.stringify(buildJson()));
        } catch (e) {
            alert(e);
            return;
        }

        if (state.summary.extra.trim() !== "") {
            prompt += "\n" + state.summary.extra;
        }

        const promptEl = which === "tab_img2img-button" ? i2i_prompt : t2i_prompt;
        const widthEl = which === "tab_img2img-button" ? i2i_width : t2i_width;
        const heightEl = which === "tab_img2img-button" ? i2i_height : t2i_height;

        promptEl.value = prompt.replaceAll("\n", " ");
        widthEl.value = state.width;
        heightEl.value = state.height;
        updateInput(promptEl);
        updateInput(widthEl);
        updateInput(heightEl);

        if (which === "tab_img2img-button") switch_to_img2img();
        else switch_to_txt2img();
    }

    function getHW() {
        image = selected_gallery_button()?.querySelector("img");
        if ( image && !stage.style.backgroundImage.includes(`url("${image.src}")`) ) {
            widthInput.value = image.naturalWidth;
            heightInput.value = image.naturalHeight;
            applyResolution(image.naturalWidth, image.naturalHeight);

            stage.style.backgroundImage = `linear-gradient(to right, color-mix(in srgb, var(--border-color-primary) 60%, transparent) 1px, transparent 1px), linear-gradient(to bottom, color-mix(in srgb, var(--border-color-primary) 60%, transparent) 1px, transparent 1px), url("${image.src}")`;
            stage.style.backgroundSize = "16px 16px, 16px 16px, cover";
        }
        else {
            which = get_uiCurrentTab().id;
            if (which != "tab_txt2img-button" && which != "tab_img2img-button") return;

            const widthEl = which === "tab_img2img-button" ? i2i_width : t2i_width;
            const heightEl = which === "tab_img2img-button" ? i2i_height : t2i_height;
            widthInput.value = widthEl.value;
            heightInput.value = heightEl.value;
            applyResolution(widthEl.value, heightEl.value);

            stage.style.backgroundImage = "linear-gradient(to right, color-mix(in srgb, var(--border-color-primary) 60%, transparent) 1px, transparent 1px), linear-gradient(to bottom, color-mix(in srgb, var(--border-color-primary) 60%, transparent) 1px, transparent 1px)";
            stage.style.backgroundSize = "16px 16px";
        }

        clampItemsToCanvas();
    }

    function switchHW() {
        widthInput.value = state.height;
        heightInput.value = state.width;
        applyResolution(state.height, state.width);
        clampItemsToCanvas();
    }

    sendPrompt.addEventListener("click", () => submit());

    // ----- init -----

    renderAll();
    fitStage();
    requestAnimationFrame(fitStage);
    if (window.ResizeObserver) new ResizeObserver(fitStage).observe(canvasSection);
});
