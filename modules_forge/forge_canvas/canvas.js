// original (AGPL3): lllyasviel https://github.com/lllyasviel/stable-diffusion-webui-forge
// deobfuscate, hotkeys: Haoming02 https://github.com/Haoming02/sd-webui-forge-classic
// eraser, consolidation of eventlisteners, assorted little adjustments: DoE

class GradioTextAreaBind {
    constructor(id, className) {
        this.target = document.querySelector(`#${id}.${className} textarea`);
        this.sync_lock = false;
        this.previousValue = "";
    }

    set_value(value) {
        if (this.sync_lock) return;
        this.sync_lock = true;
        this.target.value = value;
        this.previousValue = value;
        const event = new Event("input", { bubbles: true });
        Object.defineProperty(event, "target", { value: this.target });
        this.target.dispatchEvent(event);
        this.sync_lock = false;
    }

    listen(callback) {
        setInterval(() => {
            if (this.target.value !== this.previousValue) {
                this.previousValue = this.target.value;
                if (this.sync_lock) return;
                this.sync_lock = true;
                callback(this.target.value);
                this.sync_lock = false;
            }
        }, 750);
    }
}

class ForgeCanvas {
    constructor(
        uuid,
        no_upload = false,
        no_scribbles = false,
        contrast_scribbles = false,
        initial_height = 512,
        scribbleColor = "#000000",
        scribbleColorFixed = false,
        scribbleWidth = 4,
        scribbleWidthFixed = false,
        scribbleAlpha = 100,
        scribbleAlphaFixed = false,
        scribbleSoftness = 0,
        scribbleSoftnessFixed = false,
    ) {
        this.gradio_config = gradio_config;
        this.uuid = uuid;

        this.no_upload = no_upload;
        this.no_scribbles = no_scribbles;
        this.contrast_scribbles = contrast_scribbles;

        this.img = null;
        this.imgX = 0;
        this.imgY = 0;
        this.orgWidth = 0;
        this.orgHeight = 0;
        this.imgScale = 1;
        this.initial_height = initial_height;

        this.dragging = false;
        this.resizing = false;
        this.drawing = false;
        this.contrast_pattern = null;

        this.scribbleColor = scribbleColor;
        this.scribbleColorFixed = (scribbleColorFixed || this.contrast_scribbles);
        this.scribbleWidth = scribbleWidth;
        this.scribbleWidthFixed = scribbleWidthFixed;
        this.scribbleAlpha = scribbleAlpha;
        this.scribbleAlphaFixed = (scribbleAlphaFixed || this.contrast_scribbles);
        this.scribbleSoftness = scribbleSoftness;
        this.scribbleSoftnessFixed = (scribbleSoftnessFixed || this.contrast_scribbles);

        this.history = [];
        this.historyIndex = -1;
        this.maximized = false;
        this.originalState = {};
        this.pointerInsideContainer = false;
        this.temp_canvas = document.createElement("canvas");
        this.temp_draw_points = [];
        this.temp_draw_bg = null;
        this.erasing = false;

        this.background_gradio_bind = new GradioTextAreaBind(this.uuid, "logical_image_background");
        this.foreground_gradio_bind = new GradioTextAreaBind(this.uuid, "logical_image_foreground");
        this.init();

        this._held_W = false;
        this._held_A = false;
        this._held_S = false;
    }

    init() {
        this.container = document.getElementById(`container_${this.uuid}`);

        const imageContainer = document.getElementById(`imageContainer_${this.uuid}`);
        this.drawingCanvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const toolbar = document.getElementById(`toolbar_${this.uuid}`);

        this.maxButton = document.getElementById(`maxButton_${this.uuid}`);
        const uploadButton = document.getElementById(`uploadButton_${this.uuid}`);
        const removeButton = document.getElementById(`removeButton_${this.uuid}`);
        const centerButton = document.getElementById(`centerButton_${this.uuid}`);
        const resetButton = document.getElementById(`resetButton_${this.uuid}`);
        const undoButton = document.getElementById(`undoButton_${this.uuid}`);
        const redoButton = document.getElementById(`redoButton_${this.uuid}`);
        this.eraserButton = document.getElementById(`eraserButton_${this.uuid}`);

        const uploadHint = document.getElementById(`uploadHint_${this.uuid}`);
        this.scribbleIndicator = document.getElementById(`scribbleIndicator_${this.uuid}`);

        if (this.scribbleColorFixed) document.getElementById(`scribbleColorBlock_${this.uuid}`).style.display = "none";
        const scribbleColor = document.getElementById(`scribbleColor_${this.uuid}`);
        scribbleColor.value = this.scribbleColor;

        if (this.scribbleWidthFixed) document.getElementById(`scribbleWidthBlock_${this.uuid}`).style.display = "none";
        const scribbleWidth = document.getElementById(`scribbleWidth_${this.uuid}`);
        scribbleWidth.value = this.scribbleWidth;

        if (this.scribbleAlphaFixed) document.getElementById(`scribbleAlphaBlock_${this.uuid}`).style.display = "none";
        const scribbleAlpha = document.getElementById(`scribbleAlpha_${this.uuid}`);
        scribbleAlpha.value = this.scribbleAlpha;

        if (this.scribbleSoftnessFixed) document.getElementById(`scribbleSoftnessBlock_${this.uuid}`).style.display = "none";
        const scribbleSoftness = document.getElementById(`scribbleSoftness_${this.uuid}`);
        scribbleSoftness.value = this.scribbleSoftness;

        const indicatorSize = this.scribbleWidth * 20;
        this.scribbleIndicator.style.width = `${indicatorSize}px`;
        this.scribbleIndicator.style.height = `${indicatorSize}px`;

        this.container.style.height = `${this.initial_height}px`;
        this.drawingCanvas.width = imageContainer.clientWidth;
        this.drawingCanvas.height = imageContainer.clientHeight;

        this.drawContext = this.drawingCanvas.getContext("2d", { willReadFrequently: true });
        this.drawingCanvas.style.cursor = "crosshair";

        this.has_focus = false;

        if (this.no_scribbles) {
            toolbar.querySelector(".forge-toolbar-box-b").style.display = "none";
            resetButton.style.display = "none";
            undoButton.style.display = "none";
            redoButton.style.display = "none";
            this.eraserButton.style.display = "none";
        }

        if (this.no_upload) {
            uploadButton.style.display = "none";
            uploadHint.style.display = "none";
            this.container.style.cursor = "";
        }
        else {
            this.container.style.cursor = "pointer";
        }

        if (this.contrast_scribbles) {
            const size = 10;
            const tempCanvas = this.temp_canvas;
            tempCanvas.width = size * 2;
            tempCanvas.height = size * 2;
            const tempCtx = tempCanvas.getContext("2d");
            tempCtx.fillStyle = "#ffffff";
            tempCtx.fillRect(0, 0, size, size);
            tempCtx.fillRect(size, size, size, size);
            tempCtx.fillStyle = "#000000";
            tempCtx.fillRect(size, 0, size, size);
            tempCtx.fillRect(0, size, size, size);
            this.contrast_pattern = this.drawContext.createPattern(tempCanvas, "repeat");
            this.drawingCanvas.style.opacity = "0.5";
        }

        this.maxButton.addEventListener("click", () => {
            this.toggleMaximize();
        });

        removeButton.addEventListener("click", () => {
            this.removeImage();
            this.resetImage();
            this.scribbleIndicator.style.display = "none";
        });

        centerButton.addEventListener("click", () => {
            this.adjustInitialPositionAndScale();
            this.drawImage();
        });

        if (!this.no_upload) {
            document.getElementById(`imageInput_${this.uuid}`).addEventListener("change", (e) => {
                this.handleFileUpload(e.target.files[0]);
            });

            uploadButton.addEventListener("click", () => {
                document.getElementById(`imageInput_${this.uuid}`).click();
            });
        }
        if (!this.no_scribbles) {
            resetButton.addEventListener("click", () => {
                this.resetImage();
            });

            undoButton.addEventListener("click", () => {
                this.undo();
            });

            redoButton.addEventListener("click", () => {
                this.redo();
            });

            this.eraserButton.addEventListener("click", () => {
                this.toggleEraser();
            });

            scribbleColor.addEventListener("input", (e) => {
                this.scribbleColor = e.target.value;
                this.scribbleIndicator.style.borderColor = this.scribbleColor;
            });

            scribbleWidth.addEventListener("input", (e) => {
                this.scribbleWidth = e.target.value;
                const indicatorSize = this.scribbleWidth * 20;
                this.scribbleIndicator.style.width = `${indicatorSize}px`;
                this.scribbleIndicator.style.height = `${indicatorSize}px`;
            });

            scribbleAlpha.addEventListener("input", (e) => {
                this.scribbleAlpha = e.target.value;
            });

            scribbleSoftness.addEventListener("input", (e) => {
                this.scribbleSoftness = e.target.value;
            });
        }

        this.container.addEventListener("pointerdown", (e) => {
            this.has_focus = true;

            const rect = this.container.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            if (e.button === 2 && this.isInsideImage(x, y)) {
                this.dragging = true;
                this.offsetX = x - this.imgX;
                this.offsetY = y - this.imgY;
                this.drawingCanvas.style.cursor = "grabbing";
                this.scribbleIndicator.style.display = "none";
            }
            else if (e.button === 1 && this.img) { // middle-click: center 
                this.adjustInitialPositionAndScale();
                this.drawImage();
                e.preventDefault();
            }
            else if (e.button === 0) {
                if (!this.img && !this.no_upload) {
                    document.getElementById(`imageInput_${this.uuid}`).click();
                }
                else if (this.img && !this.no_scribbles) {
                    const rect = this.drawingCanvas.getBoundingClientRect();
                    this.drawing = true;
                    this.drawingCanvas.style.cursor = "crosshair";
                    this.temp_draw_points = [];
                    this.temp_draw_bg = this.drawContext.getImageData(0, 0, this.drawingCanvas.width, this.drawingCanvas.height);
                    this.handleDraw(e);
                }
            }
        });

        this.container.addEventListener("pointermove", (e) => {
            if (this.drawing) this.handleDraw(e);
            else if (this.dragging) {
                const rect = this.container.getBoundingClientRect();
                const x = e.clientX - rect.left;
                const y = e.clientY - rect.top;
                this.imgX = x - this.offsetX;
                this.imgY = y - this.offsetY;
                this.drawImage();
            }
            if (this.img && !this.dragging && !this.no_scribbles) {
                const rect = this.container.getBoundingClientRect();
                const indicatorSize = this.scribbleWidth * 10;
                this.scribbleIndicator.style.left = `${e.clientX - rect.left - indicatorSize}px`;
                this.scribbleIndicator.style.top = `${e.clientY - rect.top - indicatorSize}px`;
            }
        });

        this.container.addEventListener("pointerup", () => {
            if (this.drawing) {
                this.drawing = false;
                this.saveState();
            }
            if (this.dragging) {
                this.dragging = false;
            }
            this.drawingCanvas.style.cursor = (this.no_scribbles) ? "" : "crosshair";
        });

        const resizeLine = document.getElementById(`resizeLine_${this.uuid}`);
        resizeLine.addEventListener("pointerdown", (e) => {
            this.resizing = true;
            this.scribbleIndicator.style.display = "none";
            e.preventDefault();
            e.stopPropagation();
        });

        document.addEventListener("pointermove", (e) => {
            if (this.resizing) {
                const rect = this.container.getBoundingClientRect();
                const newHeight = e.clientY - rect.top;
                this.container.style.height = `${newHeight}px`;
                e.preventDefault();
                e.stopPropagation();
            }
        });

        document.addEventListener("pointerup", () => {
            this.resizing = false;
            if (this.img && !this.no_scribbles) this.scribbleIndicator.style.display = "inline-block";
        });

        toolbar.addEventListener("pointerdown", (e) => {
            this.has_focus = true;
            e.stopPropagation();
        });

        this.container.addEventListener("wheel", (e) => {
            if (!this.img) return;
            if (!this.has_focus) return;

            e.preventDefault();
            const delta = e.deltaY * -0.001;
            let scale = true;

            if (this._held_W) { // Width
                scribbleWidth.value = parseInt(scribbleWidth.value) - Math.sign(e.deltaY);
                updateInput(scribbleWidth);
                scale = false;
            }
            if (this._held_A) { // Alpha (Opacity)
                scribbleAlpha.value = parseInt(scribbleAlpha.value) - Math.sign(e.deltaY) * 5;
                updateInput(scribbleAlpha);
                scale = false;
            }
            if (this._held_S) { // Softness
                scribbleSoftness.value = parseInt(scribbleSoftness.value) - Math.sign(e.deltaY) * 5;
                updateInput(scribbleSoftness);
                scale = false;
            }

            if (!scale) return;

            const rect = this.container.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            const oldScale = this.imgScale;
            this.imgScale += delta;
            this.imgScale = Math.max(0.1, this.imgScale);
            
            this.imgX -= (this.orgWidth * (this.imgScale - oldScale)) / 2;
            this.imgY -= (this.orgHeight * (this.imgScale - oldScale)) / 2;

            this.drawImage();
        });

        this.container.addEventListener("contextmenu", (e) => {
            e.preventDefault();
            return false;
        });

        if (!this.no_upload) {
            this.container.addEventListener("dragover", (e) => {
                e.preventDefault();
                e.stopPropagation();
            });

            this.container.addEventListener("drop", (e) => {
                e.preventDefault();
                e.stopPropagation();
                imageContainer.style.cursor = "pointer";
                this.drawingCanvas.style.cursor = "crosshair";
                const dt = e.dataTransfer;
                const files = dt.files;
                if (files.length > 0) {
                    this.handleFileUpload(files[0]);
                }
            });
        }

        this.container.addEventListener("pointerenter", () => {
            this.pointerInsideContainer = true;
            toolbar.style.opacity = "1";
            if (this.img && !this.no_scribbles) this.scribbleIndicator.style.display = "inline-block";
        });

        this.container.addEventListener("pointerleave", () => {
            this.has_focus = false;
            this.pointerInsideContainer = false;
            toolbar.style.opacity = "0";
            this.scribbleIndicator.style.display = "none";
        });

        if (!this.no_upload) {
            document.addEventListener("paste", (e) => { // event listener on container instead?
                if (this.pointerInsideContainer) {
                    this.handlePaste(e);
                }
            });
        }

        document.addEventListener("keydown", (e) => {
            if (!this.pointerInsideContainer) return;
            if (e.ctrlKey && e.key === "z") {
                e.preventDefault();
                this.undo();
            }
            else if (e.ctrlKey && e.key === "y") {
                e.preventDefault();
                this.redo();
            }

            if (e.key === "w" && !this.scribbleWidthFixed)    this._held_W = true;
            if (e.key === "a" && !this.scribbleAlphaFixed)    this._held_A = true;
            if (e.key === "s" && !this.scribbleSoftnessFixed) this._held_S = true;
        });

        document.addEventListener("keyup", (e) => {
            this._held_W = false;
            this._held_A = false;
            this._held_S = false;

            if (!this.pointerInsideContainer) return;

            if (e.ctrlKey && e.key === "x") {
                e.preventDefault();
                this.resetImage();
            }
// Ctrl+Q to remove ? maybe not useful
// Ctrl+O to open ?

            if (e.key === "r") centerButton.click();

            if (e.key === "f") this.toggleMaximize();
            
            if (e.key === "e" && !this.scribbleColorFixed) scribbleColor.click();
        });

        this.updateUndoRedoButtons();

        this.background_gradio_bind.listen((value) => {
            this.loadImage(value);
        });

        this.foreground_gradio_bind.listen((value) => {
            this.loadDrawing(value);
        });
    }

    handleDraw(e) {
        const drawContext = this.drawContext;
        const rect = this.drawingCanvas.getBoundingClientRect();
        const x = (e.clientX - rect.left) / this.imgScale;
        const y = (e.clientY - rect.top) / this.imgScale;

        this.temp_draw_points.push([x, y]);
        drawContext.putImageData(this.temp_draw_bg, 0, 0);
        drawContext.beginPath();
        drawContext.moveTo(this.temp_draw_points[0][0], this.temp_draw_points[0][1]);

        if (this.temp_draw_points.length === 1) {
            drawContext.arc(x, y, 1, 0, Math.PI * 2);
        }
        else {
            for (let i = 1; i < this.temp_draw_points.length; i++) {
                drawContext.lineTo(this.temp_draw_points[i][0], this.temp_draw_points[i][1]);
            }
        }

        drawContext.lineCap = "round";
        drawContext.lineJoin = "round";
        drawContext.lineWidth = Math.max(1, (this.scribbleWidth / this.imgScale) * 20);

        if (this.erasing) {
            drawContext.globalCompositeOperation = "destination-out";
        }
        else {
            drawContext.globalCompositeOperation = "source-over";
        }

        if (this.contrast_scribbles) {
            drawContext.strokeStyle = this.contrast_pattern;
            drawContext.stroke();
            return;
        }

        drawContext.strokeStyle = this.scribbleColor;

        if (this.scribbleSoftness <= 0) {
            drawContext.globalAlpha = this.scribbleAlpha / 100;
            drawContext.stroke();
            return;
        }

        const outerWidth = drawContext.lineWidth;
        drawContext.lineWidth *= (1 - this.scribbleSoftness / 100);
        const innerWidth = drawContext.lineWidth * (1 - this.scribbleSoftness / 100);
        const stepWidth = Math.max(1, (outerWidth - innerWidth) / 24);
        const steps = (outerWidth - innerWidth) / stepWidth;

        drawContext.globalAlpha = 1.0 - Math.pow(1.0 - Math.min(this.scribbleAlpha / 100, 0.95), 1 / steps);

        for (let i = 0; i < steps; i++) {
            drawContext.lineWidth = innerWidth + stepWidth * i;
            drawContext.stroke();
        }
    }

    handleFileUpload(file) {
        if (file) {
            const reader = new FileReader();
            reader.onload = (e) => {
                this.loadImage(e.target.result);
            };
            reader.readAsDataURL(file);
        }
    }

    handlePaste(e) {
        const items = e.clipboardData.items;
        for (let i = 0; i < items.length; i++) {
            const item = items[i];
            if (item.type.indexOf("image") !== -1) {
                const file = item.getAsFile();
                this.handleFileUpload(file);
                break;
            }
        }
    }

    loadImage(base64) {
        if (typeof this.gradio_config !== "undefined") {
            if (!this.gradio_config.version.startsWith("4.")) return;
        } else {
            return;
        }

        const image = new Image();
        image.onload = () => {
            this.img = base64;
            this.orgWidth = image.width;
            this.orgHeight = image.height;
            this.drawingCanvas.width = image.width;
            this.drawingCanvas.height = image.height;
            this.adjustInitialPositionAndScale();
            this.drawImage();
            this.updateBackgroundImageData();
            this.saveState();
            document.getElementById(`imageInput_${this.uuid}`).value = null;
            document.getElementById(`uploadHint_${this.uuid}`).style.display = "none";
        };

        if (base64) {
            image.src = base64;
            if (!this.no_scribbles) this.scribbleIndicator.style.display = "inline-block";
        }
        else {
            this.img = null;
            this.drawingCanvas.width = 1;
            this.drawingCanvas.height = 1;
            this.adjustInitialPositionAndScale();
            this.drawImage();
            this.updateUndoRedoButtons();
        }
        this.history = [];
        this.historyIndex = -1;
    }

    loadDrawing(base64) {
        const image = new Image();
        image.onload = () => {
            this.drawContext.clearRect(0, 0, this.drawingCanvas.width, this.drawingCanvas.height);
            this.drawContext.drawImage(image, 0, 0);
            this.saveState();
        };
        if (base64) {
            image.src = base64;
        } else {
            this.drawContext.clearRect(0, 0, this.drawingCanvas.width, this.drawingCanvas.height);
            this.updateUndoRedoButtons();
        }
    }

    isInsideImage(x, y) {
        const scaledWidth = this.orgWidth * this.imgScale;
        const scaledHeight = this.orgHeight * this.imgScale;
        return x > this.imgX && x < this.imgX + scaledWidth && y > this.imgY && y < this.imgY + scaledHeight;
    }

    drawImage() {
        const image = document.getElementById(`image_${this.uuid}`);
        if (this.img) {
            const scaledWidth = this.orgWidth * this.imgScale;
            const scaledHeight = this.orgHeight * this.imgScale;
            image.src = this.img;
            image.style.width = `${scaledWidth}px`;
            image.style.height = `${scaledHeight}px`;
            image.style.left = `${this.imgX}px`;
            image.style.top = `${this.imgY}px`;
            image.style.display = "block";
            this.drawingCanvas.style.width = `${scaledWidth}px`;
            this.drawingCanvas.style.height = `${scaledHeight}px`;
            this.drawingCanvas.style.left = `${this.imgX}px`;
            this.drawingCanvas.style.top = `${this.imgY}px`;
        } else {
            image.src = "";
            image.style.display = "none";
        }
    }

    adjustInitialPositionAndScale() {
        const containerWidth = this.container.clientWidth - 20;
        const containerHeight = this.container.clientHeight - 20;
        const scaleX = containerWidth / this.orgWidth;
        const scaleY = containerHeight / this.orgHeight;
        this.imgScale = Math.min(scaleX, scaleY);
        const scaledWidth = this.orgWidth * this.imgScale;
        const scaledHeight = this.orgHeight * this.imgScale;
        this.imgX = (this.container.clientWidth - scaledWidth) / 2;
        this.imgY = (this.container.clientHeight - scaledHeight) / 2;
    }

    resetImage() {
        if (this.img) {
            this.drawContext.clearRect(0, 0, this.drawingCanvas.width, this.drawingCanvas.height);
            this.adjustInitialPositionAndScale();
            this.drawImage();
            this.saveState();
        }
    }

    removeImage() {
        this.img = null;
        const image = document.getElementById(`image_${this.uuid}`);
        this.drawContext.clearRect(0, 0, this.drawingCanvas.width, this.drawingCanvas.height);
        this.drawingCanvas.style.cursor = "";
        image.src = "";
        image.style.width = "0";
        image.style.height = "0";
        if (!this.no_upload) {
            document.getElementById(`uploadHint_${this.uuid}`).style.display = "inline-block";
        }
        this.loadImage(null);
        this.updateUndoRedoButtons();
    }

    saveState() {
        const imageData = this.drawContext.getImageData(0, 0, this.drawingCanvas.width, this.drawingCanvas.height);
        const currentImageData = this.history[this.historyIndex];

        let save = false;
        if (currentImageData) {
            if (this.temp_draw_points.length > 0) {
                const lineHalfWidth = Math.max(1, (this.scribbleWidth / this.imgScale) * 10);
                let minX = this.drawingCanvas.width - 1,  maxX = 0;
                let minY = this.drawingCanvas.height - 1, maxY = 0;

                for (const [x, y] of this.temp_draw_points) {
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }

                minX = Math.max(0, Math.floor(minX - lineHalfWidth));
                minY = Math.max(0, Math.floor(minY - lineHalfWidth));
                maxX = Math.min(this.drawingCanvas.width - 1,  Math.ceil(maxX + lineHalfWidth));
                maxY = Math.min(this.drawingCanvas.height - 1, Math.ceil(maxY + lineHalfWidth));

                this.temp_draw_points = [];
            
                const buf1 = new Uint32Array(imageData.data.buffer);
                const buf2 = new Uint32Array(currentImageData.data.buffer);
                for (let y = minY; y <= maxY; y++) {
                    let bufPos = y * this.drawingCanvas.width + minX;
                    for (let x = 0; x <= maxX - minX; x++) {
                        if (buf1[bufPos + x] !== buf2[bufPos + x]) {
                            save = true;
                            break;
                        }
                    }
                }
            }
            else {
                save = true;
            }
        }
        else {
            save = true;
        }

        if (save) {
            this.history = this.history.slice(0, this.historyIndex + 1);
            this.history.push(imageData);
            this.historyIndex++;
            if (this.historyIndex > 12) { // unlucky for some
//                this.history.shift();
//                this.historyIndex--;
                this.history.splice(9, 1);
                this.history.splice(7, 1);
                this.history.splice(4, 1);
                this.history.splice(1, 1);
                this.historyIndex -= 4;
            }
            this.updateDrawingData();
            this.updateUndoRedoButtons();
        }
    }

    restoreState() {
        const imageData = this.history[this.historyIndex];
        this.drawContext.putImageData(imageData, 0, 0);
        this.updateDrawingData();
        this.updateUndoRedoButtons();
    }

    undo() {
        if (this.historyIndex > 0) {
            this.historyIndex--;
            this.restoreState();
        }
    }

    redo() {
        if (this.historyIndex < this.history.length - 1) {
            this.historyIndex++;
            this.restoreState();
        }
    }

    updateUndoRedoButtons() {
        const undoButton = document.getElementById(`undoButton_${this.uuid}`);
        const redoButton = document.getElementById(`redoButton_${this.uuid}`);
        undoButton.disabled = this.historyIndex <= 0;
        redoButton.disabled = this.historyIndex >= this.history.length - 1;
        undoButton.style.opacity = undoButton.disabled ? "0.5" : "1";
        redoButton.style.opacity = redoButton.disabled ? "0.5" : "1";
    }

    updateBackgroundImageData() {
        if (!this.img) {
            this.background_gradio_bind.set_value("");
            return;
        }
        const image = document.getElementById(`image_${this.uuid}`);
        const tempCanvas = this.temp_canvas;
        const tempCtx = tempCanvas.getContext("2d");
        tempCanvas.width = this.orgWidth;
        tempCanvas.height = this.orgHeight;
        tempCtx.drawImage(image, 0, 0, this.orgWidth, this.orgHeight);
        const dataUrl = tempCanvas.toDataURL("image/png");
        this.background_gradio_bind.set_value(dataUrl);
    }

    updateDrawingData() {
        if (!this.img) {
            this.foreground_gradio_bind.set_value("");
            return;
        }
        const dataUrl = this.drawingCanvas.toDataURL("image/png");
        this.foreground_gradio_bind.set_value(dataUrl);
    }

    toggleMaximize() {
        if (this.maximized) {
            this.container.style.width = this.originalState.width;
            this.container.style.height = this.originalState.height;
            this.container.style.top = this.originalState.top;
            this.container.style.left = this.originalState.left;
            this.container.style.position = this.originalState.position;
            this.container.style.zIndex = this.originalState.zIndex;
            this.maxButton.innerText = "⛶";
            this.maximized = false;
        }
        else {
            this.originalState = {
                width:    this.container.style.width,
                height:   this.container.style.height,
                top:      this.container.style.top,
                left:     this.container.style.left,
                position: this.container.style.position,
                zIndex:   this.container.style.zIndex,
            };

            this.container.style.width = "100vw";
            this.container.style.height = "100vh";
            this.container.style.top = "0";
            this.container.style.left = "0";
            this.container.style.position = "fixed";
            this.container.style.zIndex = "1000";
            this.maxButton.innerText = "➖";
            this.maximized = true;
        }
        this.adjustInitialPositionAndScale();
        this.drawImage();
    }
    
    toggleEraser() {
        if (this.erasing) {
            this.erasing = false;
            this.eraserButton.style.transform = "";
            this.eraserButton.style.outline = "0px";
        } else {
            this.erasing = true;
            this.eraserButton.style.transform = "rotate(180deg)";
            this.eraserButton.style.outline = "1px solid red";
        }
    }
}

const True = true;
const False = false;
