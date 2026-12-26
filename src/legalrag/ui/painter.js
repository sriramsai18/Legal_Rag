/* Draws boxes and letters. With the graphics card all letters go in one call. A browser whose
   graphics acceleration is off has no WebGL; it stamps them one by one on a plain canvas. */

const FONT = 20; // size of a letter in the atlas
const CELL = 30; // and the square around it
const COLUMNS = 16;
const FLOATS = 9; // per letter: x, y, side, column, row, red, green, blue, alpha

const VERTEX = `
attribute vec3 place;
attribute vec2 cell;
attribute vec4 ink;
uniform vec2 screen;
uniform float ratio;
varying vec2 corner;
varying vec4 colour;
void main() {
  gl_Position = vec4(place.x / screen.x * 2.0 - 1.0, 1.0 - place.y / screen.y * 2.0, 0.0, 1.0);
  gl_PointSize = place.z * ratio;
  corner = cell;
  colour = ink;
}`;
const FRAGMENT = `
precision highp float;
uniform sampler2D atlas;
uniform vec2 grid;
varying vec2 corner;
varying vec4 colour;
void main() {
  float cover = texture2D(atlas, (corner + gl_PointCoord) / grid, -0.5).a;
  gl_FragColor = vec4(colour.rgb, 1.0) * colour.a * cover;
}`;

/* "#e11d24" as red, green and blue from 0 to 1 */
export const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);

function buildProgram(gl) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  return gl.getProgramParameter(program, gl.LINK_STATUS) ? program : null;
}

/* every letter in regular and in bold, on one sheet in one colour */
function drawSheet(chars, rows, ratio, colour) {
  const cell = Math.round(CELL * ratio);
  const sheet = Object.assign(document.createElement("canvas"), { width: cell * COLUMNS, height: cell * rows });
  const pen = sheet.getContext("2d");
  pen.textAlign = "center";
  pen.fillStyle = colour;
  [400, 700].forEach((weight, w) => {
    pen.font = `${weight} ${FONT * ratio}px "Courier New", Courier, monospace`;
    chars.forEach((c, i) => {
      const k = i + w * chars.length;
      pen.fillText(c, ((k % COLUMNS) + 0.5) * cell, (Math.floor(k / COLUMNS) + 0.7) * cell);
    });
  });
  return sheet;
}

/* The plain canvas. A Chrome without graphics acceleration takes very long over thousands of
   drawImage calls, so here the letters are written straight into the pixels of the picture. */
function flatPainter(canvas, chars, rows, indexOf) {
  const pen = canvas.getContext("2d", { alpha: false });
  if (!pen) return null;
  const sheets = new Map(); // cell size in pixels -> the letter sheet of that size
  const glyphs = new Map(); // size and letter -> x, y and cover of every pixel the letter touches
  let [R, W, H] = [1, 0, 0];
  let [picture, bytes, words] = [null, null, null];
  const byte = (v) => Math.round(v * 255);

  function glyph(cell, k) {
    const key = cell * 1024 + k;
    let found = glyphs.get(key);
    if (found) return found;
    let sheet = sheets.get(cell);
    if (!sheet) {
      const drawn = drawSheet(chars, rows, cell / CELL, "#fff");
      sheet = drawn.getContext("2d").getImageData(0, 0, drawn.width, drawn.height);
      sheets.set(cell, sheet);
    }
    const [left, top] = [(k % COLUMNS) * cell, Math.floor(k / COLUMNS) * cell];
    const touched = [];
    for (let y = 0; y < cell; y++) {
      for (let x = 0; x < cell; x++) {
        const cover = sheet.data[((top + y) * sheet.width + left + x) * 4 + 3];
        if (cover > 8) touched.push(x, y, cover);
      }
    }
    found = Int16Array.from(touched);
    glyphs.set(key, found);
    return found;
  }

  return {
    resize(width, height, ratio) {
      R = ratio;
      W = canvas.width = Math.round(width * R);
      H = canvas.height = Math.round(height * R);
      picture = pen.createImageData(W, H);
      bytes = picture.data;
      words = new Uint32Array(bytes.buffer); // one per pixel: alpha, blue, green, red
    },
    clear([r, g, b]) {
      words.fill(((255 << 24) | (byte(b) << 16) | (byte(g) << 8) | byte(r)) >>> 0);
    },
    box([r, g, b], x, y, width, height) {
      const [x0, x1] = [Math.max(0, Math.round(x * R)), Math.min(W, Math.round((x + width) * R))];
      const [y0, y1] = [Math.max(0, Math.round(y * R)), Math.min(H, Math.round((y + height) * R))];
      if (x1 <= x0) return;
      const colour = ((255 << 24) | (byte(b) << 16) | (byte(g) << 8) | byte(r)) >>> 0;
      for (let row = y0; row < y1; row++) words.fill(colour, row * W + x0, row * W + x1);
    },
    letter(char, bold, [r, g, b], x, y, size, alpha) {
      const cell = 2 * Math.round(((size / FONT) * CELL * R) / 2); // even sizes: half as many sheets
      if (cell < 4) return;
      const touched = glyph(cell, indexOf.get(char) + (bold ? chars.length : 0));
      const [left, top] = [Math.round(x * R - cell / 2), Math.round(y * R - cell * 0.7)];
      const [red, green, blue, strength] = [byte(r), byte(g), byte(b), alpha / 255];
      for (let i = 0; i < touched.length; i += 3) {
        const [px, py] = [left + touched[i], top + touched[i + 1]];
        if (px < 0 || px >= W || py < 0 || py >= H) continue;
        const at = (py * W + px) * 4;
        const part = touched[i + 2] * strength;
        bytes[at] += (red - bytes[at]) * part;
        bytes[at + 1] += (green - bytes[at + 1]) * part;
        bytes[at + 2] += (blue - bytes[at + 2]) * part;
      }
    },
    show() {
      pen.putImageData(picture, 0, 0);
    },
  };
}

/* For up to ``most`` letters out of ``text``. null if this browser cannot do it. */
export function createPainter(canvas, text, most) {
  const chars = [...new Set(text)];
  const rows = Math.ceil((chars.length * 2) / COLUMNS); // every letter in regular and in bold
  const indexOf = new Map(chars.map((c, i) => [c, i]));
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false });
  if (!gl) return flatPainter(canvas, chars, rows, indexOf);
  const program = buildProgram(gl);
  if (!program) return null;
  const data = new Float32Array(most * FLOATS);
  const uniform = (name) => gl.getUniformLocation(program, name);
  let [H, R, count] = [0, 1, 0];

  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, data.byteLength, gl.DYNAMIC_DRAW);
  let offset = 0;
  for (const [name, n] of [["place", 3], ["cell", 2], ["ink", 4]]) {
    const at = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(at);
    gl.vertexAttribPointer(at, n, gl.FLOAT, false, FLOATS * 4, offset * 4);
    offset += n;
  }
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.uniform2f(uniform("grid"), COLUMNS, rows);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  function drawAtlas() {
    const sheet = drawSheet(chars, rows, R, "#fff"); // the shader gives each letter its colour
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sheet);
    gl.generateMipmap(gl.TEXTURE_2D);
  }

  return {
    resize(width, height, ratio) {
      [H, R] = [height, ratio];
      canvas.width = Math.round(width * R);
      canvas.height = Math.round(height * R);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.uniform2f(uniform("screen"), width, height);
      gl.uniform1f(uniform("ratio"), R);
      drawAtlas();
    },
    clear([r, g, b]) {
      count = 0;
      gl.clearColor(r, g, b, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
    },
    box([r, g, b], x, y, width, height) {
      const [x0, x1] = [Math.round(x * R), Math.round((x + width) * R)];
      const [y0, y1] = [Math.round((H - y - height) * R), Math.round((H - y) * R)];
      if (x1 <= x0 || y1 <= y0) return;
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(x0, y0, x1 - x0, y1 - y0);
      gl.clearColor(r, g, b, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.disable(gl.SCISSOR_TEST);
    },
    /* x: the middle of the letter, y: its baseline */
    letter(char, bold, [r, g, b], x, y, size, alpha) {
      const k = indexOf.get(char) + (bold ? chars.length : 0);
      const side = (size / FONT) * CELL;
      const at = count * FLOATS;
      data[at] = x;
      data[at + 1] = y - side * 0.2;
      data[at + 2] = side;
      data[at + 3] = k % COLUMNS;
      data[at + 4] = Math.floor(k / COLUMNS);
      data[at + 5] = r;
      data[at + 6] = g;
      data[at + 7] = b;
      data[at + 8] = alpha;
      count += 1;
    },
    /* puts the letters on the screen, above the boxes */
    show() {
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, data, 0, count * FLOATS);
      gl.drawArrays(gl.POINTS, 0, count);
    },
  };
}
