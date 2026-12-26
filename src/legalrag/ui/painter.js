/* Draws boxes and letters with the graphics card. One letter at a time on a 2D canvas took 30 ms
   for the 4,000 letters of a page; here they go in one call. */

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

/* For up to ``most`` letters out of ``text``. null if this browser cannot do it. */
export function createPainter(canvas, text, most) {
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false });
  const program = gl && buildProgram(gl);
  if (!program) return null;
  const chars = [...new Set(text)];
  const rows = Math.ceil((chars.length * 2) / COLUMNS); // every letter in regular and in bold
  const indexOf = new Map(chars.map((c, i) => [c, i]));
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
    const cell = Math.round(CELL * R);
    const sheet = Object.assign(document.createElement("canvas"), { width: cell * COLUMNS, height: cell * rows });
    const pen = sheet.getContext("2d");
    pen.textAlign = "center";
    pen.fillStyle = "#fff";
    [400, 700].forEach((weight, w) => {
      pen.font = `${weight} ${FONT * R}px "Courier New", Courier, monospace`;
      chars.forEach((c, i) => {
        const k = i + w * chars.length;
        pen.fillText(c, ((k % COLUMNS) + 0.5) * cell, (Math.floor(k / COLUMNS) + 0.7) * cell);
      });
    });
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
