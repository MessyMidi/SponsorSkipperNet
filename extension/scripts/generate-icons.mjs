import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const outDir = path.resolve(__dirname, "../public/icons");
fs.mkdirSync(outDir, { recursive: true });

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type, data) {
  const typeBuf = Buffer.from(type, "ascii");
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
}

function encodePng(width, height, rgba) {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (width * 4 + 1)] = 0;
    rgba.copy(raw, y * (width * 4 + 1) + 1, y * width * 4, (y + 1) * width * 4);
  }
  const idat = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([
    sig,
    makeChunk("IHDR", ihdr),
    makeChunk("IDAT", idat),
    makeChunk("IEND", Buffer.alloc(0)),
  ]);
}

function pointInTriangle(px, py, ax, ay, bx, by, cx, cy) {
  const d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by);
  const d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy);
  const d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay);
  const hasNeg = d1 < 0 || d2 < 0 || d3 < 0;
  const hasPos = d1 > 0 || d2 > 0 || d3 > 0;
  return !(hasNeg && hasPos);
}

/**
 * Signed inside-test for a flat geometric shield centered at (0.5, 0.5)
 * scaled by `s` (1.0 = outer boundary).
 */
function insideShield(u, v, s) {
  const x = Math.abs(u - 0.5) / s;
  const y = (v - 0.5) / s;

  if (y < -0.45 || y > 0.46) return false;
  const topY = -0.45 + 0.08 * Math.min(1, (x / 0.4) * (x / 0.4));
  if (y < topY) return false;

  if (y <= 0.02) {
    return x <= 0.4;
  }
  const t = (y - 0.02) / (0.46 - 0.02);
  const maxWidth = 0.4 * Math.pow(Math.max(0, 1 - t * t), 0.72);
  return x <= maxWidth;
}

/**
 * Renders a crisp flat two-tone shield + skip icon in ocean cyan (#0ea5e9) and white.
 */
function renderFlatShieldIcon(size) {
  const rgba = Buffer.alloc(size * size * 4);
  const samples = size <= 32 ? 6 : 4;

  const BRAND_R = 0x0e;
  const BRAND_G = 0xa5;
  const BRAND_B = 0xe9;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let rAcc = 0;
      let gAcc = 0;
      let bAcc = 0;
      let aAcc = 0;

      for (let sy = 0; sy < samples; sy++) {
        for (let sx = 0; sx < samples; sx++) {
          const u = (x + (sx + 0.5) / samples) / size;
          const v = (y + (sy + 0.5) / samples) / size;

          if (!insideShield(u, v, 1.0)) continue;

          const useDoubleRing = size >= 32;
          const inWhiteGap = useDoubleRing && insideShield(u, v, 0.87);
          const inInnerShield = useDoubleRing ? insideShield(u, v, 0.78) : true;

          let isWhite = inWhiteGap && !inInnerShield;

          if (inInnerShield) {
            const inTri = useDoubleRing
              ? pointInTriangle(u, v, 0.34, 0.29, 0.34, 0.67, 0.63, 0.48)
              : pointInTriangle(u, v, 0.28, 0.25, 0.28, 0.71, 0.63, 0.48);
            const inBar = useDoubleRing
              ? u >= 0.63 && u <= 0.7 && v >= 0.3 && v <= 0.66
              : u >= 0.64 && u <= 0.75 && v >= 0.26 && v <= 0.7;
            if (inTri || inBar) {
              isWhite = true;
            }
          }

          if (isWhite) {
            rAcc += 255;
            gAcc += 255;
            bAcc += 255;
          } else {
            rAcc += BRAND_R;
            gAcc += BRAND_G;
            bAcc += BRAND_B;
          }
          aAcc += 255;
        }
      }

      const n = samples * samples;
      const idx = (y * size + x) * 4;
      if (aAcc > 0) {
        const covered = aAcc / 255;
        rgba[idx] = Math.round(rAcc / covered);
        rgba[idx + 1] = Math.round(gAcc / covered);
        rgba[idx + 2] = Math.round(bAcc / covered);
        rgba[idx + 3] = Math.round(aAcc / n);
      }
    }
  }

  return encodePng(size, size, rgba);
}

for (const size of [16, 32, 48, 128]) {
  const buf = renderFlatShieldIcon(size);
  fs.writeFileSync(path.join(outDir, `icon${size}.png`), buf);
  console.log(`Generated flat shield icon${size}.png (${buf.length} bytes)`);
}
