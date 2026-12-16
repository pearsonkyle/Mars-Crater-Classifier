// Minimal TIFF reader for single-band images: uncompressed, strips or tiles, 8/16/32-bit unsigned or
// signed integers and 32/64-bit floats, either byte order (GeoTIFF exports of CTX or HiRISE crops).
// Returns {width, height, data: Float64Array, pixel_m: from ModelPixelScale when present}.

const TYPES = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8 };

export function readTiff(buffer) {
  const v = new DataView(buffer);
  const bo = String.fromCharCode(v.getUint8(0), v.getUint8(1));
  if (bo !== "II" && bo !== "MM") throw new Error("not a TIFF file");
  const le = bo === "II";
  if (v.getUint16(2, le) !== 42) throw new Error("BigTIFF and other variants are not supported");
  const ifd = v.getUint32(4, le);
  const n = v.getUint16(ifd, le);
  const tags = {};
  for (let i = 0; i < n; i++) {
    const e = ifd + 2 + i * 12;
    const tag = v.getUint16(e, le), type = v.getUint16(e + 2, le), count = v.getUint32(e + 4, le);
    const size = TYPES[type] || 1;
    const at = size * count > 4 ? v.getUint32(e + 8, le) : e + 8;
    const vals = [];
    for (let k = 0; k < count && k < 1 << 20; k++) {
      const o = at + k * size;
      vals.push(type === 3 || type === 8 ? (type === 3 ? v.getUint16(o, le) : v.getInt16(o, le))
        : type === 4 || type === 9 ? (type === 4 ? v.getUint32(o, le) : v.getInt32(o, le))
        : type === 11 ? v.getFloat32(o, le) : type === 12 ? v.getFloat64(o, le)
        : type === 5 ? v.getUint32(o, le) / v.getUint32(o + 4, le) : v.getUint8(o));
    }
    tags[tag] = vals;
  }
  const width = tags[256]?.[0], height = tags[257]?.[0];
  const bits = tags[258]?.[0] ?? 1, comp = tags[259]?.[0] ?? 1, spp = tags[277]?.[0] ?? 1;
  const fmt = tags[339]?.[0] ?? 1, planar = tags[284]?.[0] ?? 1;
  if (!width || !height) throw new Error("TIFF without image size");
  if (comp !== 1) throw new Error("compressed TIFF: export it uncompressed, or as PNG");
  if (spp !== 1 && planar !== 1) throw new Error("planar multi-band TIFF is not supported");
  const bytes = bits / 8;
  const read = (o) => (fmt === 3 ? (bits === 32 ? v.getFloat32(o, le) : v.getFloat64(o, le))
    : fmt === 2 ? (bits === 8 ? v.getInt8(o) : bits === 16 ? v.getInt16(o, le) : v.getInt32(o, le))
    : bits === 8 ? v.getUint8(o) : bits === 16 ? v.getUint16(o, le) : v.getUint32(o, le));
  if (![8, 16, 32, 64].includes(bits)) throw new Error(`${bits}-bit TIFF is not supported`);
  const data = new Float64Array(width * height);
  const px = spp * bytes;
  if (tags[324]) {
    const tw = tags[322][0], tl = tags[323][0], offs = tags[324], across = Math.ceil(width / tw);
    offs.forEach((off, t) => {
      const ty = Math.floor(t / across) * tl, tx = (t % across) * tw;
      for (let y = 0; y < tl && ty + y < height; y++)
        for (let x = 0; x < tw && tx + x < width; x++) data[(ty + y) * width + tx + x] = read(off + (y * tw + x) * px);
    });
  } else {
    const rps = tags[278]?.[0] ?? height, offs = tags[273];
    offs.forEach((off, s) => {
      for (let y = 0; y < rps && s * rps + y < height; y++)
        for (let x = 0; x < width; x++) data[(s * rps + y) * width + x] = read(off + (y * width + x) * px);
    });
  }
  const scale = tags[33550];
  return { width, height, data, pixel_m: scale ? scale[0] : null };
}
