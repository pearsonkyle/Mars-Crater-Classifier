// Classic worker: decodes a JPEG 2000 file (HiRISE RDR or ortho .JP2) with OpenJPEG (WASM), dropping
// `reduce` resolution levels (each halves the size). Posts {width, height, bits, pixels: Float64Array}.
/* global importScripts, OpenJPEGWASM */
importScripts("../../vendor/openjpeg/openjpegwasm_decode.js");

self.onmessage = async (ev) => {
  const { buffer, reduce, maxPixels } = ev.data;
  try {
    const mod = await OpenJPEGWASM({ locateFile: (p) => (p.endsWith(".wasm") ? "../../vendor/openjpeg/openjpegwasm_decode.wasm" : p) });
    const dec = new mod.J2KDecoder();
    const data = new Uint8Array(buffer);
    dec.getEncodedBuffer(data.length).set(data);
    dec.readHeader();
    const full = dec.getFrameInfo();
    let r = reduce;
    const levels = dec.getNumDecompositions();
    if (r === null) {
      r = 0;
      while (r < levels && Math.ceil(full.width / 2 ** r) * Math.ceil(full.height / 2 ** r) > maxPixels) r++;
    }
    r = Math.min(r, levels);
    dec.decodeSubResolution(r, 0);
    const info = dec.getFrameInfo();
    if (info.componentCount !== 1) throw new Error(`expected one band, found ${info.componentCount}`);
    const s = 2 ** r, width = Math.ceil(info.width / s), height = Math.ceil(info.height / s);
    const raw = dec.getDecodedBuffer();
    const n = width * height, px = new Float64Array(n);
    if (info.bitsPerSample > 8) {
      const v = new Uint16Array(raw.buffer, raw.byteOffset, n);
      for (let i = 0; i < n; i++) px[i] = v[i];
    } else for (let i = 0; i < n; i++) px[i] = raw[i];
    dec.delete();
    self.postMessage({ width, height, reduce: r, fullWidth: full.width, fullHeight: full.height, bits: info.bitsPerSample, pixels: px }, [px.buffer]);
  } catch (e) {
    self.postMessage({ error: String(e?.message || e) });
  }
};
