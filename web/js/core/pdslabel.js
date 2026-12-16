// What the detector needs from PDS3 labels (HiRISE RDR and ortho labels, CTX map-projected labels):
// pixel scale, the sun, and the DN to I/F scaling. Same rules as scripts/hirise_dtm_check.py.

/** First value of `key` in a PDS3 label (units and quotes removed), or null. */
export function labelValue(text, key) {
  const m = new RegExp(`^\\s*${key}\\s*=\\s*([^\\s<]+)`, "m").exec(text);
  return m ? m[1].replace(/^"|"$/g, "") : null;
}

const num = (text, key) => {
  const v = labelValue(text, key);
  return v === null ? null : Number(v);
};

/**
 * Fields of one or more labels: {pixel_m, incidence, azimuth, scaling, offset, product}. The sun
 * azimuth is converted to ours (toward the sun, clockwise from north) with
 * (SUB_SOLAR_AZIMUTH - NORTH_AZIMUTH) mod 360, valid for map-projected, north-up products.
 * Later labels fill only what earlier ones lack, except the pixel scale, which comes from the first
 * label that has one (give the image's own label first).
 */
export function readLabels(texts) {
  const out = { pixel_m: null, incidence: null, azimuth: null, scaling: null, offset: null, product: null };
  for (const t of texts) {
    out.pixel_m ??= num(t, "MAP_SCALE");
    out.incidence ??= num(t, "INCIDENCE_ANGLE");
    const sub = num(t, "SUB_SOLAR_AZIMUTH"), north = num(t, "NORTH_AZIMUTH");
    if (out.azimuth === null && sub !== null && north !== null) out.azimuth = (((sub - north) % 360) + 360) % 360;
    if (out.scaling === null && num(t, "SCALING_FACTOR") !== null) {
      out.scaling = num(t, "SCALING_FACTOR");
      out.offset = num(t, "OFFSET") ?? 0;
    }
    out.product ??= labelValue(t, "PRODUCT_ID");
  }
  return out;
}
