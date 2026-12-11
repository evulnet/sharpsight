// Deinterlacing and the measurements inverse telecine decides by, on Metal: ss-cuda's
// kernels/deint.cu, ported. See deint.cu for how it works; this follows it line for line, so a
// change there belongs here too.
//
// The trained networks' weights (ss-cuda's kernels/deint_nn.h and deint_nnt.h) are put just
// ahead of this when the library's compiled (metal.rs), with `__constant__` defined as Metal's
// `constant`, so they're the very ones the CUDA kernels are built with.
#undef __constant__


// One plane of three successive frames (all at the same pitch), and the output. As deint.cu's
// `Field`, field for field.
struct Field {
    device const uchar* prev;
    device const uchar* cur;
    device const uchar* next;
    device uchar* out;
    int pitch;   // bytes a row
    int width;   // samples a row
    int height;  // rows
    int bytes;   // 1 or 2 a sample
    int parity;  // the rows kept from `cur`: 0 the top field's (even rows), 1 the bottom's
    int first;   // this output is `cur`'s earlier field in time
    int maxv;    // 255 or 65535
    int step;    // samples between neighbours of a channel in a row (1 or 2); 0: straight up and down only
    // Motion compensation: (dx, dy, cost, 0) ints for each 16x16 block, rows `vstride` long.
    device int* vectors;
    int vstride;
    int learned;  // 0: along edges; 1, 2: the trained interpolator; 3: the temporal network (with motion)
};

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static inline float at(device const uchar* base, int pitch, int bytes, int x, int y) {
    device const uchar* row = base + (long)y * pitch;
    return bytes == 1 ? float(row[x]) : float(((device const ushort*)row)[x]);
}

// A row's sample at `x2` half samples, half way between by H.264's six taps.
static inline float half_at(device const uchar* base, int pitch, int bytes, int w, int x2, int y) {
    int x = x2 >> 1;
    if (!(x2 & 1)) return at(base, pitch, bytes, clampi(x, 0, w - 1), y);
    float s = 20.0f * (at(base, pitch, bytes, clampi(x, 0, w - 1), y) + at(base, pitch, bytes, clampi(x + 1, 0, w - 1), y)) -
              5.0f * (at(base, pitch, bytes, clampi(x - 1, 0, w - 1), y) + at(base, pitch, bytes, clampi(x + 2, 0, w - 1), y)) +
              (at(base, pitch, bytes, clampi(x - 2, 0, w - 1), y) + at(base, pitch, bytes, clampi(x + 3, 0, w - 1), y));
    return s * (1.0f / 32.0f);
}

// The nearest row to `y` of `y`'s parity inside the picture.
static inline int keep_in(int y, int h) {
    while (y < 0) y += 2;
    while (y >= h) y -= 2;
    return y;
}

// A row's sample `k2` half steps (of `step` samples) right of `x` (linear between whole
// steps), kept to `x`'s channel inside the row.
static inline float slope_at(device const uchar* base, int p, int b, int w, int step, int x, int k2, int y) {
    int lo = x & (step - 1), hi = w - step + lo;  // step's 1 or 2
    int xa = x + (k2 >> 1) * step;  // >> floors: -1 >> 1 is -1
    float a = at(base, p, b, clampi(xa, lo, hi), y);
    if (!(k2 & 1)) return a;
    return (a + at(base, p, b, clampi(xa + step, lo, hi), y)) * 0.5f;
}

#define EDGE_SLOPES 16
#define EDGE_RUN 3

// How well the rows above and below the missing sample at (x, y) match along slope `k2`.
// Lower is better.
static inline float edge_cost(constant Field& f, int x, int ym3, int ym1, int yp1, int yp3, int k2) {
    int p = f.pitch, b = f.bytes, w = f.width, s = f.step;
    float c = 0.0f;
#pragma unroll
    for (int j = -EDGE_RUN; j <= EDGE_RUN; j++) {
        int xj = x + j * s;
        c += fabs(slope_at(f.cur, p, b, w, s, xj, k2, ym1) - slope_at(f.cur, p, b, w, s, xj, -k2, yp1));
    }
    float up = fabs(slope_at(f.cur, p, b, w, s, x, 3 * k2, ym3) - slope_at(f.cur, p, b, w, s, x, k2, ym1));
    float down = fabs(slope_at(f.cur, p, b, w, s, x, -3 * k2, yp3) - slope_at(f.cur, p, b, w, s, x, -k2, yp1));
    return c + 2.0f * (up + down);
}

struct Edge {
    float v;       // the sample filled in along it, eased from vertical by `sure`
    float lo, hi;  // the two samples it's between
    float sure;    // 0 to 1
};

// The missing sample at (x, y) filled in along an edge through it, where there's one clearly
// better matched than straight up and down; else false.
static bool along_edge(constant Field& f, int x, int ym3, int ym1, int yp1, int yp3, thread Edge& out) {
    float unit = f.maxv * (1.0f / 255.0f);
    float flat = edge_cost(f, x, ym3, ym1, yp1, yp3, 0);
    if (flat < 24.0f * unit) return false;
    float best = 1e30f, best_other = 1e30f;
    int k_best = 0;
    float side_best[2] = {1e30f, 1e30f};
    int side_k[2] = {0, 0};
    for (int k2 = 2; k2 <= EDGE_SLOPES; k2 += 2) {
        float bias = 0.75f * unit * k2;
        float r = edge_cost(f, x, ym3, ym1, yp1, yp3, k2) + bias;
        float l = edge_cost(f, x, ym3, ym1, yp1, yp3, -k2) + bias;
        if (r < side_best[0]) { side_best[0] = r; side_k[0] = k2; }
        if (l < side_best[1]) { side_best[1] = l; side_k[1] = -k2; }
    }
#pragma unroll
    for (int sd = 0; sd < 2; sd++) {
        int k0 = side_k[sd], dir = sd ? -1 : 1;
#pragma unroll
        for (int d = -1; d <= 1; d += 2) {
            int k2 = k0 + d;
            if (k2 * dir < 1 || k2 * dir > EDGE_SLOPES) continue;
            float c = edge_cost(f, x, ym3, ym1, yp1, yp3, k2) + 0.75f * unit * (k2 * dir);
            if (c < side_best[sd]) { side_best[sd] = c; side_k[sd] = k2; }
        }
    }
    int side = side_best[1] < side_best[0];
    best = side_best[side];
    best_other = side_best[!side];
    k_best = side_k[side];
    if (best > 0.6f * flat || best > 0.7f * best_other) return false;
    int p = f.pitch, b = f.bytes, w = f.width, s = f.step;
    float c = slope_at(f.cur, p, b, w, s, x, k_best, ym1), e = slope_at(f.cur, p, b, w, s, x, -k_best, yp1);
    float cm3 = slope_at(f.cur, p, b, w, s, x, 3 * k_best, ym3), cp3 = slope_at(f.cur, p, b, w, s, x, -3 * k_best, yp3);
    float v = (5077.0f * (c + e) - 981.0f * (cm3 + cp3)) * (1.0f / 8192.0f);
    float vert = (5077.0f * (at(f.cur, p, b, x, ym1) + at(f.cur, p, b, x, yp1)) -
                  981.0f * (at(f.cur, p, b, x, ym3) + at(f.cur, p, b, x, yp3))) * (1.0f / 8192.0f);
    float t = fmin(1.0f, (0.6f * flat - best) / (0.3f * flat));
    v = fmin(fmax(v, fmin(c, e)), fmax(c, e));
    float a = at(f.cur, p, b, x, ym1), z = at(f.cur, p, b, x, yp1);
    float slack = 2.0f * unit;
    v = fmin(fmax(v, fmin(a, z) - slack), fmax(a, z) + slack);
    c = fmin(fmax(c, fmin(a, z) - slack), fmax(a, z) + slack);
    e = fmin(fmax(e, fmin(a, z) - slack), fmax(a, z) + slack);
    out.v = vert + (v - vert) * t;
    out.lo = fmin(c, e);
    out.hi = fmax(c, e);
    out.sure = t;
    return true;
}

// The trained interpolator: the missing sample at (x, y) from a window of the field's rows
// around it, NN_ROWS high and NN_COLS across, taken to its own mean and contrast first.
static float learned(constant Field& f, int x, int y) {
    int h = f.height, p = f.pitch, b = f.bytes, w = f.width, s = f.step ? f.step : 1;
    int lo = x & (s - 1), hi = w - s + lo;
    float unit = 255.0f / f.maxv;
    int rows[NN_ROWS];
#pragma unroll
    for (int r = 0; r < NN_ROWS; r++) rows[r] = keep_in(y + 2 * r - NN_ROWS + 1, h);
    float sum = 0.0f, sq = 0.0f;
#pragma unroll
    for (int r = 0; r < NN_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < NN_COLS; c++) {
            float v = at(f.cur, p, b, clampi(x + (c - NN_COLS / 2) * s, lo, hi), rows[r]) * unit;
            sum += v;
            sq += v * v;
        }
    }
    const float n = NN_ROWS * NN_COLS;
    float mean = sum / n;
    float sd = sqrt(fmax(sq / n - mean * mean, 0.0f) + 1.0f), inv = 1.0f / sd;
#if NN_KIND_MOE
    float hid[NN_HIDDEN], pred[NN_EXPERTS];
#pragma unroll
    for (int j = 0; j < NN_HIDDEN; j++) hid[j] = nn_g1_bias[j];
#pragma unroll
    for (int k = 0; k < NN_EXPERTS; k++) pred[k] = nn_pred_bias[k];
#pragma nounroll
    for (int r = 0; r < NN_ROWS; r++) {
        int yr = keep_in(y + 2 * r - NN_ROWS + 1, h);
#pragma nounroll
        for (int c = 0; c < NN_COLS; c++) {
            float z = (at(f.cur, p, b, clampi(x + (c - NN_COLS / 2) * s, lo, hi), yr) * unit - mean) * inv;
            int i = r * NN_COLS + c;
#pragma unroll
            for (int j = 0; j < NN_HIDDEN; j++) hid[j] += z * nn_g1_weight[i * NN_HIDDEN + j];
#pragma unroll
            for (int k = 0; k < NN_EXPERTS; k++) pred[k] += z * nn_pred_weight[i * NN_EXPERTS + k];
        }
    }
    float gate[NN_EXPERTS], top = -1e30f;
#pragma unroll
    for (int k = 0; k < NN_EXPERTS; k++) {
        float g = nn_g2_bias[k];
#pragma unroll
        for (int j = 0; j < NN_HIDDEN; j++) g += fmax(hid[j], 0.0f) * nn_g2_weight[j * NN_EXPERTS + k];
        gate[k] = g;
        top = fmax(top, g);
    }
    float num = 0.0f, den = 0.0f;
#pragma unroll
    for (int k = 0; k < NN_EXPERTS; k++) {
        float e = exp(gate[k] - top);
        num += e * pred[k];
        den += e;
    }
    float o = num / den;
#else
    float h1[NN_HIDDEN];
#pragma unroll
    for (int j = 0; j < NN_HIDDEN; j++) h1[j] = nn_l1_bias[j];
#pragma unroll
    for (int r = 0; r < NN_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < NN_COLS; c++) {
            float z = (at(f.cur, p, b, clampi(x + (c - NN_COLS / 2) * s, lo, hi), rows[r]) * unit - mean) * inv;
            int i = r * NN_COLS + c;
#pragma unroll
            for (int j = 0; j < NN_HIDDEN; j++) h1[j] += z * nn_l1_weight[i * NN_HIDDEN + j];
        }
    }
    float o = nn_l3_bias[0];
#pragma unroll
    for (int k = 0; k < NN_HIDDEN; k++) {
        float g = nn_l2_bias[k];
#pragma unroll
        for (int j = 0; j < NN_HIDDEN; j++) g += fmax(h1[j], 0.0f) * nn_l2_weight[j * NN_HIDDEN + k];
        o += fmax(g, 0.0f) * nn_l3_weight[k];
    }
#endif
    return (mean + sd * o) / unit;
}

// The temporal network: the missing sample at (x, y) from the field's own rows around it and
// from the fields either side in time, moved along the block's motion and unmoved.
static float learned_t(constant Field& f, int x, int y, device const uchar* prev2, device const uchar* next2, int dx, int dy) {
    int h = f.height, p = f.pitch, b = f.bytes, w = f.width;
    float unit = 255.0f / f.maxv;
    float sum = 0.0f, sq = 0.0f;
#pragma unroll
    for (int r = 0; r < NNT_SROWS; r++) {
        int yr = keep_in(y + 2 * r - NNT_SROWS + 1, h);
#pragma unroll
        for (int c = 0; c < NNT_SCOLS; c++) {
            float v = at(f.cur, p, b, clampi(x + c - NNT_SCOLS / 2, 0, w - 1), yr) * unit;
            sum += v;
            sq += v * v;
        }
    }
    const float n = NNT_SROWS * NNT_SCOLS;
    float mean = sum / n;
    float sd = sqrt(fmax(sq / n - mean * mean, 0.0f) + 1.0f), inv = 1.0f / sd;
    float hid[NNT_HIDDEN], pred[NNT_EXPERTS];
#pragma unroll
    for (int j = 0; j < NNT_HIDDEN; j++) hid[j] = nnt_g1_bias[j];
#pragma unroll
    for (int k = 0; k < NNT_EXPERTS; k++) pred[k] = nnt_pred_bias[k];
#define FEED(i, raw)                                                                           \
    {                                                                                          \
        float z = ((raw) * unit - mean) * inv;                                                 \
        _Pragma("unroll") for (int j = 0; j < NNT_HIDDEN; j++) hid[j] += z * nnt_g1_weight[(i) * NNT_HIDDEN + j]; \
        _Pragma("unroll") for (int k = 0; k < NNT_EXPERTS; k++) pred[k] += z * nnt_pred_weight[(i) * NNT_EXPERTS + k]; \
    }
#pragma nounroll
    for (int r = 0; r < NNT_SROWS; r++) {
        int yr = keep_in(y + 2 * r - NNT_SROWS + 1, h);
#pragma nounroll
        for (int c = 0; c < NNT_SCOLS; c++)
            FEED(r * NNT_SCOLS + c, at(f.cur, p, b, clampi(x + c - NNT_SCOLS / 2, 0, w - 1), yr));
    }
    const int t0 = NNT_SROWS * NNT_SCOLS, t1 = t0 + NNT_TROWS * NNT_TCOLS, z0 = t1 + NNT_TROWS * NNT_TCOLS,
              z1 = z0 + NNT_ZROWS * NNT_ZCOLS;
#pragma nounroll
    for (int r = 0; r < NNT_TROWS; r++) {
        int rp = keep_in(y - dy + 2 * (r - NNT_TROWS / 2), h), rn = keep_in(y + dy + 2 * (r - NNT_TROWS / 2), h);
#pragma nounroll
        for (int c = 0; c < NNT_TCOLS; c++) {
            int k2 = 2 * (c - NNT_TCOLS / 2);
            FEED(t0 + r * NNT_TCOLS + c, half_at(prev2, p, b, w, 2 * x - dx + k2, rp));
            FEED(t1 + r * NNT_TCOLS + c, half_at(next2, p, b, w, 2 * x + dx + k2, rn));
        }
    }
#pragma nounroll
    for (int r = 0; r < NNT_ZROWS; r++) {
        int yr = keep_in(y + 2 * (r - NNT_ZROWS / 2), h);
#pragma nounroll
        for (int c = 0; c < NNT_ZCOLS; c++) {
            int xc = clampi(x + c - NNT_ZCOLS / 2, 0, w - 1);
            FEED(z0 + r * NNT_ZCOLS + c, at(prev2, p, b, xc, yr));
            FEED(z1 + r * NNT_ZCOLS + c, at(next2, p, b, xc, yr));
        }
    }
    const int q0 = z1 + NNT_ZROWS * NNT_ZCOLS, q1 = q0 + NNT_QROWS * NNT_QCOLS;
#pragma nounroll
    for (int r = 0; r < NNT_QROWS; r++) {
        int rp = keep_in(y - 2 * dy + 2 * r - 1, h), rn = keep_in(y + 2 * dy + 2 * r - 1, h);
#pragma nounroll
        for (int c = 0; c < NNT_QCOLS; c++) {
            int k = c - NNT_QCOLS / 2;
            FEED(q0 + r * NNT_QCOLS + c, at(f.prev, p, b, clampi(x - dx + k, 0, w - 1), rp));
            FEED(q1 + r * NNT_QCOLS + c, at(f.next, p, b, clampi(x + dx + k, 0, w - 1), rn));
        }
    }
#undef FEED
    float gate[NNT_EXPERTS], top = -1e30f;
#pragma unroll
    for (int k = 0; k < NNT_EXPERTS; k++) {
        float g = nnt_g2_bias[k];
#pragma unroll
        for (int j = 0; j < NNT_HIDDEN; j++) g += fmax(hid[j], 0.0f) * nnt_g2_weight[j * NNT_EXPERTS + k];
        gate[k] = g;
        top = fmax(top, g);
    }
    float num = 0.0f, den = 0.0f;
#pragma unroll
    for (int k = 0; k < NNT_EXPERTS; k++) {
        float e = exp(gate[k] - top);
        num += e * pred[k];
        den += e;
    }
    return (mean + sd * (num / den)) / unit;
}

// A thread to a column of a pair of rows (dispatched half the height): the kept row's sample
// copied, the missing row's filled in.
//
// Unlike deint.cu, the networks' loops over their inputs aren't unrolled (only those over
// their hidden units and experts): unrolled, Metal's compiler makes a field 13 times slower
// (on an M4 Pro, 19 ms against 1.5 for `learned` at 720x480, all moving), and unrolled by 2
// or 4, a little to much slower.
kernel void bwdif(constant Field& f [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, pair = gid.y;
    if (x >= f.width) return;
    int kept = 2 * pair + f.parity, y = 2 * pair + 1 - f.parity;
    if (kept < f.height) {
        device uchar* krow = f.out + (long)kept * f.pitch;
        device const uchar* crow = f.cur + (long)kept * f.pitch;
        if (f.bytes == 1) krow[x] = crow[x];
        else ((device ushort*)krow)[x] = ((device const ushort*)crow)[x];
    }
    if (y >= f.height) return;
    device uchar* orow = f.out + (long)y * f.pitch;
    float v;
    {
        int h = f.height, p = f.pitch, b = f.bytes, w = f.width;
        int dx = 0, dy = 0;
        if (f.vectors) {
            device const int* mv = f.vectors + 4 * ((y >> 4) * f.vstride + (x >> 4));
            dx = mv[0];
            dy = mv[1];
        }
        int x1p = 2 * x - dx, x1n = 2 * x + dx;
        int x2p = clampi(x - dx, 0, w - 1), x2n = clampi(x + dx, 0, w - 1);
        device const uchar* prev2 = f.first ? f.prev : f.cur;
        device const uchar* next2 = f.first ? f.cur : f.next;
        int ym1 = keep_in(y - 1, h), yp1 = keep_in(y + 1, h);
        int ym3 = keep_in(y - 3, h), yp3 = keep_in(y + 3, h);
        int y1p = keep_in(y - dy, h), y1n = keep_in(y + dy, h);
        int y1pm2 = keep_in(y - dy - 2, h), y1pp2 = keep_in(y - dy + 2, h);
        int y1nm2 = keep_in(y + dy - 2, h), y1np2 = keep_in(y + dy + 2, h);
        int y1pm4 = keep_in(y - dy - 4, h), y1pp4 = keep_in(y - dy + 4, h);
        int y1nm4 = keep_in(y + dy - 4, h), y1np4 = keep_in(y + dy + 4, h);
        int y2pm1 = keep_in(y - 2 * dy - 1, h), y2pp1 = keep_in(y - 2 * dy + 1, h);
        int y2nm1 = keep_in(y + 2 * dy - 1, h), y2np1 = keep_in(y + 2 * dy + 1, h);
        float c = at(f.cur, p, b, x, ym1), e = at(f.cur, p, b, x, yp1);
        float p0 = half_at(prev2, p, b, w, x1p, y1p), n0 = half_at(next2, p, b, w, x1n, y1n);
        float d = (p0 + n0) * 0.5f;
        float td0 = fabs(p0 - n0);
        float td1 = (fabs(at(f.prev, p, b, x2p, y2pm1) - c) + fabs(at(f.prev, p, b, x2p, y2pp1) - e)) * 0.5f;
        float td2 = (fabs(at(f.next, p, b, x2n, y2nm1) - c) + fabs(at(f.next, p, b, x2n, y2np1) - e)) * 0.5f;
        float diff = fmax(td0 * 0.5f, fmax(td1, td2));
        if (diff == 0.0f) {
            v = d;
        } else if (f.learned == 3 && f.vectors) {
            v = learned_t(f, x, y, prev2, next2, dx, dy);
        } else {
            float pm2 = half_at(prev2, p, b, w, x1p, y1pm2), nm2 = half_at(next2, p, b, w, x1n, y1nm2);
            float pp2 = half_at(prev2, p, b, w, x1p, y1pp2), np2 = half_at(next2, p, b, w, x1n, y1np2);
            float bb = (pm2 + nm2) * 0.5f, ff = (pp2 + np2) * 0.5f;
            float mx = fmax(fmax(d - e, d - c), fmin(bb - c, ff - e));
            float mn = fmin(fmin(d - e, d - c), fmax(bb - c, ff - e));
            diff = fmax(fmax(diff, mn), -mx);
            float cm3 = at(f.cur, p, b, x, ym3), cp3 = at(f.cur, p, b, x, yp3);
            float interp;
            Edge edge;
            bool on_edge;
            if (f.learned) {
                edge.v = edge.lo = edge.hi = learned(f, x, y);
                edge.sure = f.learned == 2;
                on_edge = true;
            } else {
                on_edge = f.step && along_edge(f, x, ym3, ym1, yp1, yp3, edge);
            }
            if (on_edge) {
                interp = edge.v;
            } else if (fabs(c - e) > td0) {
                float hf = 5570.0f * (p0 + n0) - 3801.0f * (pm2 + nm2 + pp2 + np2) +
                           1016.0f * (half_at(prev2, p, b, w, x1p, y1pm4) + half_at(next2, p, b, w, x1n, y1nm4) +
                                      half_at(prev2, p, b, w, x1p, y1pp4) + half_at(next2, p, b, w, x1n, y1np4));
                interp = (hf * 0.25f + 4309.0f * (c + e) - 213.0f * (cm3 + cp3)) * (1.0f / 8192.0f);
            } else {
                interp = (5077.0f * (c + e) - 981.0f * (cm3 + cp3)) * (1.0f / 8192.0f);
            }
            v = fmin(fmax(interp, d - diff), d + diff);
            if (on_edge && (dx || dy)) {
                float tol = 4.0f * f.maxv * (1.0f / 255.0f);
                if (v < edge.lo - tol || v > edge.hi + tol) v += (edge.v - v) * edge.sure;
            }
        }
    }
    v = fmin(fmax(v + 0.5f, 0.0f), (float)f.maxv);
    if (f.bytes == 1) orow[x] = (uchar)v;
    else ((device ushort*)orow)[x] = (ushort)v;
}

// The temporal network on the GPU's 8x8 matrices, for `bwdif_t`. The network's first layer is
// the same 182 inputs into 48 sums a pixel (the gate's 32 hidden units, then the 16 experts'
// predictions), so 16 pixels' inputs make a 16 x 184 matrix (the inputs padded to 8s) and the
// layer is its product with a 184 x 48 one. The gate's second layer and the softmax stay a
// thread's own, as in `learned_t`, which this must match (bwdif_t_matches_bwdif tests it).
#define NNT_K 184
#define NNT_O (NNT_HIDDEN + NNT_EXPERTS)
// SIMD groups a threadgroup, each 16 samples of a row (1, 2 or 4 made no difference).
#ifndef NNT_GROUPS
#define NNT_GROUPS 2
#endif

// The first layer's weights as a 184 x 48 matrix of half floats (rows past the inputs zero),
// and its biases as 8 rows of 48 floats (each row the same: the sums start from them). Run
// once, NNT_K * NNT_O threads.
struct NntPack {
    device half* w;
    device float* bias;
};

kernel void nnt_pack(constant NntPack& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= NNT_K * NNT_O) return;
    int row = i / NNT_O, col = i % NNT_O;
    float w = 0.0f;
    if (row < NNT_INPUTS)
        w = col < NNT_HIDDEN ? nnt_g1_weight[row * NNT_HIDDEN + col] : nnt_pred_weight[row * NNT_EXPERTS + col - NNT_HIDDEN];
    p.w[i] = half(w);
    if (i < 8 * NNT_O) p.bias[i] = col < NNT_HIDDEN ? nnt_g1_bias[col] : nnt_pred_bias[col - NNT_HIDDEN];
}

// A SIMD group's 16 samples are one 16x16 block's, so they share a motion vector, and their
// inputs come from a few short rows (`learned_t`'s windows, 15 samples wider): these, raw, in
// threadgroup memory, read once. Pixel `px`'s input `i` is at `nnt_offset(i) + px`.
#define NNT_SW (16 + NNT_SCOLS - 1)
#define NNT_TW (16 + NNT_TCOLS - 1)
#define NNT_ZW (16 + NNT_ZCOLS - 1)
#define NNT_QW (16 + NNT_QCOLS - 1)
#define NNT_T0 (NNT_SROWS * NNT_SW)
#define NNT_Z0 (NNT_T0 + 2 * NNT_TROWS * NNT_TW)
#define NNT_Q0 (NNT_Z0 + 2 * NNT_ZROWS * NNT_ZW)
#define NNT_STRIP (NNT_Q0 + 2 * NNT_QROWS * NNT_QW)

// Where input `i`'s row starts (in `learned_t`'s order: the field's own window, then the
// fields either side moved along the motion, unmoved, and the frames either side moved twice
// as far; each earlier one first).
static inline int nnt_offset(int i) {
    const int S = NNT_SROWS * NNT_SCOLS, T = NNT_TROWS * NNT_TCOLS, Z = NNT_ZROWS * NNT_ZCOLS, Q = NNT_QROWS * NNT_QCOLS;
    if (i < S) return (i / NNT_SCOLS) * NNT_SW + i % NNT_SCOLS;
    i -= S;
    if (i < 2 * T) return NNT_T0 + (i / T) * NNT_TROWS * NNT_TW + (i % T / NNT_TCOLS) * NNT_TW + i % NNT_TCOLS;
    i -= 2 * T;
    if (i < 2 * Z) return NNT_Z0 + (i / Z) * NNT_ZROWS * NNT_ZW + (i % Z / NNT_ZCOLS) * NNT_ZW + i % NNT_ZCOLS;
    i -= 2 * Z;
    if (i < 2 * Q) return NNT_Q0 + (i / Q) * NNT_QROWS * NNT_QW + (i % Q / NNT_QCOLS) * NNT_QW + i % NNT_QCOLS;
    return 0;  // the padding (its weights are zero)
}

// The rows for the 16 samples from `x0` on row `y`, moved by (dx, dy), into `strip`, the
// SIMD group's 32 lanes sharing the reads.
static void nnt_strip(constant Field& f, int x0, int y, int dx, int dy, device const uchar* prev2,
                      device const uchar* next2, threadgroup float* strip, int lane) {
    int h = f.height, p = f.pitch, b = f.bytes, w = f.width;
    for (int k = lane; k < NNT_T0; k += 32) {
        int r = k / NNT_SW, j = k % NNT_SW;
        strip[k] = at(f.cur, p, b, clampi(x0 - NNT_SCOLS / 2 + j, 0, w - 1), keep_in(y + 2 * r - NNT_SROWS + 1, h));
    }
    for (int k = lane; k < NNT_Z0 - NNT_T0; k += 32) {
        bool later = k >= NNT_TROWS * NNT_TW;
        int kk = later ? k - NNT_TROWS * NNT_TW : k, r = kk / NNT_TW, j = kk % NNT_TW;
        int sx = later ? dx : -dx, sy = later ? dy : -dy;
        strip[NNT_T0 + k] = half_at(later ? next2 : prev2, p, b, w, 2 * (x0 - NNT_TCOLS / 2 + j) + sx,
                                    keep_in(y + sy + 2 * (r - NNT_TROWS / 2), h));
    }
    for (int k = lane; k < NNT_Q0 - NNT_Z0; k += 32) {
        bool later = k >= NNT_ZROWS * NNT_ZW;
        int kk = later ? k - NNT_ZROWS * NNT_ZW : k, r = kk / NNT_ZW, j = kk % NNT_ZW;
        strip[NNT_Z0 + k] = at(later ? next2 : prev2, p, b, clampi(x0 - NNT_ZCOLS / 2 + j, 0, w - 1),
                               keep_in(y + 2 * (r - NNT_ZROWS / 2), h));
    }
    for (int k = lane; k < NNT_STRIP - NNT_Q0; k += 32) {
        bool later = k >= NNT_QROWS * NNT_QW;
        int kk = later ? k - NNT_QROWS * NNT_QW : k, r = kk / NNT_QW, j = kk % NNT_QW;
        int sx = later ? dx : -dx, sy = later ? dy : -dy;
        strip[NNT_Q0 + k] = at(later ? f.next : f.prev, p, b, clampi(x0 + sx - NNT_QCOLS / 2 + j, 0, w - 1),
                               keep_in(y + 2 * sy + 2 * r - 1, h));
    }
}

// `bwdif` with motion and the temporal network (learned 3, vectors given), a SIMD group to 16
// samples of a row pair: what moves is filled in by the network, the rest from the fields
// either side, as `bwdif` does.
//
// The network's first layer is a matrix product: 16 pixels' 184 inputs (`learned_t`'s 182,
// padded) by the 184 x 48 weights (`nnt_pack`). The inputs are made from the rows read once
// (`nnt_strip`). Each step the 32 lanes make 8 inputs of the 16 pixels (two lanes a pixel,
// four inputs each) into a small tile, and they're multiplied in at once, so the sums (16 x 48
// floats, 12 matrices) stay in registers and threadgroup memory stays small.
//
// Tried and no faster than `learned_t` (19.6 ms a 1080i field, all moving): all 32 pixels'
// inputs in threadgroup memory first (24.4 ms: 23.5 KB a threadgroup leaves too few SIMD
// groups at once to hide the reads); 32 pixels' sums in registers (41 ms: 24 matrices spill);
// 16 pixels each reading its own inputs (19.3 ms). Reading the rows once took it to 15.8, and
// looking up each input's place to 13.8 (13.3 with the faster motion search).
struct FieldT {
    Field f;
    device const half* w;
    device const float* bias;
};

kernel void bwdif_t(constant FieldT& t [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constant Field& f = t.f;
    threadgroup half tiles[NNT_GROUPS][16 * 8];
    threadgroup float strips[NNT_GROUPS][NNT_STRIP];
    threadgroup ushort offsets[NNT_GROUPS][NNT_K];
    threadgroup float sums[NNT_GROUPS][8 * NNT_O];
    int px = lane & 15, part = lane >> 4;
    int x = (int(tg.x) * NNT_GROUPS + sg) * 16 + px, pair = tg.y;
    int kept = 2 * pair + f.parity, y = 2 * pair + 1 - f.parity;
    bool inside = x < f.width;
    if (part == 0 && inside && kept < f.height) {
        device uchar* krow = f.out + (long)kept * f.pitch;
        device const uchar* crow = f.cur + (long)kept * f.pitch;
        if (f.bytes == 1) krow[x] = crow[x];
        else ((device ushort*)krow)[x] = ((device const ushort*)crow)[x];
    }
    bool fill = inside && y < f.height, moving = false;
    int h = f.height, p = f.pitch, b = f.bytes, w = f.width;
    int dx = 0, dy = 0;
    device const uchar* prev2 = f.first ? f.prev : f.cur;
    device const uchar* next2 = f.first ? f.cur : f.next;
    float v = 0.0f;
    if (fill) {
        device const int* mv = t.f.vectors + 4 * ((y >> 4) * f.vstride + (x >> 4));
        dx = mv[0];
        dy = mv[1];
        int x2p = clampi(x - dx, 0, w - 1), x2n = clampi(x + dx, 0, w - 1);
        int ym1 = keep_in(y - 1, h), yp1 = keep_in(y + 1, h);
        int y1p = keep_in(y - dy, h), y1n = keep_in(y + dy, h);
        int y2pm1 = keep_in(y - 2 * dy - 1, h), y2pp1 = keep_in(y - 2 * dy + 1, h);
        int y2nm1 = keep_in(y + 2 * dy - 1, h), y2np1 = keep_in(y + 2 * dy + 1, h);
        float c = at(f.cur, p, b, x, ym1), e = at(f.cur, p, b, x, yp1);
        float p0 = half_at(prev2, p, b, w, 2 * x - dx, y1p), n0 = half_at(next2, p, b, w, 2 * x + dx, y1n);
        float td0 = fabs(p0 - n0);
        float td1 = (fabs(at(f.prev, p, b, x2p, y2pm1) - c) + fabs(at(f.prev, p, b, x2p, y2pp1) - e)) * 0.5f;
        float td2 = (fabs(at(f.next, p, b, x2n, y2nm1) - c) + fabs(at(f.next, p, b, x2n, y2np1) - e)) * 0.5f;
        v = (p0 + n0) * 0.5f;
        moving = fmax(td0 * 0.5f, fmax(td1, td2)) != 0.0f;
    }
    if (simd_any(moving)) {
        // The block's motion (the same as each moving lane's), and the rows read once.
        threadgroup float* strip = strips[sg];
        int x0 = x - px;
        device const int* mv = t.f.vectors + 4 * ((y >> 4) * f.vstride + (x0 >> 4));
        int bdx = y < h ? mv[0] : 0, bdy = y < h ? mv[1] : 0;
        nnt_strip(f, x0, y, bdx, bdy, prev2, next2, strip, lane);
        // Each input's place, looked up (working it out each time was 14% slower at 1080i).
        for (int k = lane; k < NNT_K; k += 32) offsets[sg][k] = nnt_offset(k);
        threadgroup half* tile = tiles[sg];
        simdgroup_float8x8 acc[2][NNT_O / 8];
#pragma unroll
        for (int n = 0; n < NNT_O / 8; n++) {
            simdgroup_load(acc[0][n], t.bias + n * 8, NNT_O);
            acc[1][n] = acc[0][n];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The window's mean and contrast, half of it each lane of the pair, shared.
        float unit = 255.0f / f.maxv;
        float sum = 0.0f, sq = 0.0f;
        for (int r = part * (NNT_SROWS / 2); r < (part + 1) * (NNT_SROWS / 2); r++) {
#pragma unroll
            for (int c = 0; c < NNT_SCOLS; c++) {
                float s = strip[r * NNT_SW + px + c] * unit;
                sum += s;
                sq += s * s;
            }
        }
        sum += simd_shuffle_xor(sum, 16);
        sq += simd_shuffle_xor(sq, 16);
        const float n = NNT_SROWS * NNT_SCOLS;
        float mean = sum / n;
        float sd = sqrt(fmax(sq / n - mean * mean, 0.0f) + 1.0f), inv = 1.0f / sd;
        // 8 inputs a step. (16, 32 and 64, the inputs padded to 192, were 2%, 16% and 29%
        // slower at 1080i.)
        for (int k0 = 0; k0 < NNT_K; k0 += 8) {
#pragma unroll
            for (int q = 0; q < 4; q++) {
                int i = k0 + part * 4 + q;
                tile[px * 8 + part * 4 + q] = half((strip[offsets[sg][i] + px] * unit - mean) * inv);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, tile, 8);
            simdgroup_load(a1, tile + 64, 8);
#pragma unroll
            for (int m = 0; m < NNT_O / 8; m++) {
                simdgroup_half8x8 wb;
                simdgroup_load(wb, t.w + k0 * NNT_O + m * 8, NNT_O);
                simdgroup_multiply_accumulate(acc[0][m], a0, wb, acc[0][m]);
                simdgroup_multiply_accumulate(acc[1][m], a1, wb, acc[1][m]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Each 8 pixels' sums through threadgroup memory to their lanes, for the gate.
        for (int j = 0; j < 2; j++) {
#pragma unroll
            for (int m = 0; m < NNT_O / 8; m++) simdgroup_store(acc[j][m], sums[sg] + m * 8, NNT_O);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (moving && part == 0 && (px >> 3) == j) {
                threadgroup const float* s = sums[sg] + (px & 7) * NNT_O;
                float gate[NNT_EXPERTS], top = -1e30f;
#pragma unroll
                for (int k = 0; k < NNT_EXPERTS; k++) {
                    float g = nnt_g2_bias[k];
#pragma unroll
                    for (int jj = 0; jj < NNT_HIDDEN; jj++) g += fmax(s[jj], 0.0f) * nnt_g2_weight[jj * NNT_EXPERTS + k];
                    gate[k] = g;
                    top = fmax(top, g);
                }
                float num = 0.0f, den = 0.0f;
#pragma unroll
                for (int k = 0; k < NNT_EXPERTS; k++) {
                    float e = exp(gate[k] - top);
                    num += e * s[NNT_HIDDEN + k];
                    den += e;
                }
                v = (mean + sd * (num / den)) / unit;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!fill || part) return;
    device uchar* orow = f.out + (long)y * f.pitch;
    v = fmin(fmax(v + 0.5f, 0.0f), (float)f.maxv);
    if (f.bytes == 1) orow[x] = (uchar)v;
    else ((device ushort*)orow)[x] = (ushort)v;
}

// A plane woven from two frames' fields: even rows from `top`, odd from `bottom` (both at the
// same pitch); and where the measurement goes (CUDA passes `out` as a second argument).
struct Weave {
    device const uchar* top;
    device const uchar* bottom;
    int pitch, width, height, bytes;
    int thresh;  // the comb threshold, in the samples' units
    int pad_;
    device atomic_uint* out;
};

static inline float woven(constant Weave& w, int x, int y) {
    return at((y & 1) ? w.bottom : w.top, w.pitch, w.bytes, x, y);
}

// How combed the frame woven from `top` and `bottom` is (luma), counted in 16x16 blocks (a
// threadgroup each): out[0] gets the most combed block's count (0 to 256), out[1] the total.
kernel void comb(constant Weave& w [[buffer(0)]], uint2 gid [[thread_position_in_grid]],
                 ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort sgs [[simdgroups_per_threadgroup]]) {
    int x = gid.x, y = gid.y;
    uint combed = 0;
    if (x < w.width && y >= 2 && y < w.height - 2) {
        float a = woven(w, x, y - 2), b = woven(w, x, y - 1), c = woven(w, x, y);
        float d = woven(w, x, y + 1), e = woven(w, x, y + 2);
        float th = (float)w.thresh;
        float d1 = c - b, d2 = c - d;
        combed = ((d1 > th && d2 > th) || (d1 < -th && d2 < -th)) && fabs(a + 4.0f * c + e - 3.0f * (b + d)) > 6.0f * th;
    }
    threadgroup uint counts[32];
    uint s = simd_sum(combed);
    if (simd_is_first()) counts[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint n = 0;
        for (int i = 0; i < sgs; i++) n += counts[i];
        if (n > 0) {
            atomic_fetch_max_explicit(w.out, n, memory_order_relaxed);
            atomic_fetch_add_explicit(w.out + 1, n, memory_order_relaxed);
        }
    }
}

// How different two frames are (luma, `top` against `bottom` here): the sum of absolute
// differences in 16x16 blocks, in 8-bit units. out[0] (32 bits) gets the largest block's,
// out[1] (64 bits, at byte 8: kept as two 32-bit words, low first, the carry added by hand)
// the total.
kernel void frame_diff(constant Weave& w [[buffer(0)]], uint2 gid [[thread_position_in_grid]],
                       ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort sgs [[simdgroups_per_threadgroup]]) {
    int x = gid.x, y = gid.y;
    float s = 0.0f;
    if (x < w.width && y < w.height) {
        s = fabs(at(w.top, w.pitch, w.bytes, x, y) - at(w.bottom, w.pitch, w.bytes, x, y));
        if (w.bytes == 2) s *= (1.0f / 256.0f);
    }
    uint v = simd_sum((uint)(s + 0.5f));
    threadgroup uint sums[32];
    if (simd_is_first()) sums[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint sum = 0;
        for (int i = 0; i < sgs; i++) sum += sums[i];
        if (sum > 0) {
            atomic_fetch_max_explicit(w.out, sum, memory_order_relaxed);
            uint old = atomic_fetch_add_explicit(w.out + 2, sum, memory_order_relaxed);
            if (old + sum < old) atomic_fetch_add_explicit(w.out + 3, 1u, memory_order_relaxed);
        }
    }
}

// Each 16x16 block's motion a field, for `bwdif` (a threadgroup a block, of 256 threads, two
// candidates each: -16 to 15.5 columns in halves, by -8 to 6 rows, even).
kernel void mc_search(constant Field& f [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                      ushort t [[thread_index_in_threadgroup]]) {
    threadgroup int cost[256];
    threadgroup int which[256];
    // The rows at every half sample (deint.cu works the half samples out in the search's
    // inner loop; the same sums, made once: the search took 3.08 ms at 1080i, then 2.59).
    threadgroup float wa[16][97];
    threadgroup float wb[16][97];
    int bx = tg.x * 16, by = tg.y * 16;
    device const uchar* a = f.first ? f.prev : f.cur;
    device const uchar* b = f.first ? f.cur : f.next;
    int miss = f.parity ^ 1;
    int w = f.width, h = f.height, p = f.pitch, bytes = f.bytes;
    int y0 = by + miss - 8, x0 = bx - 16;
    for (int i = t; i < 16 * 49; i += 256) {
        int r = i / 49, col = i % 49;
        int yy = keep_in(y0 + 2 * r, h), xx = clampi(x0 + col, 0, w - 1);
        wa[r][2 * col] = at(a, p, bytes, xx, yy);
        wb[r][2 * col] = at(b, p, bytes, xx, yy);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = t; i < 16 * 48; i += 256) {
        int r = i / 48, col = 2 * (i % 48) + 1;
        wa[r][col] = 0.5f * (wa[r][col - 1] + wa[r][col + 1]);
        wb[r][col] = 0.5f * (wb[r][col - 1] + wb[r][col + 1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int best_cost = 0x7fffffff, best = 0;
    for (int k = 0; k < 2; k++) {
        int c = t * 2 + k;
        int dx = (c & 63) - 32, dy = 2 * ((c >> 6) - 4);
        float sad = 0.0f;
        int rows = min(8, (h - (by + miss) + 1) >> 1), cols = min(16, w - bx);
        for (int j = 0; j < rows; j++) {
            int ra = j + 4 - dy / 2, rb = j + 4 + dy / 2;
            for (int i = 0; i < cols; i++) {
                int ha = 2 * (i + 16) - dx, hb = 2 * (i + 16) + dx;
                sad += fabs(wa[ra][ha] - wb[rb][hb]);
            }
        }
        if (bytes == 2) sad *= (1.0f / 256.0f);
        int cost_k = (int)sad + (abs(dx) * 3 + abs(dy) * 6);
        if (cost_k < best_cost) {
            best_cost = cost_k;
            best = c;
        }
    }
    cost[t] = best_cost;
    which[t] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) {
            int o = t + s;
            if (cost[o] < cost[t] || (cost[o] == cost[t] && which[o] < which[t])) {
                cost[t] = cost[o];
                which[t] = which[o];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
        int bst = which[0];
        device int* v = f.vectors + 4 * (tg.y * f.vstride + tg.x);
        v[0] = (bst & 63) - 32;
        v[1] = 2 * ((bst >> 6) - 4);
        v[2] = cost[0];
        v[3] = 0;
    }
}
