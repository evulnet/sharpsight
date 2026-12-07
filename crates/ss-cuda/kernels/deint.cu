// Deinterlacing and the measurements inverse telecine decides by. Each kernel works on one
// plane of raw samples (8- or 16-bit, whatever the bits inside: the arithmetic's linear), so
// it serves luma, planar chroma and interleaved chroma (filtering is vertical only) alike.
//
// The deinterlacer is motion adaptive in the way of yadif and bwdif: a missing line is the
// average of the fields either side in time where nothing moves, and an interpolation
// within the field (with high frequencies taken from the fields either side) where things
// do, the two blended by how much they differ, so still detail stays sharp and motion
// doesn't comb. Coefficients are W3F's (as bwdif uses them). Where something moves and an
// edge runs through, the interpolation follows the edge rather than going straight up and
// down (which leaves moving diagonals stair-stepped): see `along_edge`.
//
// Motion compensated, the fields either side are first moved along each block's motion
// (found by `mc_search`), so moving detail is filled in from them as still detail is,
// rather than interpolated within the field; where the motion's wrong, the same checks
// fall back to interpolating.
//
// Where things move, the interpolation within the field is by default a small trained
// network rather than the edge search: a gated mixture of 16 linear experts over a window
// of the field (`learned`, weights in deint_nn.h). With motion vectors, a second network
// (`learned_t`, deint_nnt.h) fills the moving lines in instead, from the field and from the
// fields one and two either side, moved along the motion; it learns where to trust the
// motion and where not, so it covers both the interpolation and motion compensation. Both
// were trained on progressive frames made interlaced (scripts/deint-train/).

// One plane of three successive frames (all at the same pitch), and the output.
struct Field {
    unsigned long long prev, cur, next, out;
    int pitch;   // bytes a row
    int width;   // samples a row
    int height;  // rows
    int bytes;   // 1 or 2 a sample
    int parity;  // the rows kept from `cur`: 0 the top field's (even rows), 1 the bottom's
    int first;   // this output is `cur`'s earlier field in time
    int maxv;    // 255 or 65535
    int step;    // samples between neighbours of a channel in a row (1, or 2 for interleaved
                 // chroma), for filling along edges; 0: straight up and down only
    // Motion compensation: a block's motion a field, (dx, dy, cost, 0) ints for each 16x16
    // block in rows `vstride` blocks long, dx in half samples, dy in rows, even (0: none).
    unsigned long long vectors;
    int vstride;
    int learned;  // where things move, rows are filled in by the trained interpolator (1; 2:
                  // and taken over motion compensation off from it), not along edges; 3: by
                  // the temporal network (from the fields either side too), instead of all that,
                  // where there's motion compensation (else as 1)
};

__device__ __forceinline__ int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

__device__ __forceinline__ float at(unsigned long long base, int pitch, int bytes, int x, int y);

// A row's sample at `x2` half samples, half way between by H.264's six taps.
__device__ __forceinline__ float half_at(unsigned long long base, int pitch, int bytes, int w, int x2, int y) {
    int x = x2 >> 1;
    if (!(x2 & 1)) return at(base, pitch, bytes, clampi(x, 0, w - 1), y);
    float s = 20.0f * (at(base, pitch, bytes, clampi(x, 0, w - 1), y) + at(base, pitch, bytes, clampi(x + 1, 0, w - 1), y)) -
              5.0f * (at(base, pitch, bytes, clampi(x - 1, 0, w - 1), y) + at(base, pitch, bytes, clampi(x + 2, 0, w - 1), y)) +
              (at(base, pitch, bytes, clampi(x - 2, 0, w - 1), y) + at(base, pitch, bytes, clampi(x + 3, 0, w - 1), y));
    return s * (1.0f / 32.0f);
}

__device__ __forceinline__ float at(unsigned long long base, int pitch, int bytes, int x, int y) {
    const unsigned char* row = (const unsigned char*)base + (long long)y * pitch;
    // Read only (the output's elsewhere): through the read-only cache.
    return bytes == 1 ? (float)__ldg(row + x) : (float)__ldg((const unsigned short*)row + x);
}

// The nearest row to `y` of `y`'s parity inside the picture.
__device__ __forceinline__ int keep_in(int y, int h) {
    while (y < 0) y += 2;
    while (y >= h) y -= 2;
    return y;
}

// A row's sample `k2` half steps (of `step` samples) right of `x` (linear between whole
// steps), kept to `x`'s channel inside the row.
__device__ __forceinline__ float slope_at(unsigned long long base, int p, int b, int w, int step, int x, int k2, int y) {
    int lo = x & (step - 1), hi = w - step + lo;  // step's 1 or 2
    int xa = x + (k2 >> 1) * step;  // >> floors: -1 >> 1 is -1
    float a = at(base, p, b, clampi(xa, lo, hi), y);
    if (!(k2 & 1)) return a;
    return (a + at(base, p, b, clampi(xa + step, lo, hi), y)) * 0.5f;
}

// Slopes searched either way, in half steps: out to 8 samples across for 2 rows down
// (about 14 degrees from horizontal).
#define EDGE_SLOPES 16
// Samples either side along the rows compared for a slope.
#define EDGE_RUN 3

// How well the rows above and below the missing sample at (x, y) match along slope `k2`
// (half steps across from the row above to the missing row; as far again to the row below):
// the run of samples either side of it, and whether the edge carries on to the rows beyond.
// Lower is better.
__device__ __forceinline__ float edge_cost(const Field& f, int x, int ym3, int ym1, int yp1, int yp3, int k2) {
    int p = f.pitch, b = f.bytes, w = f.width, s = f.step;
    float c = 0.0f;
#pragma unroll
    for (int j = -EDGE_RUN; j <= EDGE_RUN; j++) {
        int xj = x + j * s;
        c += fabsf(slope_at(f.cur, p, b, w, s, xj, k2, ym1) - slope_at(f.cur, p, b, w, s, xj, -k2, yp1));
    }
    // The rows beyond, three times as far across: an edge goes on; texture that happened to
    // match doesn't.
    float up = fabsf(slope_at(f.cur, p, b, w, s, x, 3 * k2, ym3) - slope_at(f.cur, p, b, w, s, x, k2, ym1));
    float down = fabsf(slope_at(f.cur, p, b, w, s, x, -3 * k2, yp3) - slope_at(f.cur, p, b, w, s, x, -k2, yp1));
    return c + 2.0f * (up + down);
}

// The missing sample at (x, y) filled in along an edge through it, where there's one clearly
// better matched than straight up and down; else false (and the vertical filter's used).
struct Edge {
    float v;       // the sample filled in along it, eased from vertical by `sure`
    float lo, hi;  // the two samples it's between
    float sure;    // 0 to 1
};

__device__ bool along_edge(const Field& f, int x, int ym3, int ym1, int yp1, int yp3, Edge* out) {
    float unit = f.maxv * (1.0f / 255.0f);
    float flat = edge_cost(f, x, ym3, ym1, yp1, yp3, 0);
    // Too flat to have an edge worth following.
    if (flat < 24.0f * unit) return false;
    float best = 1e30f, best_other = 1e30f;
    int k_best = 0;
    // Each side's best, so an ambiguous match (texture, crossing lines) is told apart.
    float side_best[2] = {1e30f, 1e30f};
    int side_k[2] = {0, 0};
    // Whole samples across first, then half a sample either side of each way's best.
    for (int k2 = 2; k2 <= EDGE_SLOPES; k2 += 2) {
        // A little against shallower slopes: the further across, the likelier a false match.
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
    // Clearly better than vertical, and than the best the other way.
    if (best > 0.6f * flat || best > 0.7f * best_other) return false;
    int p = f.pitch, b = f.bytes, w = f.width, s = f.step;
    float c = slope_at(f.cur, p, b, w, s, x, k_best, ym1), e = slope_at(f.cur, p, b, w, s, x, -k_best, yp1);
    float cm3 = slope_at(f.cur, p, b, w, s, x, 3 * k_best, ym3), cp3 = slope_at(f.cur, p, b, w, s, x, -3 * k_best, yp3);
    // The same four-tap filter as up and down, along the edge; kept between the two it's
    // between (no ringing off a slope).
    float v = (5077.0f * (c + e) - 981.0f * (cm3 + cp3)) * (1.0f / 8192.0f);
    // Eased in from vertical as the match gets less clear, so it doesn't flicker between them.
    float vert = (5077.0f * (at(f.cur, p, b, x, ym1) + at(f.cur, p, b, x, yp1)) -
                  981.0f * (at(f.cur, p, b, x, ym3) + at(f.cur, p, b, x, yp3))) * (1.0f / 8192.0f);
    float t = fminf(1.0f, (0.6f * flat - best) / (0.3f * flat));
    v = fminf(fmaxf(v, fminf(c, e)), fmaxf(c, e));
    // An edge through here passes between the samples straight above and below, so what's
    // filled in is between them too. (A thin line across the slopes would otherwise be
    // matched past, background to background, and broken up.)
    float a = at(f.cur, p, b, x, ym1), z = at(f.cur, p, b, x, yp1);
    float slack = 2.0f * unit;
    v = fminf(fmaxf(v, fminf(a, z) - slack), fmaxf(a, z) + slack);
    c = fminf(fmaxf(c, fminf(a, z) - slack), fmaxf(a, z) + slack);
    e = fminf(fmaxf(e, fminf(a, z) - slack), fmaxf(a, z) + slack);
    out->v = vert + (v - vert) * t;
    out->lo = fminf(c, e);
    out->hi = fmaxf(c, e);
    out->sure = t;
    return true;
}

#include "deint_nn.h"

// The trained interpolator (train_deint.py): the missing sample at (x, y) from a window of
// the field's rows around it, NN_ROWS high and NN_COLS across, taken to its own mean and
// contrast first (so it's the same at any brightness and bit depth).
__device__ float learned(const Field& f, int x, int y) {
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
    float sd = sqrtf(fmaxf(sq / n - mean * mean, 0.0f) + 1.0f), inv = 1.0f / sd;
#if NN_KIND_MOE
    float hid[NN_HIDDEN], pred[NN_EXPERTS];
#pragma unroll
    for (int j = 0; j < NN_HIDDEN; j++) hid[j] = nn_g1_bias[j];
#pragma unroll
    for (int k = 0; k < NN_EXPERTS; k++) pred[k] = nn_pred_bias[k];
#pragma unroll
    for (int r = 0; r < NN_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < NN_COLS; c++) {
            float z = (at(f.cur, p, b, clampi(x + (c - NN_COLS / 2) * s, lo, hi), rows[r]) * unit - mean) * inv;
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
        for (int j = 0; j < NN_HIDDEN; j++) g += fmaxf(hid[j], 0.0f) * nn_g2_weight[j * NN_EXPERTS + k];
        gate[k] = g;
        top = fmaxf(top, g);
    }
    float num = 0.0f, den = 0.0f;
#pragma unroll
    for (int k = 0; k < NN_EXPERTS; k++) {
        float e = __expf(gate[k] - top);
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
        for (int j = 0; j < NN_HIDDEN; j++) g += fmaxf(h1[j], 0.0f) * nn_l2_weight[j * NN_HIDDEN + k];
        o += fmaxf(g, 0.0f) * nn_l3_weight[k];
    }
#endif
    return (mean + sd * o) / unit;
}

#include "deint_nnt.h"

// The temporal network (train_deint_t.py): the missing sample at (x, y) from the field's own
// rows around it and from the fields either side in time, moved along the block's motion
// (dx half samples, dy rows) and unmoved, all taken to the field's window's own mean and
// contrast.
__device__ float learned_t(const Field& f, int x, int y, unsigned long long prev2, unsigned long long next2, int dx, int dy) {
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
    float sd = sqrtf(fmaxf(sq / n - mean * mean, 0.0f) + 1.0f), inv = 1.0f / sd;
    float hid[NNT_HIDDEN], pred[NNT_EXPERTS];
#pragma unroll
    for (int j = 0; j < NNT_HIDDEN; j++) hid[j] = nnt_g1_bias[j];
#pragma unroll
    for (int k = 0; k < NNT_EXPERTS; k++) pred[k] = nnt_pred_bias[k];
    // Input i's sample (raw), into the first layer and the experts.
#define FEED(i, raw)                                                                           \
    {                                                                                          \
        float z = ((raw) * unit - mean) * inv;                                                 \
        _Pragma("unroll") for (int j = 0; j < NNT_HIDDEN; j++) hid[j] += z * nnt_g1_weight[(i) * NNT_HIDDEN + j]; \
        _Pragma("unroll") for (int k = 0; k < NNT_EXPERTS; k++) pred[k] += z * nnt_pred_weight[(i) * NNT_EXPERTS + k]; \
    }
#pragma unroll
    for (int r = 0; r < NNT_SROWS; r++) {
        int yr = keep_in(y + 2 * r - NNT_SROWS + 1, h);
#pragma unroll
        for (int c = 0; c < NNT_SCOLS; c++)
            FEED(r * NNT_SCOLS + c, at(f.cur, p, b, clampi(x + c - NNT_SCOLS / 2, 0, w - 1), yr));
    }
    const int t0 = NNT_SROWS * NNT_SCOLS, t1 = t0 + NNT_TROWS * NNT_TCOLS, z0 = t1 + NNT_TROWS * NNT_TCOLS,
              z1 = z0 + NNT_ZROWS * NNT_ZCOLS;
#pragma unroll
    for (int r = 0; r < NNT_TROWS; r++) {
        int rp = keep_in(y - dy + 2 * (r - NNT_TROWS / 2), h), rn = keep_in(y + dy + 2 * (r - NNT_TROWS / 2), h);
#pragma unroll
        for (int c = 0; c < NNT_TCOLS; c++) {
            int k2 = 2 * (c - NNT_TCOLS / 2);
            FEED(t0 + r * NNT_TCOLS + c, half_at(prev2, p, b, w, 2 * x - dx + k2, rp));
            FEED(t1 + r * NNT_TCOLS + c, half_at(next2, p, b, w, 2 * x + dx + k2, rn));
        }
    }
#pragma unroll
    for (int r = 0; r < NNT_ZROWS; r++) {
        int yr = keep_in(y + 2 * (r - NNT_ZROWS / 2), h);
#pragma unroll
        for (int c = 0; c < NNT_ZCOLS; c++) {
            int xc = clampi(x + c - NNT_ZCOLS / 2, 0, w - 1);
            FEED(z0 + r * NNT_ZCOLS + c, at(prev2, p, b, xc, yr));
            FEED(z1 + r * NNT_ZCOLS + c, at(next2, p, b, xc, yr));
        }
    }
    // The frames either side: this field's rows two fields away, moved twice as far (dx in
    // whole samples), which tell motion that's right from a repeating pattern's wrong match.
    const int q0 = z1 + NNT_ZROWS * NNT_ZCOLS, q1 = q0 + NNT_QROWS * NNT_QCOLS;
#pragma unroll
    for (int r = 0; r < NNT_QROWS; r++) {
        int rp = keep_in(y - 2 * dy + 2 * r - 1, h), rn = keep_in(y + 2 * dy + 2 * r - 1, h);
#pragma unroll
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
        for (int j = 0; j < NNT_HIDDEN; j++) g += fmaxf(hid[j], 0.0f) * nnt_g2_weight[j * NNT_EXPERTS + k];
        gate[k] = g;
        top = fmaxf(top, g);
    }
    float num = 0.0f, den = 0.0f;
#pragma unroll
    for (int k = 0; k < NNT_EXPERTS; k++) {
        float e = __expf(gate[k] - top);
        num += e * pred[k];
        den += e;
    }
    return (mean + sd * (num / den)) / unit;
}

// A thread to a column of a pair of rows (launched half the height): the kept row's sample
// copied, the missing row's filled in, so a warp's threads all do the same.
extern "C" __global__ void bwdif(Field f) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, pair = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= f.width) return;
    int kept = 2 * pair + f.parity, y = 2 * pair + 1 - f.parity;
    if (kept < f.height) {
        unsigned char* krow = (unsigned char*)f.out + (long long)kept * f.pitch;
        if (f.bytes == 1) krow[x] = __ldg((const unsigned char*)f.cur + (long long)kept * f.pitch + x);
        else ((unsigned short*)krow)[x] = __ldg((const unsigned short*)((const unsigned char*)f.cur + (long long)kept * f.pitch) + x);
    }
    if (y >= f.height) return;
    unsigned char* orow = (unsigned char*)f.out + (long long)y * f.pitch;
    float v;
    {
        int h = f.height, p = f.pitch, b = f.bytes, w = f.width;
        // This block's motion a field (none without vectors).
        int dx = 0, dy = 0;
        if (f.vectors) {
            const int* v = (const int*)f.vectors + 4 * ((y >> 4) * f.vstride + (x >> 4));
            dx = v[0];
            dy = v[1];
        }
        // Columns in the fields either side (one field away, in half samples) and in the
        // frames either side (two: whole samples), moved along the motion.
        int x1p = 2 * x - dx, x1n = 2 * x + dx;
        int x2p = clampi(x - dx, 0, w - 1), x2n = clampi(x + dx, 0, w - 1);
        // The fields either side in time of this output, at the missing rows.
        unsigned long long prev2 = f.first ? f.prev : f.cur;
        unsigned long long next2 = f.first ? f.cur : f.next;
        int ym1 = keep_in(y - 1, h), yp1 = keep_in(y + 1, h);
        int ym3 = keep_in(y - 3, h), yp3 = keep_in(y + 3, h);
        // Rows of the fields either side (missing here), and of the frames either side (kept
        // here), moved along the motion.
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
        float td0 = fabsf(p0 - n0);
        float td1 = (fabsf(at(f.prev, p, b, x2p, y2pm1) - c) + fabsf(at(f.prev, p, b, x2p, y2pp1) - e)) * 0.5f;
        float td2 = (fabsf(at(f.next, p, b, x2n, y2nm1) - c) + fabsf(at(f.next, p, b, x2n, y2np1) - e)) * 0.5f;
        float diff = fmaxf(td0 * 0.5f, fmaxf(td1, td2));
        if (diff == 0.0f) {
            v = d;
        } else if (f.learned == 3 && f.vectors) {
            v = learned_t(f, x, y, prev2, next2, dx, dy);
        } else {
            float pm2 = half_at(prev2, p, b, w, x1p, y1pm2), nm2 = half_at(next2, p, b, w, x1n, y1nm2);
            float pp2 = half_at(prev2, p, b, w, x1p, y1pp2), np2 = half_at(next2, p, b, w, x1n, y1np2);
            float bb = (pm2 + nm2) * 0.5f, ff = (pp2 + np2) * 0.5f;
            float mx = fmaxf(fmaxf(d - e, d - c), fminf(bb - c, ff - e));
            float mn = fminf(fminf(d - e, d - c), fmaxf(bb - c, ff - e));
            diff = fmaxf(fmaxf(diff, mn), -mx);
            float cm3 = at(f.cur, p, b, x, ym3), cp3 = at(f.cur, p, b, x, yp3);
            float interp;
            Edge edge;
            bool on_edge;
            if (f.learned) {
                edge.v = edge.lo = edge.hi = learned(f, x, y);
                edge.sure = f.learned == 2;
                on_edge = true;
            } else {
                on_edge = f.step && along_edge(f, x, ym3, ym1, yp1, yp3, &edge);
            }
            if (on_edge) {
                interp = edge.v;
            } else if (fabsf(c - e) > td0) {
                float hf = 5570.0f * (p0 + n0) - 3801.0f * (pm2 + nm2 + pp2 + np2) +
                           1016.0f * (half_at(prev2, p, b, w, x1p, y1pm4) + half_at(next2, p, b, w, x1n, y1nm4) +
                                      half_at(prev2, p, b, w, x1p, y1pp4) + half_at(next2, p, b, w, x1n, y1np4));
                interp = (hf * 0.25f + 4309.0f * (c + e) - 213.0f * (cm3 + cp3)) * (1.0f / 8192.0f);
            } else {
                interp = (5077.0f * (c + e) - 981.0f * (cm3 + cp3)) * (1.0f / 8192.0f);
            }
            v = fminf(fmaxf(interp, d - diff), d + diff);
            // Moved along motion that's a little off, the fields either side put a moving
            // edge a little to one side, row by row: a staircase. Where there's a clear edge
            // here and that's off it, the edge is taken instead.
            if (on_edge && (dx || dy)) {
                float tol = 4.0f * f.maxv * (1.0f / 255.0f);
                if (v < edge.lo - tol || v > edge.hi + tol) v += (edge.v - v) * edge.sure;
            }
        }
    }
    v = fminf(fmaxf(v + 0.5f, 0.0f), (float)f.maxv);
    if (f.bytes == 1) orow[x] = (unsigned char)v;
    else ((unsigned short*)orow)[x] = (unsigned short)v;
}

// A plane woven from two frames' fields: even rows from `top`, odd from `bottom` (both at
// the same pitch).
struct Weave {
    unsigned long long top, bottom;
    int pitch, width, height, bytes;
    int thresh;  // the comb threshold, in the samples' units
    int pad_;
};

__device__ __forceinline__ float woven(const Weave& w, int x, int y) {
    return at((y & 1) ? w.bottom : w.top, w.pitch, w.bytes, x, y);
}

// How combed the frame woven from `top` and `bottom` is (luma). A sample's combed when it
// differs from the rows above and below by more than `thresh` the same way, and the five
// rows around it swing at the field rate rather than being an edge. Counted in 16x16 blocks
// (one CUDA block each): out[0] gets the most combed block's count (0 to 256), out[1] the
// total. `out` is two 32-bit words, zeroed first.
extern "C" __global__ void comb(Weave w, unsigned long long out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    int combed = 0;
    if (x < w.width && y >= 2 && y < w.height - 2) {
        float a = woven(w, x, y - 2), b = woven(w, x, y - 1), c = woven(w, x, y);
        float d = woven(w, x, y + 1), e = woven(w, x, y + 2);
        float t = (float)w.thresh;
        float d1 = c - b, d2 = c - d;
        combed = ((d1 > t && d2 > t) || (d1 < -t && d2 < -t)) && fabsf(a + 4.0f * c + e - 3.0f * (b + d)) > 6.0f * t;
    }
    int n = __syncthreads_count(combed);
    if (threadIdx.x == 0 && threadIdx.y == 0 && n > 0) {
        unsigned* o = (unsigned*)out;
        atomicMax(o, (unsigned)n);
        atomicAdd(o + 1, (unsigned)n);
    }
}

// How different two frames are (luma, `top` against `bottom` here): the sum of absolute
// differences in 16x16 blocks, in 8-bit units. out[0] (32 bits) gets the largest block's,
// out[1] (64 bits, at byte 8) the total. Zeroed first.
extern "C" __global__ void frame_diff(Weave w, unsigned long long out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    float s = 0.0f;
    if (x < w.width && y < w.height) {
        s = fabsf(at(w.top, w.pitch, w.bytes, x, y) - at(w.bottom, w.pitch, w.bytes, x, y));
        if (w.bytes == 2) s *= (1.0f / 256.0f);
    }
    unsigned v = (unsigned)(s + 0.5f);
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    __shared__ unsigned warps[8];
    int t = threadIdx.y * blockDim.x + threadIdx.x;
    if ((t & 31) == 0) warps[t >> 5] = v;
    __syncthreads();
    if (t == 0) {
        unsigned sum = 0;
        for (int i = 0; i < 8; i++) sum += warps[i];
        if (sum > 0) {
            atomicMax((unsigned*)out, sum);
            atomicAdd((unsigned long long*)out + 1, (unsigned long long)sum);
        }
    }
}

// Each 16x16 block's motion a field, for `bwdif` (one CUDA block a block, of 256 threads,
// two candidates each: -16 to 15.5 columns in halves, by -8 to 6 rows, even, so the fields
// either side keep their rows). A candidate's cost is how unlike the fields either side of the output are, moved
// along it (backwards one, forwards the other), over the block's missing rows, plus a
// little for its length, so flat areas stay still.
extern "C" __global__ void mc_search(Field f) {
    __shared__ int cost[256];
    __shared__ int which[256];
    // The block's search window in both fields: the missing rows by+miss-8 to by+miss+22
    // (16 of them), and columns bx-16 to bx+32 (49), clamped at the picture's edges.
    __shared__ float wa[16][50];
    __shared__ float wb[16][50];
    int t = threadIdx.y * blockDim.x + threadIdx.x;
    int bx = blockIdx.x * 16, by = blockIdx.y * 16;
    unsigned long long a = f.first ? f.prev : f.cur;
    unsigned long long b = f.first ? f.cur : f.next;
    int miss = f.parity ^ 1;
    int w = f.width, h = f.height, p = f.pitch, bytes = f.bytes;
    int y0 = by + miss - 8, x0 = bx - 16;
    for (int i = t; i < 16 * 49; i += 256) {
        int r = i / 49, col = i % 49;
        int yy = keep_in(y0 + 2 * r, h), xx = clampi(x0 + col, 0, w - 1);
        wa[r][col] = at(a, p, bytes, xx, yy);
        wb[r][col] = at(b, p, bytes, xx, yy);
    }
    __syncthreads();
    int best_cost = 0x7fffffff, best = 0;
    for (int k = 0; k < 2; k++) {
        int c = t * 2 + k;
        int dx = (c & 63) - 32, dy = 2 * ((c >> 6) - 4);
        float sad = 0.0f;
        int rows = min(8, (h - (by + miss) + 1) >> 1), cols = min(16, w - bx);
        for (int j = 0; j < rows; j++) {
            // Row by+miss+2j moved by -dy and +dy, in window rows.
            int ra = j + 4 - dy / 2, rb = j + 4 + dy / 2;
            for (int i = 0; i < cols; i++) {
                // Half samples 2x-dx and 2x+dx, in window columns (x - x0 = i + 16).
                int ha = 2 * (i + 16) - dx, hb = 2 * (i + 16) + dx;
                float va = (ha & 1) ? 0.5f * (wa[ra][ha >> 1] + wa[ra][(ha >> 1) + 1]) : wa[ra][ha >> 1];
                float vb = (hb & 1) ? 0.5f * (wb[rb][hb >> 1] + wb[rb][(hb >> 1) + 1]) : wb[rb][hb >> 1];
                sad += fabsf(va - vb);
            }
        }
        if (bytes == 2) sad *= (1.0f / 256.0f);
        // A little for length (in whole samples and rows), so flat areas stay still.
        int cost_k = (int)sad + (abs(dx) * 3 + abs(dy) * 6);
        if (cost_k < best_cost) {
            best_cost = cost_k;
            best = c;
        }
    }
    cost[t] = best_cost;
    which[t] = best;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) {
            int o = t + s;
            if (cost[o] < cost[t] || (cost[o] == cost[t] && which[o] < which[t])) {
                cost[t] = cost[o];
                which[t] = which[o];
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        int best = which[0];
        int* v = (int*)f.vectors + 4 * (blockIdx.y * f.vstride + blockIdx.x);
        v[0] = (best & 63) - 32;
        v[1] = 2 * ((best >> 6) - 4);
        v[2] = cost[0];
        v[3] = 0;
    }
}
